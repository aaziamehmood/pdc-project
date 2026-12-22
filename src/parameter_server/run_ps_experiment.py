"""
Parameter Server experiment launcher.

Spawns `num_workers + 1` local processes: rank 0 is the "ps" RPC process that
owns the model and the ParameterServer object; ranks 1..num_workers are
workers, each training on its own MNIST shard. Everything runs on a single
physical machine (your VM, or a Colab/Kaggle notebook) using multiple
processes to *simulate* the parameter-server topology, exactly as is standard
practice for a single-node PDC course reproduction (the mechanism under test
-- synchronous vs. asynchronous vs. staleness-bounded gradient aggregation --
is identical whether workers sit on one machine or many; only network latency
differs, which is a documented limitation in the report).

Usage:
    python -m src.parameter_server.run_ps_experiment \
        --model resnet50 --mode sync --num-workers 4 --epochs 20

    python -m src.parameter_server.run_ps_experiment \
        --model resnet50 --mode async --num-workers 4 --epochs 20

    python -m src.parameter_server.run_ps_experiment \
        --model resnet50 --mode staleness_bounded --num-workers 4 \
        --epochs 20 --max-staleness 2

Run the full sweep (3 models x 3 modes x staleness ablation) with
scripts/run_ps_sweep.sh instead of calling this file by hand each time.
"""
from __future__ import annotations

import argparse
import glob
import json
import os

import torch
import torch.distributed.rpc as rpc
import torch.multiprocessing as mp

from src.common.bench_utils import RunRecord, append_record, log_env_info
from src.common.data import get_mnist_loaders
from src.common.gdrive_sync import download_if_configured
from src.common.models import get_model
from src.parameter_server import ps_server
from src.parameter_server.ps_worker import run_worker


def _device_for_rank(rank: int) -> torch.device:
    if torch.cuda.is_available():
        return torch.device(f"cuda:{rank % torch.cuda.device_count()}")
    return torch.device("cpu")


def _worker_stats_path(results_dir: str, worker_id: int) -> str:
    return os.path.join(results_dir, f"_worker_{worker_id}_stats.json")


def _combo_tag(model: str, mode: str, max_staleness: int) -> str:
    """Unique name per (model, mode[, max_staleness]) combination, so
    checkpoint/progress files from different sweep runs never collide."""
    suffix = f"_{max_staleness}" if mode == "staleness_bounded" else ""
    return f"{model}_{mode}{suffix}"


def _server_checkpoint_path(checkpoint_dir: str, model: str, mode: str, max_staleness: int) -> str:
    return os.path.join(checkpoint_dir, f"{_combo_tag(model, mode, max_staleness)}_server.pt")


def _worker_progress_path(checkpoint_dir: str, model: str, mode: str, max_staleness: int, worker_id: int) -> str:
    return os.path.join(checkpoint_dir, f"{_combo_tag(model, mode, max_staleness)}_worker{worker_id}_progress.json")


@torch.no_grad()
def _evaluate(model, loader, device) -> float:
    model.eval()
    correct, total = 0, 0
    for images, labels in loader:
        images, labels = images.to(device), labels.to(device)
        preds = model(images).argmax(dim=1)
        correct += (preds == labels).sum().item()
        total += labels.size(0)
    return 100.0 * correct / total


def _run_process(rank: int, world_size: int, args: argparse.Namespace) -> None:
    os.environ.setdefault("MASTER_ADDR", "127.0.0.1")
    os.environ.setdefault("MASTER_PORT", "29501")

    name = "ps" if rank == 0 else f"worker{rank}"
    device = _device_for_rank(rank)
    num_workers = world_size - 1

    # IMPORTANT ordering: the server's global state must exist *before* this
    # process joins the RPC group. rpc.init_rpc() is a collective rendezvous
    # across all ranks, so the instant it returns on a worker, that worker is
    # free to fire RPCs at "ps" — including, potentially, before rank 0's own
    # init_rpc() call has returned control to the lines below it. Building the
    # ParameterServer first, while still single-threaded and before any
    # cross-process communication exists, removes that race entirely.
    if rank == 0:
        model = get_model(args.model, num_classes=10, grayscale=True).to(device)

        server_ckpt_path = _server_checkpoint_path(args.checkpoint_dir, args.model, args.mode, args.max_staleness)
        init_version, init_applied, init_scaled = 0, 0, 0
        if args.resume and not os.path.exists(server_ckpt_path):
            # No local checkpoint (e.g. brand new Colab/Kaggle session after a
            # full reset) — try pulling it from Google Drive first.
            download_if_configured(server_ckpt_path, drive_name=os.path.basename(server_ckpt_path))
        if args.resume and os.path.exists(server_ckpt_path):
            ckpt = torch.load(server_ckpt_path, map_location=device)
            model.load_state_dict(ckpt["model_state"])
            init_version = ckpt.get("version", 0)
            init_applied = ckpt.get("total_updates_applied", 0)
            init_scaled = ckpt.get("total_updates_scaled_down", 0)
            print(f"[PS][{args.mode}][{args.model}] Resuming server from checkpoint (version={init_version})")

        ps_server.init_server(
            model=model,
            lr=args.lr,
            mode=args.mode,
            num_workers=num_workers,
            max_staleness=args.max_staleness,
            initial_version=init_version,
            initial_updates_applied=init_applied,
            initial_updates_scaled_down=init_scaled,
        )

    rpc.init_rpc(name=name, rank=rank, world_size=world_size)

    if rank == 0:
        log_env_info(os.path.join(args.results_dir, "env_info.json"))

        # Blocks here until every worker has also called rpc.shutdown(),
        # i.e. until all training is finished.
        rpc.shutdown()

        # We're still inside the ps process, so the trained model is right here.
        _, test_loader = get_mnist_loaders(
            data_dir=args.data_dir, batch_size=args.batch_size, image_size=args.image_size
        )
        acc = _evaluate(ps_server._SERVER.model, test_loader, device)
        server_stats = ps_server._SERVER.stats()

        glob_pattern = os.path.join(args.results_dir, "_worker_*_stats.json")
        worker_files = sorted(glob.glob(glob_pattern))
        worker_stats = [json.load(open(f)) for f in worker_files]
        train_time = max(w["elapsed"] for w in worker_stats)
        total_images = sum(w["total_images"] for w in worker_stats)
        peak_mem = max(w["peak_mem_mb"] for w in worker_stats)
        final_loss = sum(w["final_loss"] for w in worker_stats) / len(worker_stats)

        record = RunRecord(
            strategy=f"ps_{args.mode}",
            model=args.model,
            dataset="mnist",
            world_size=num_workers,
            epochs=args.epochs,
            batch_size=args.batch_size,
            train_time_sec=train_time,
            peak_mem_mb=peak_mem,
            final_train_loss=final_loss,
            test_accuracy=acc,
            throughput_img_per_sec=total_images / train_time,
            extra={
                "max_staleness": args.max_staleness,
                "server_updates_applied": server_stats["total_updates_applied"],
                "server_updates_scaled_down": server_stats["total_updates_scaled_down"],
            },
        )
        append_record(record, os.path.join(args.results_dir, "ps_results.csv"))
        print(
            f"[PS][{args.mode}][{args.model}] DONE in {train_time:.2f}s | "
            f"acc={acc:.2f}% | peak_mem={peak_mem:.1f}MB | "
            f"scaled_down_updates={server_stats['total_updates_scaled_down']}"
        )

        for f in worker_files:
            os.remove(f)
    else:
        worker_id = rank - 1
        stats = run_worker(
            worker_id=worker_id,
            model_name=args.model,
            mode=args.mode,
            num_workers=num_workers,
            epochs=args.epochs,
            batch_size=args.batch_size,
            image_size=args.image_size,
            data_dir=args.data_dir,
            device=device,
            resume=args.resume,
            server_checkpoint_path=_server_checkpoint_path(args.checkpoint_dir, args.model, args.mode, args.max_staleness),
            progress_path=_worker_progress_path(args.checkpoint_dir, args.model, args.mode, args.max_staleness, worker_id),
            checkpoint_every=args.checkpoint_every,
        )
        os.makedirs(args.results_dir, exist_ok=True)
        with open(_worker_stats_path(args.results_dir, worker_id), "w") as f:
            json.dump(stats, f)

        rpc.shutdown()


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--model", required=True, choices=["resnet50", "densenet121", "vgg16"])
    parser.add_argument("--mode", required=True, choices=["sync", "async", "staleness_bounded"])
    parser.add_argument("--num-workers", type=int, default=4)
    parser.add_argument("--epochs", type=int, default=20)
    parser.add_argument("--batch-size", type=int, default=64)
    parser.add_argument("--lr", type=float, default=1e-3)
    parser.add_argument("--image-size", type=int, default=224)
    parser.add_argument("--max-staleness", type=int, default=2,
                         help="Only used when --mode staleness_bounded.")
    parser.add_argument("--data-dir", default="./data")
    parser.add_argument("--results-dir", default="./results/parameter_server")
    parser.add_argument("--checkpoint-dir", default="./results/parameter_server/checkpoints")
    parser.add_argument("--resume", action="store_true",
                         help="Resume from saved per-worker progress + the server's last checkpoint, if any.")
    parser.add_argument("--checkpoint-every", type=int, default=5,
                         help="Worker 0 asks the server to snapshot itself every N epochs (plus always on the last epoch).")
    args = parser.parse_args()

    os.makedirs(args.results_dir, exist_ok=True)
    world_size = args.num_workers + 1  # +1 for the "ps" process
    mp.spawn(_run_process, args=(world_size, args), nprocs=world_size, join=True)


if __name__ == "__main__":
    main()

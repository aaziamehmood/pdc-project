"""
Fully Sharded Data Parallel (FSDP) training/benchmark script — the memory-
efficient counterpart to train_ddp.py. Same models, same data, same metrics,
so results are directly comparable in the benchmark table.

Example (2 GPUs, VGG16, CIFAR-10, 10 epochs):
    torchrun --nproc_per_node=2 -m src.ddp_fsdp.train_fsdp \
        --model vgg16 --epochs 10 --batch-size 64
"""
from __future__ import annotations

import argparse
import functools
import os
import time

import torch
import torch.distributed as dist
import torch.nn as nn
from torch.distributed.fsdp import FullyShardedDataParallel as FSDP
from torch.distributed.fsdp import FullStateDictConfig, StateDictType
from torch.distributed.fsdp.wrap import size_based_auto_wrap_policy

from src.common.bench_utils import (
    RunRecord,
    append_record,
    cuda_timer,
    log_env_info,
    peak_gpu_memory_mb,
    reset_gpu_memory_stats,
)
from src.common.data import get_cifar10_loaders
from src.common.gdrive_sync import download_if_configured, upload_if_configured
from src.common.models import get_model


def setup_distributed() -> tuple[int, int, int]:
    rank = int(os.environ["RANK"])
    world_size = int(os.environ["WORLD_SIZE"])
    local_rank = int(os.environ["LOCAL_RANK"])
    backend = "nccl" if torch.cuda.is_available() else "gloo"
    dist.init_process_group(backend=backend, rank=rank, world_size=world_size)
    if torch.cuda.is_available():
        torch.cuda.set_device(local_rank)
    return rank, world_size, local_rank


def cleanup_distributed() -> None:
    if dist.is_initialized():
        dist.destroy_process_group()


@torch.no_grad()
def evaluate(model: nn.Module, loader, device) -> float:
    model.eval()
    correct, total = 0, 0
    for images, labels in loader:
        images, labels = images.to(device), labels.to(device)
        preds = model(images).argmax(dim=1)
        correct += (preds == labels).sum().item()
        total += labels.size(0)
    model.train()
    return 100.0 * correct / total


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--model", required=True, choices=["vgg16", "efficientnet_v2_s", "convnext_large"])
    parser.add_argument("--epochs", type=int, default=10)
    parser.add_argument("--batch-size", type=int, default=64)
    parser.add_argument("--lr", type=float, default=1e-3)
    parser.add_argument("--image-size", type=int, default=224)
    parser.add_argument("--data-dir", default="./data")
    parser.add_argument("--min-wrap-params", type=int, default=1_000_000,
                         help="Auto-wrap policy: shard any submodule with at least this many params.")
    parser.add_argument("--results-csv", default="./results/ddp_fsdp/ddp_fsdp_results.csv")
    parser.add_argument("--checkpoint-dir", default="./results/ddp_fsdp/checkpoints")
    parser.add_argument("--resume", action="store_true",
                         help="If a checkpoint for this model exists, resume training from it instead of starting over.")
    args = parser.parse_args()

    rank, world_size, local_rank = setup_distributed()
    device = torch.device(f"cuda:{local_rank}" if torch.cuda.is_available() else "cpu")

    if rank == 0:
        log_env_info("./results/ddp_fsdp/env_info.json")

    train_loader, test_loader, train_sampler = get_cifar10_loaders(
        data_dir=args.data_dir,
        batch_size=args.batch_size,
        image_size=args.image_size,
        distributed=True,
        world_size=world_size,
        rank=rank,
    )

    model = get_model(args.model, num_classes=10).to(device)
    auto_wrap_policy = functools.partial(
        size_based_auto_wrap_policy, min_num_params=args.min_wrap_params
    )
    model = FSDP(model, auto_wrap_policy=auto_wrap_policy, device_id=local_rank if torch.cuda.is_available() else None)

    criterion = nn.CrossEntropyLoss()
    optimizer = torch.optim.SGD(model.parameters(), lr=args.lr, momentum=0.9, weight_decay=5e-4)

    # --- Checkpoint / resume -------------------------------------------------
    # FSDP shards the model, so saving/loading its full weights is a collective
    # operation: every rank must enter the state_dict_type() context together
    # (even though only rank 0 ends up writing/reading the actual file).
    # Skipping this on any rank would hang exactly like the eval bug did.
    ckpt_path = os.path.join(args.checkpoint_dir, f"{args.model}_fsdp.pt")
    full_state_cfg = FullStateDictConfig(offload_to_cpu=True, rank0_only=True)
    start_epoch = 0
    elapsed_so_far = 0.0
    images_so_far = 0
    final_loss = 0.0
    if args.resume and rank == 0 and not os.path.exists(ckpt_path):
        # No local file (e.g. a brand new Kaggle session after a full reset)
        # — try pulling it from Google Drive first. No-op if unconfigured.
        download_if_configured(ckpt_path, drive_name=f"{args.model}_fsdp.pt")
    dist.barrier()  # other ranks wait until rank 0's download attempt is done
    if args.resume and os.path.exists(ckpt_path):
        # Every rank reads the same file from disk (cheap, no real comms) and
        # every rank calls load_state_dict together — loading a full FSDP
        # state dict is collective too, just like saving. Gating this to
        # rank 0 only (an earlier draft of this fix did that) would hang
        # exactly like the original bug did.
        ckpt = torch.load(ckpt_path, map_location="cpu")
        with FSDP.state_dict_type(model, StateDictType.FULL_STATE_DICT, full_state_cfg):
            model.load_state_dict(ckpt["model_state"])
        start_epoch = ckpt["epoch"] + 1
        elapsed_so_far = ckpt.get("elapsed_so_far", 0.0)
        images_so_far = ckpt.get("images_so_far", 0)
        final_loss = ckpt.get("final_loss", 0.0)
        if rank == 0:
            print(f"[FSDP][{args.model}] Resuming from epoch {start_epoch} (checkpoint found)")
        if start_epoch >= args.epochs and rank == 0:
            # Training itself already finished last time (this is exactly
            # the bug you hit — crashed during evaluation, after training
            # was done). The loop below runs zero epochs and falls straight
            # through to evaluate()+record-saving using the loaded weights —
            # that's intentional, don't skip it.
            print(f"[FSDP][{args.model}] Training already complete — re-running evaluation only.")

    reset_gpu_memory_stats()
    total_images = 0  # images trained THIS run only; added to images_so_far below
    run_start = time.perf_counter()

    with cuda_timer() as timer:
        for epoch in range(start_epoch, args.epochs):
            train_sampler.set_epoch(epoch)
            for images, labels in train_loader:
                images, labels = images.to(device, non_blocking=True), labels.to(device, non_blocking=True)
                optimizer.zero_grad(set_to_none=True)
                outputs = model(images)
                loss = criterion(outputs, labels)
                loss.backward()
                optimizer.step()
                total_images += images.size(0) * world_size
                final_loss = loss.item()
            if rank == 0:
                print(f"[FSDP][{args.model}] epoch {epoch + 1}/{args.epochs} loss={final_loss:.4f}")
            # every rank enters together (collective); only rank 0 writes the file
            with FSDP.state_dict_type(model, StateDictType.FULL_STATE_DICT, full_state_cfg):
                cpu_state = model.state_dict()
            if rank == 0:
                os.makedirs(args.checkpoint_dir, exist_ok=True)
                torch.save(
                    {"epoch": epoch, "model_state": cpu_state, "final_loss": final_loss,
                     "elapsed_so_far": elapsed_so_far + (time.perf_counter() - run_start),
                     "images_so_far": images_so_far + total_images},
                    ckpt_path,
                )
                # Push to Drive too — this is what actually survives a full
                # Kaggle session reset, not just a process-level crash.
                upload_if_configured(ckpt_path, drive_name=f"{args.model}_fsdp.pt")
            dist.barrier()  # make sure rank 0 finishes writing (+ uploading) before anyone moves on

    elapsed = elapsed_so_far + timer["elapsed"]
    total_images += images_so_far
    # NOTE: FSDP shards the model across ranks, so even a forward pass needs
    # every rank to participate in the internal all-gather that reassembles
    # it. Unlike DDP (full model copy per rank), evaluate() must run on
    # ALL ranks here, not just rank 0 — otherwise rank 0 waits forever for
    # a collective op that a skipped rank never joins, and NCCL's watchdog
    # eventually kills the whole job (this is exactly what you hit).
    acc = evaluate(model, test_loader, device)
    peak_mem = peak_gpu_memory_mb()

    if rank == 0:
        record = RunRecord(
            strategy="fsdp",
            model=args.model,
            dataset="cifar10",
            world_size=world_size,
            epochs=args.epochs,
            batch_size=args.batch_size,
            train_time_sec=elapsed,
            peak_mem_mb=peak_mem,
            final_train_loss=final_loss,
            test_accuracy=acc,
            throughput_img_per_sec=total_images / elapsed,
        )
        append_record(record, args.results_csv)
        print(f"[FSDP][{args.model}] DONE in {elapsed:.2f}s | acc={acc:.2f}% | peak_mem={peak_mem:.1f}MB")

    cleanup_distributed()


if __name__ == "__main__":
    main()

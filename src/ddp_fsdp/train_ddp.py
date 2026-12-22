"""
Distributed Data Parallel (DDP) training/benchmark script.

Reproduces Experiment 1 of Ovi (2025), arXiv:2505.12832, at a scale that fits
free multi-GPU notebooks (Kaggle's 2x T4) instead of the paper's 2x/4x A100
cluster. Run with torchrun so it spawns one process per GPU.

Example (2 GPUs, VGG16, CIFAR-10, 10 epochs — matches the paper's setup):
    torchrun --nproc_per_node=2 -m src.ddp_fsdp.train_ddp \
        --model vgg16 --epochs 10 --batch-size 64

Run the whole model sweep with scripts/run_ddp_fsdp_sweep.sh instead of
calling this file directly for every model.
"""
from __future__ import annotations

import argparse
import os
import time

import torch
import torch.distributed as dist
import torch.nn as nn
from torch.nn.parallel import DistributedDataParallel as DDP

from src.common.bench_utils import (
    RunRecord,
    append_record,
    cuda_timer,
    log_env_info,
    peak_gpu_memory_mb,
    reset_gpu_memory_stats,
)
from src.common.data import get_cifar10_loaders
from src.common.models import get_model
from src.common.gdrive_sync import download_if_configured, upload_if_configured


def setup_distributed() -> tuple[int, int, int]:
    """Reads the env vars torchrun sets and initializes the process group."""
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
    model = DDP(model, device_ids=[local_rank] if torch.cuda.is_available() else None)

    criterion = nn.CrossEntropyLoss()
    optimizer = torch.optim.SGD(model.parameters(), lr=args.lr, momentum=0.9, weight_decay=5e-4)

    # --- Checkpoint / resume -------------------------------------------------
    # If this crashes (bug, Kaggle disconnect, timeout, anything) partway
    # through a long run, re-running with --resume picks up from the last
    # finished epoch instead of starting the whole thing over.
    ckpt_path = os.path.join(args.checkpoint_dir, f"{args.model}_ddp.pt")
    start_epoch = 0
    elapsed_so_far = 0.0
    images_so_far = 0
    final_loss = 0.0
    if args.resume and rank == 0 and not os.path.exists(ckpt_path):
        # Local file doesn't exist (e.g. brand new Kaggle session after a full
        # reset) — try pulling it down from Google Drive before giving up and
        # starting from scratch. No-op if Drive sync isn't configured.
        download_if_configured(ckpt_path, drive_name=f"{args.model}_ddp.pt")
    dist.barrier()  # other ranks wait until rank 0's download attempt is done
    if args.resume and os.path.exists(ckpt_path):
        ckpt = torch.load(ckpt_path, map_location=device)
        model.module.load_state_dict(ckpt["model_state"])
        optimizer.load_state_dict(ckpt["optimizer_state"])
        start_epoch = ckpt["epoch"] + 1
        elapsed_so_far = ckpt.get("elapsed_so_far", 0.0)
        images_so_far = ckpt.get("images_so_far", 0)
        final_loss = ckpt.get("final_loss", 0.0)
        if rank == 0:
            print(f"[DDP][{args.model}] Resuming from epoch {start_epoch} (checkpoint found)")
        if start_epoch >= args.epochs and rank == 0:
            # Training itself already finished last time (e.g. it crashed
            # during evaluation, exactly like the FSDP bug this fix is for).
            # The loop below will simply run zero epochs and fall straight
            # through to evaluate()+record-saving using the loaded weights —
            # that's intentional, don't skip it.
            print(f"[DDP][{args.model}] Training already complete — re-running evaluation only.")

    reset_gpu_memory_stats()
    total_images = 0  # images trained THIS run only; added to images_so_far below
    run_start = time.perf_counter()  # plain wall clock, for accurate per-epoch checkpoint timing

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
                total_images += images.size(0) * world_size  # aggregate across all ranks
                final_loss = loss.item()
            if rank == 0:
                print(f"[DDP][{args.model}] epoch {epoch + 1}/{args.epochs} loss={final_loss:.4f}")
                os.makedirs(args.checkpoint_dir, exist_ok=True)
                torch.save(
                    {"epoch": epoch, "model_state": model.module.state_dict(),
                     "optimizer_state": optimizer.state_dict(),
                     "final_loss": final_loss,
                     "elapsed_so_far": elapsed_so_far + (time.perf_counter() - run_start),
                     "images_so_far": images_so_far + total_images},
                    ckpt_path,
                )
                # Push to Drive too — this is what actually survives a full
                # Kaggle/Colab session reset, not just a script-level crash.
                # No-op if Drive sync isn't configured; never fatal if it fails.
                upload_if_configured(ckpt_path, drive_name=f"{args.model}_ddp.pt")
            dist.barrier()  # make sure rank 0 finishes writing (+ uploading) before anyone moves on

    # timer["elapsed"] only covers epochs run THIS process; add time banked
    # from earlier (interrupted) runs so train_time_sec reflects the whole job.
    elapsed = elapsed_so_far + timer["elapsed"]
    total_images += images_so_far
    acc = evaluate(model, test_loader, device) if rank == 0 else 0.0
    peak_mem = peak_gpu_memory_mb()

    if rank == 0:
        record = RunRecord(
            strategy="ddp",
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
        print(f"[DDP][{args.model}] DONE in {elapsed:.2f}s | acc={acc:.2f}% | peak_mem={peak_mem:.1f}MB")

    cleanup_distributed()


if __name__ == "__main__":
    main()

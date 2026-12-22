"""
Parameter Server worker: pulls the latest weights, computes a gradient on its
own MNIST shard, and pushes that gradient back to the "ps" RPC process —
the classic Downpour-SGD-style worker loop the reference paper's Parameter
Server experiment builds on (Ovi, 2025, arXiv:2505.12832, Sec. IV).
"""
from __future__ import annotations

import json
import os
import time

import torch
import torch.distributed.rpc as rpc
import torch.nn as nn

from src.common.bench_utils import peak_gpu_memory_mb, reset_gpu_memory_stats
from src.common.data import get_mnist_loaders
from src.common.gdrive_sync import download_if_configured, upload_if_configured
from src.common.models import get_model
from src.parameter_server.ps_server import rpc_checkpoint, rpc_get_weights, rpc_push_gradients


def _load_weights_into(model: nn.Module, weights: list[torch.Tensor]) -> None:
    with torch.no_grad():
        for p, w in zip(model.parameters(), weights):
            p.copy_(w.to(p.device))


def run_worker(
    worker_id: int,
    model_name: str,
    mode: str,
    num_workers: int,
    epochs: int,
    batch_size: int,
    image_size: int,
    data_dir: str,
    device: torch.device,
    resume: bool = False,
    server_checkpoint_path: str | None = None,
    progress_path: str | None = None,
    checkpoint_every: int = 5,
) -> dict:
    """Blocking training loop executed inside the worker's own process.

    Crash/resume design (deliberately simple, and testable without a GPU
    since this whole experiment is CPU-only):
      - Each worker writes its OWN tiny progress file after every epoch
        (last completed epoch + running totals). On --resume, a worker reads
        its own file and skips straight to its next unfinished epoch — no
        cross-process coordination needed for this part.
      - Only worker 0 periodically asks the server to snapshot its model to
        disk (every `checkpoint_every` epochs), so a crash loses at most that
        many epochs of server-side progress, without every worker hammering
        disk with redundant saves of the same (possibly large) model.
    """
    train_loader, _ = get_mnist_loaders(
        data_dir=data_dir,
        batch_size=batch_size,
        image_size=image_size,
        worker_id=worker_id,
        num_workers_total=num_workers,
    )

    local_model = get_model(model_name, num_classes=10, grayscale=True).to(device)
    criterion = nn.CrossEntropyLoss()

    reset_gpu_memory_stats()

    start_epoch = 0
    elapsed_so_far = 0.0
    images_so_far = 0
    final_loss = 0.0
    if resume and progress_path and not os.path.exists(progress_path):
        # No local progress file (e.g. a brand new Colab/Kaggle session) — try
        # pulling this worker's progress from Google Drive first. Tiny file,
        # no-op if Drive sync isn't configured.
        download_if_configured(progress_path, drive_name=os.path.basename(progress_path))
    if resume and progress_path and os.path.exists(progress_path):
        with open(progress_path) as f:
            prog = json.load(f)
        start_epoch = prog["last_completed_epoch"] + 1
        elapsed_so_far = prog.get("elapsed_so_far", 0.0)
        images_so_far = prog.get("images_so_far", 0)
        final_loss = prog.get("final_loss", 0.0)
        print(f"[PS worker {worker_id}][{mode}] Resuming from epoch {start_epoch} (progress file found)")

    total_images = 0  # this run only; combined with images_so_far below
    start = time.perf_counter()

    for epoch in range(start_epoch, epochs):
        for images, labels in train_loader:
            images, labels = images.to(device), labels.to(device)

            weights, version = rpc.rpc_sync("ps", rpc_get_weights)
            _load_weights_into(local_model, weights)

            local_model.zero_grad(set_to_none=True)
            outputs = local_model(images)
            loss = criterion(outputs, labels)
            loss.backward()
            grads = [p.grad.detach().cpu().clone() for p in local_model.parameters()]

            rpc.rpc_sync("ps", rpc_push_gradients, args=(worker_id, version, grads))

            total_images += images.size(0)
            final_loss = loss.item()
        print(f"[PS worker {worker_id}][{mode}] epoch {epoch + 1}/{epochs} loss={final_loss:.4f}")

        if progress_path:
            os.makedirs(os.path.dirname(progress_path), exist_ok=True)
            with open(progress_path, "w") as f:
                json.dump(
                    {
                        "last_completed_epoch": epoch,
                        "elapsed_so_far": elapsed_so_far + (time.perf_counter() - start),
                        "images_so_far": images_so_far + total_images,
                        "final_loss": final_loss,
                    },
                    f,
                )
            # Tiny file, cheap to push every epoch — this (not the local file)
            # is what survives a full session reset.
            upload_if_configured(progress_path, drive_name=os.path.basename(progress_path))

        is_last_epoch = epoch == epochs - 1
        if worker_id == 0 and server_checkpoint_path and ((epoch + 1) % checkpoint_every == 0 or is_last_epoch):
            try:
                rpc.rpc_sync("ps", rpc_checkpoint, args=(server_checkpoint_path,))
            except Exception as e:  # noqa: BLE001 - a failed checkpoint must never kill training
                print(f"[PS worker {worker_id}][{mode}] checkpoint request failed (non-fatal): {e}")

    elapsed = elapsed_so_far + (time.perf_counter() - start)
    total_images += images_so_far
    return {
        "worker_id": worker_id,
        "elapsed": elapsed,
        "total_images": total_images,
        "final_loss": final_loss,
        "peak_mem_mb": peak_gpu_memory_mb(),
    }

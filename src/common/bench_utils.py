"""
Shared benchmarking utilities: timers, GPU memory sampling, CSV logging, and
speedup/efficiency computation — used identically by every experiment so the
final comparison tables are apples-to-apples.
"""
from __future__ import annotations

import csv
import json
import os
import time
from contextlib import contextmanager
from dataclasses import dataclass, asdict, field
from typing import Optional

import torch


@contextmanager
def cuda_timer():
    """Context manager returning elapsed wall-clock seconds (CUDA-synchronized
    when a GPU is present, so timings are not polluted by async kernel launches)."""
    if torch.cuda.is_available():
        torch.cuda.synchronize()
    start = time.perf_counter()
    timer_box = {"elapsed": None}
    try:
        yield timer_box
    finally:
        if torch.cuda.is_available():
            torch.cuda.synchronize()
        timer_box["elapsed"] = time.perf_counter() - start


def peak_gpu_memory_mb(device: Optional[int] = None) -> float:
    if not torch.cuda.is_available():
        return 0.0
    return torch.cuda.max_memory_allocated(device) / (1024 ** 2)


def reset_gpu_memory_stats(device: Optional[int] = None) -> None:
    if torch.cuda.is_available():
        torch.cuda.reset_peak_memory_stats(device)


@dataclass
class RunRecord:
    strategy: str              # "ddp" | "fsdp" | "ps_sync" | "ps_async" | "ps_staleness_bounded"
    model: str                 # e.g. "vgg16"
    dataset: str                # e.g. "cifar10"
    world_size: int             # number of GPUs / workers
    epochs: int
    batch_size: int
    train_time_sec: float
    peak_mem_mb: float
    final_train_loss: float
    test_accuracy: float
    throughput_img_per_sec: float
    extra: dict = field(default_factory=dict)

    def to_row(self) -> dict:
        row = asdict(self)
        row.pop("extra")
        row.update(self.extra)
        return row


def append_record(record: RunRecord, csv_path: str) -> None:
    """Append one benchmark result to a CSV, creating the file/header if needed."""
    os.makedirs(os.path.dirname(csv_path), exist_ok=True)
    row = record.to_row()
    file_exists = os.path.isfile(csv_path)
    with open(csv_path, "a", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(row.keys()))
        if not file_exists:
            writer.writeheader()
        writer.writerow(row)
    # Also keep a JSON-lines copy (easier to re-load with exact types in Python).
    jsonl_path = csv_path.replace(".csv", ".jsonl")
    with open(jsonl_path, "a") as f:
        f.write(json.dumps(row) + "\n")


def speedup(baseline_time: float, compare_time: float) -> float:
    """How many times faster `compare_time` is than `baseline_time`.
    >1 means compare is faster; <1 means compare is slower."""
    return baseline_time / compare_time


def parallel_efficiency(speedup_value: float, world_size: int) -> float:
    """Standard strong-scaling efficiency = speedup / num_workers (1.0 = perfect)."""
    return speedup_value / world_size


def log_env_info(path: str) -> None:
    """Dump a small JSON describing the run environment, for reproducibility
    and so the report can state exactly what hardware produced each number."""
    info = {
        "torch_version": torch.__version__,
        "cuda_available": torch.cuda.is_available(),
        "cuda_device_count": torch.cuda.device_count() if torch.cuda.is_available() else 0,
        "cuda_device_names": [
            torch.cuda.get_device_name(i) for i in range(torch.cuda.device_count())
        ]
        if torch.cuda.is_available()
        else [],
    }
    os.makedirs(os.path.dirname(path), exist_ok=True)
    with open(path, "w") as f:
        json.dump(info, f, indent=2)

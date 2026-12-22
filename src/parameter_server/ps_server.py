"""
Parameter Server core logic, built on torch.distributed.rpc.

Design choice (deliberately simple for a semester project): the server keeps
ONE module-level ParameterServer instance that lives inside the "ps" RPC
process. Workers never hold a reference to the Python object itself — they
call plain module-level functions (rpc_get_weights, rpc_push_gradients_*)
through `rpc.rpc_sync("ps", fn, args=...)`, and those functions execute
*inside the ps process* and touch the global instance there. This avoids the
extra RRef hand-off dance and is easy to reason about / explain in a report.

Three modes, selected by --mode in run_ps_experiment.py:

  sync                  : classic Bulk-Synchronous-Parallel PS. The server
                          blocks until every worker has pushed a gradient for
                          the current round, averages them, applies ONE
                          update, then releases all workers together.
                          Matches the paper's "Synchronous" setting.

  async                 : classic fully asynchronous PS (Dean et al., 2012,
                          "Downpour SGD"). The server applies every incoming
                          gradient immediately, with no staleness correction.
                          Matches the paper's "Asynchronous" setting, reported
                          there as ~28% faster but 4-17% less accurate.

  staleness_bounded      : OUR IMPROVEMENT. Same code path as async, but a
                          gradient whose staleness (= current server version
                          minus the version the worker computed it against)
                          exceeds --max-staleness is down-scaled before being
                          applied, softly approximating Stale Synchronous
                          Parallel (SSP, Ho et al., NeurIPS 2013). Goal:
                          recover most of sync's accuracy while keeping most
                          of async's speed. See src/parameter_server/README.md
                          for the ablation plan over --max-staleness.
"""
from __future__ import annotations

import threading
from typing import List, Optional

import torch

from src.common.gdrive_sync import upload_if_configured


class ParameterServer:
    def __init__(self, model: torch.nn.Module, lr: float, mode: str, num_workers: int, max_staleness: int = 0):
        self.model = model
        self.lr = lr
        self.mode = mode
        self.num_workers = num_workers
        self.max_staleness = max_staleness

        self.version = 0
        self.lock = threading.Lock()
        self.cond = threading.Condition(self.lock)
        self.pending_grads: dict[int, List[torch.Tensor]] = {}

        # Diagnostics, surfaced into the benchmark report / ablation plots.
        self.total_updates_applied = 0
        self.total_updates_scaled_down = 0

    def _snapshot(self):
        return [p.detach().cpu().clone() for p in self.model.parameters()], self.version

    def get_weights(self):
        with self.lock:
            return self._snapshot()

    def push_gradients_sync(self, worker_id: int, grad_version: int, grads: List[torch.Tensor]):
        with self.cond:
            self.pending_grads[worker_id] = grads
            if len(self.pending_grads) < self.num_workers:
                self.cond.wait_for(lambda: worker_id not in self.pending_grads)
                return self._snapshot()

            # This call completed the cohort: average all pending grads, apply once.
            stacked = [torch.stack(g).mean(dim=0) for g in zip(*self.pending_grads.values())]
            with torch.no_grad():
                for p, g in zip(self.model.parameters(), stacked):
                    p -= self.lr * g
            self.version += 1
            self.total_updates_applied += 1
            self.pending_grads.clear()
            self.cond.notify_all()
            return self._snapshot()

    def push_gradients_async(self, worker_id: int, grad_version: int, grads: List[torch.Tensor]):
        with self.lock:
            staleness = max(0, self.version - grad_version)
            scale = 1.0
            if self.mode == "staleness_bounded" and staleness > self.max_staleness:
                # Soft penalty: the further past the staleness budget, the
                # smaller a step this gradient is allowed to take.
                scale = 1.0 / (1 + (staleness - self.max_staleness))
                self.total_updates_scaled_down += 1

            with torch.no_grad():
                for p, g in zip(self.model.parameters(), grads):
                    p -= self.lr * scale * g
            self.version += 1
            self.total_updates_applied += 1
            return self._snapshot()

    def stats(self) -> dict:
        with self.lock:
            return {
                "version": self.version,
                "total_updates_applied": self.total_updates_applied,
                "total_updates_scaled_down": self.total_updates_scaled_down,
            }

    def save_checkpoint(self, path: str) -> None:
        """Snapshot the server's master model + counters to disk. Cheap and
        safe to call mid-run: just takes the lock, copies, writes — no
        coordination with workers needed (unlike FSDP's collective save)."""
        import os as _os
        with self.lock:
            state = {
                "model_state": self.model.state_dict(),
                "version": self.version,
                "total_updates_applied": self.total_updates_applied,
                "total_updates_scaled_down": self.total_updates_scaled_down,
            }
        _os.makedirs(_os.path.dirname(path), exist_ok=True)
        torch.save(state, path)
        # Push to Drive too — the local file alone won't survive a full
        # Colab/Kaggle session reset. No-op if Drive sync isn't configured.
        upload_if_configured(path, drive_name=_os.path.basename(path))


# ---------------------------------------------------------------------------
# Module-level singleton + free functions, so RPC calls stay simple:
#   rpc.rpc_sync("ps", rpc_get_weights)
#   rpc.rpc_sync("ps", rpc_push_gradients, args=(worker_id, version, grads))
# ---------------------------------------------------------------------------
_SERVER: Optional[ParameterServer] = None


def init_server(
    model: torch.nn.Module, lr: float, mode: str, num_workers: int, max_staleness: int = 0,
    initial_version: int = 0, initial_updates_applied: int = 0, initial_updates_scaled_down: int = 0,
) -> None:
    global _SERVER
    _SERVER = ParameterServer(model, lr, mode, num_workers, max_staleness)
    # Seed counters from a resumed checkpoint, if any (model weights are
    # already loaded into `model` by the caller before this is called).
    _SERVER.version = initial_version
    _SERVER.total_updates_applied = initial_updates_applied
    _SERVER.total_updates_scaled_down = initial_updates_scaled_down


def rpc_get_weights():
    assert _SERVER is not None, "Parameter server not initialized on this process"
    return _SERVER.get_weights()


def rpc_push_gradients(worker_id: int, grad_version: int, grads: List[torch.Tensor]):
    assert _SERVER is not None, "Parameter server not initialized on this process"
    if _SERVER.mode == "sync":
        return _SERVER.push_gradients_sync(worker_id, grad_version, grads)
    return _SERVER.push_gradients_async(worker_id, grad_version, grads)


def rpc_get_stats() -> dict:
    assert _SERVER is not None, "Parameter server not initialized on this process"
    return _SERVER.stats()


def rpc_get_final_model_state():
    assert _SERVER is not None, "Parameter server not initialized on this process"
    return _SERVER.model.state_dict()


def rpc_checkpoint(path: str) -> None:
    """Called by a worker (see ps_worker.py) every few epochs to ask the
    server to snapshot itself. Non-fatal if it fails — the worker wraps this
    call so a checkpoint hiccup never kills an otherwise-fine training run."""
    assert _SERVER is not None, "Parameter server not initialized on this process"
    _SERVER.save_checkpoint(path)

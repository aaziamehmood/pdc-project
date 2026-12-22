#!/usr/bin/env bash
# Runs the full Parameter Server sweep: 3 models x {sync, async} baseline,
# plus the staleness_bounded improvement at several --max-staleness values
# (the ablation the report's "Proposed Improvement" section is built on).
#
# Usage:
#   bash scripts/run_ps_sweep.sh
#
# This is CPU-friendly (no GPU required) — fine to run inside your VM lab
# environment, or in a Colab/Kaggle CPU session if you don't want to spend
# GPU quota on it.

# NOTE: no `set -e` here on purpose. Each run below is checked and guarded
# individually (see run_one() / the already-done skip) so that ONE crashed
# or interrupted combination does not take down the rest of the sweep — the
# crash-recovery is "skip what's already recorded, keep going", not a hard
# abort. set -u / pipefail still apply so a genuine typo/bug still surfaces.
set -uo pipefail

NUM_WORKERS="${NUM_WORKERS:-4}"
EPOCHS="${EPOCHS:-20}"
BATCH_SIZE="${BATCH_SIZE:-64}"
# On Colab, point this at a mounted Drive path (e.g.
# /content/drive/MyDrive/pdc_checkpoints) so checkpoints survive a full
# session reset with zero extra sync code — the notebook's Drive-mount cell
# sets this env var for you automatically.
CHECKPOINT_DIR="${CHECKPOINT_DIR:-./results/parameter_server/checkpoints}"
MODELS=("resnet50" "densenet121" "vgg16")
STALENESS_VALUES=(0 1 2 4 8)
RESULTS_CSV="./results/parameter_server/ps_results.csv"

# Two layers of crash protection, same reasoning as the DDP/FSDP sweep:
#  1. --resume: survives the Python process crashing while the session/VM is
#     still alive, AND survives a full Colab/Kaggle session reset, because
#     every checkpoint/progress file is synced to Google Drive right after
#     it's saved locally (see src/common/gdrive_sync.py). Needs the one-time
#     Drive setup in the notebook; without it, this still protects you
#     against a plain script crash, just not a full session loss.
#  2. skip_if_done: an already-recorded combination is skipped on re-run.
for model in "${MODELS[@]}"; do
  echo "=============================================="
  echo "Baselines | model=${model}"
  echo "=============================================="

  if python3 scripts/skip_if_done.py "${RESULTS_CSV}" model="${model}" strategy=ps_sync >/dev/null 2>&1; then
    echo "SKIP (already in results CSV): sync | model=${model}"
  else
    python -m src.parameter_server.run_ps_experiment \
      --model "${model}" --mode sync --num-workers "${NUM_WORKERS}" \
      --epochs "${EPOCHS}" --batch-size "${BATCH_SIZE}" --checkpoint-dir "${CHECKPOINT_DIR}" --resume \
      || echo "FAILED (continuing sweep): sync | model=${model}"
  fi

  if python3 scripts/skip_if_done.py "${RESULTS_CSV}" model="${model}" strategy=ps_async >/dev/null 2>&1; then
    echo "SKIP (already in results CSV): async | model=${model}"
  else
    python -m src.parameter_server.run_ps_experiment \
      --model "${model}" --mode async --num-workers "${NUM_WORKERS}" \
      --epochs "${EPOCHS}" --batch-size "${BATCH_SIZE}" --checkpoint-dir "${CHECKPOINT_DIR}" --resume \
      || echo "FAILED (continuing sweep): async | model=${model}"
  fi

  for k in "${STALENESS_VALUES[@]}"; do
    if python3 scripts/skip_if_done.py "${RESULTS_CSV}" model="${model}" strategy=ps_staleness_bounded max_staleness="${k}" >/dev/null 2>&1; then
      echo "SKIP (already in results CSV): staleness_bounded | model=${model} | max_staleness=${k}"
      continue
    fi
    echo "---- staleness_bounded | model=${model} | max_staleness=${k} ----"
    python -m src.parameter_server.run_ps_experiment \
      --model "${model}" --mode staleness_bounded --num-workers "${NUM_WORKERS}" \
      --epochs "${EPOCHS}" --batch-size "${BATCH_SIZE}" --max-staleness "${k}" --checkpoint-dir "${CHECKPOINT_DIR}" --resume \
      || echo "FAILED (continuing sweep): staleness_bounded | model=${model} | max_staleness=${k}"
  done
done

echo "Sweep complete (or safely re-run). Results in ${RESULTS_CSV}"
echo "If anything above says FAILED, re-run this same script — completed combinations are skipped automatically."

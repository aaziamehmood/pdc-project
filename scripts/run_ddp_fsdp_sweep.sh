#!/usr/bin/env bash
# Runs the full DDP vs FSDP sweep: 3 models x 2 strategies x {2,4} GPUs
# (use whichever GPU counts you actually have — Kaggle gives 2x T4, so the
# "4" rows are naturally skipped there and left as future work in the report).
#
# Usage (from the project root, inside your Kaggle/Colab GPU notebook):
#   bash scripts/run_ddp_fsdp_sweep.sh
#
# Override NUM_GPUS to 1 or 2 depending on what the notebook actually gives you:
#   NUM_GPUS=2 bash scripts/run_ddp_fsdp_sweep.sh

# NOTE: no `set -e` — one crashed combination should not take down the rest
# of the sweep. set -u / pipefail still apply.
set -uo pipefail

NUM_GPUS="${NUM_GPUS:-2}"
EPOCHS="${EPOCHS:-10}"
BATCH_SIZE="${BATCH_SIZE:-64}"
MODELS=("vgg16" "efficientnet_v2_s" "convnext_large")
STRATEGIES=("train_ddp:ddp" "train_fsdp:fsdp")  # module:strategy-name-in-csv
RESULTS_CSV="./results/ddp_fsdp/ddp_fsdp_results.csv"

# Two layers of crash protection:
#  1. --resume: each run checkpoints every epoch under
#     results/ddp_fsdp/checkpoints/, AND syncs that checkpoint to Google
#     Drive right after saving it locally (see src/common/gdrive_sync.py).
#     This is what actually survives a full Kaggle session reset — Drive has
#     no size limit like GitHub's 100MB cap, so even VGG16/ConvNeXt_Large
#     checkpoints (500MB-1GB+) sync fine. Needs the one-time Drive setup in
#     the notebook; if you skip that setup, this still protects you against
#     a plain script crash within the same alive session, just not a full
#     session loss.
#  2. skip_if_done: a (model, strategy) combination already recorded in the
#     results CSV is skipped on re-run.
for model in "${MODELS[@]}"; do
  for pair in "${STRATEGIES[@]}"; do
    module="${pair%%:*}"
    strategy="${pair##*:}"

    if python3 scripts/skip_if_done.py "${RESULTS_CSV}" model="${model}" strategy="${strategy}" >/dev/null 2>&1; then
      echo "SKIP (already in results CSV): ${strategy} | model=${model}"
      continue
    fi

    echo "=============================================="
    echo "Running ${strategy} | model=${model} | gpus=${NUM_GPUS}"
    echo "=============================================="
    torchrun --nproc_per_node="${NUM_GPUS}" -m "src.ddp_fsdp.${module}" \
      --model "${model}" \
      --epochs "${EPOCHS}" \
      --batch-size "${BATCH_SIZE}" \
      --resume \
      || echo "FAILED (continuing sweep): ${strategy} | model=${model}"
  done
done

echo "Sweep complete (or safely re-run). Results in ${RESULTS_CSV}"
echo "If anything above says FAILED, re-run this same script — completed combinations are skipped automatically."

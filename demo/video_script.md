# Demo Video Script / Outline
*(target: 4-6 minutes, screen recording + voiceover)*

## Segment 1 — Hook + context (0:00-0:30)
**Screen:** Title card or the paper's arXiv abstract page.
**Say:** "Training a neural network across multiple GPUs sounds simple — until you have to pick between three fundamentally different ways to do it, each with a hidden trade-off. I reproduced a 2025 study comparing those three strategies, found the clearest weak spot it exposed, and fixed it. Here's the walkthrough."

## Segment 2 — Repo tour (0:30-1:15)
**Screen:** GitHub repo, scroll through the folder structure in `README.md`.
**Say:** walk through `src/ddp_fsdp/`, `src/parameter_server/`, `scripts/`, `report/`. Point out: "Every script here is runnable as-is — no placeholders — and I've smoke-tested every one of them end-to-end before using them for real numbers."

## Segment 3 — Live run: DDP vs FSDP on Kaggle (1:15-2:30)
**Screen:** Kaggle notebook `01_ddp_fsdp_kaggle.ipynb`, already executed (or run live if time allows — a short 1-2 epoch version to keep it fast on camera).
**Say:** "This launches two GPUs, one process each, training the same VGG16 model two ways — DDP, which copies the whole model to each GPU, and FSDP, which shards it." Show `nvidia-smi` output proving 2 GPUs are in use, then the results CSV populating.

## Segment 4 — Live run: Parameter Server (2:30-3:45)
**Screen:** Terminal (VM or notebook), running `run_ps_experiment.py` with `--mode sync`, then `--mode async`, then `--mode staleness_bounded`.
**Say:** explain the role split — "one process is the server holding the real model, the others are workers computing gradients against it." Show the printed per-epoch loss lines from each role so it's visually obvious multiple processes are cooperating.

## Segment 5 — The result that matters: the ablation chart (3:45-4:45)
**Screen:** `report/figures/ps_staleness_ablation.png`, full screen.
**Say:** walk through the x-axis (staleness budget k), both curves (accuracy, time), and point directly at wherever the "knee" lands in your actual data. State the headline number out loud, e.g.: "At k=2, we recover approximately [X]% of the accuracy gap while keeping [Y]% of the speed advantage async gives you over sync."

## Segment 6 — Honest limitations + close (4:45-5:30)
**Say:** "Two honest caveats: I ran this on T4 GPUs instead of the paper's A100 cluster, so absolute times don't match — only relative trends do. And my parameter server simulates multiple machines as multiple processes on one machine, so real network latency — which would make staleness worse in a real cluster — isn't captured here. Both are documented in the full report." Close with the repo link on screen.

---
### Recording checklist
- [ ] Record Kaggle segment only after a successful smoke-test run (don't record a crash)
- [ ] Have real numbers (not placeholders) ready to read out before recording Segment 5
- [ ] Keep terminal font large enough to read on a 1080p recording
- [ ] Export at 1080p, trim dead air, add captions if your course requires accessibility

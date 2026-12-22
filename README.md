# PDC Semester Project — Reimplementing & Extending
## "Performance Characterization of Distributed Deep Learning Strategies: DDP, FSDP, and Parameter Server Architectures on GPU Clusters"

**Original paper:** Md Sultanul Islam Ovi, George Mason University. arXiv:2505.12832 (v1: 19 May 2025, v2: 5 Jan 2026), under journal review. PDF: https://arxiv.org/pdf/2505.12832 — see `paper/REFERENCE.md`.

This repository reproduces the paper's two core experiments at a scale that fits free/student hardware, measures our own runtime/speedup/memory/accuracy numbers, compares them against the paper's reported numbers, and proposes + evaluates one concrete improvement to the weakest part of the original design (the accuracy cliff of asynchronous Parameter Server training).

---

## 1. What the paper does, and what we reproduce

| Experiment | Paper's setup | Our reproduction |
|---|---|---|
| **DDP vs FSDP** | VGG16, EfficientNet_V2, ConvNeXt_Large on CIFAR-10, 2x/4x NVIDIA A100 80GB | Same 3 models, same dataset, on **Kaggle's free 2x NVIDIA T4** (or Colab's single T4/L4 — single-GPU runs still let you report absolute per-model numbers, just not the multi-GPU speedup curve) |
| **Parameter Server (sync vs async)** | ResNet50, DenseNet121, VGG16 on MNIST, 4x NVIDIA A10G workers + 1 CPU server | Same 3 models, same dataset, simulated as **multiple processes on your Ubuntu VM** (or Colab/Kaggle CPU) using PyTorch's `torch.distributed.rpc` — the mechanism under test (synchronous barrier vs. asynchronous gradient application) is identical whether workers are separate physical machines or separate local processes; only network latency differs, which we call out explicitly as a limitation in the report |
| **Our improvement** | — | **Staleness-bounded asynchronous PS**: down-weights gradients whose staleness exceeds a budget `k`, to recover most of synchronous training's accuracy while keeping most of asynchronous training's speed. Ablated over `k ∈ {0,1,2,4,8}`. |

### A note on your VM/OpenMP/Spark labs
This particular paper's pipeline is PyTorch-based (GPU data/model parallelism + an RPC-based parameter server), not Spark/HDFS or C/OpenMP. Your Ubuntu VM is still genuinely used — it's where the multi-process Parameter Server experiment runs — but it's used for CPU multiprocessing + RPC, not Spark or OpenMP specifically. If your instructor requires you to demonstrably use the Spark/HDFS or OpenMP labs, say so before you submit and we can either (a) add a small supplementary OpenMP micro-benchmark, or (b) switch to the Spark MLlib paper alternative that was scoped out in Stage 1.

---

## 2. Repository layout

```
pdc-project/
├── README.md                      <- you are here
├── requirements.txt
├── paper/
│   └── REFERENCE.md                <- citation, abstract, link to PDF
├── src/
│   ├── common/
│   │   ├── models.py                <- VGG16/EfficientNet_V2/ConvNeXt_Large/ResNet50/DenseNet121 builders
│   │   ├── data.py                  <- CIFAR-10 and MNIST loaders (incl. PS data sharding)
│   │   └── bench_utils.py           <- timers, memory sampling, CSV/JSON logging, speedup/efficiency math
│   ├── ddp_fsdp/
│   │   ├── train_ddp.py             <- DDP baseline (torchrun entry point)
│   │   └── train_fsdp.py            <- FSDP baseline (torchrun entry point)
│   └── parameter_server/
│       ├── ps_server.py             <- ParameterServer: sync / async / staleness_bounded (OUR IMPROVEMENT)
│       ├── ps_worker.py             <- worker training loop
│       └── run_ps_experiment.py     <- launches 1 server + N workers via torch.distributed.rpc
├── notebooks/
│   ├── 01_ddp_fsdp_kaggle.ipynb     <- run on Kaggle (Settings -> Accelerator -> GPU T4 x2)
│   └── 02_parameter_server_vm_or_colab.ipynb
├── scripts/
│   ├── run_ddp_fsdp_sweep.sh
│   ├── run_ps_sweep.sh
│   └── plot_results.py             <- builds every chart + the ours-vs-paper comparison table
├── results/                        <- CSV/JSON logs land here when you run the sweeps (currently empty)
│   ├── ddp_fsdp/
│   └── parameter_server/
├── report/
│   ├── IEEE_report_draft.md        <- fill in the [RESULT] placeholders after running the sweeps
│   └── figures/                    <- populated by scripts/plot_results.py
├── slides/
│   └── presentation_outline.md
└── demo/
    └── video_script.md
```

---

## 3. How to run it, step by step

### 3.1 Get the code onto each machine
On your **Windows laptop**, in VS Code's terminal:
```powershell
git clone <your-fork-of-this-repo>
cd pdc-project
```
Push this same repo to GitHub (`git remote add origin <your-repo-url> && git push -u origin main`) — that's the "open-source GitHub repository with runnable code" deliverable. For Kaggle/Colab, you'll either `git clone` the repo inside the notebook, or upload `notebooks/*.ipynb` directly.

### 3.2 Experiment 1 — DDP vs FSDP (needs a GPU: Kaggle or Colab)
1. Open `notebooks/01_ddp_fsdp_kaggle.ipynb` on **Kaggle** (free tier gives you 2x T4 16GB, 30 hrs/week — enable it under *Settings → Accelerator*). Colab works too but typically gives only 1 GPU, so you'll only get single-GPU numbers there (still useful for the per-model baseline).
2. First cell clones the repo and installs `torchvision` (torch is already present).
3. Run:
   ```bash
   !NUM_GPUS=2 EPOCHS=10 bash scripts/run_ddp_fsdp_sweep.sh
   ```
4. Results append to `results/ddp_fsdp/ddp_fsdp_results.csv` as they complete — download this file (or push it back to git) before your Kaggle session times out.

### 3.3 Experiment 2 — Parameter Server (CPU only, runs great on your VM)
1. In your Ubuntu VM (or a Colab/Kaggle **CPU** session, to save GPU quota):
   ```bash
   pip install -r requirements.txt   # skip the torch/torchvision lines if already present
   bash scripts/run_ps_sweep.sh
   ```
2. This runs sync + async baselines, then the staleness-bounded improvement at `k = 0, 1, 2, 4, 8`, for all 3 models. Takes a while on CPU — reduce `NUM_WORKERS`/`EPOCHS` env vars for a quicker first pass:
   ```bash
   NUM_WORKERS=2 EPOCHS=5 bash scripts/run_ps_sweep.sh
   ```
3. Results append to `results/parameter_server/ps_results.csv`.

### 3.4 Build the comparison tables and charts
Once both CSVs exist (even partially):
```bash
python scripts/plot_results.py
```
This writes `report/figures/*.png` and `report/comparison_vs_paper.csv` (our numbers vs. the paper's Table II–IV numbers, side by side). Drop these into `report/IEEE_report_draft.md` where it says `[INSERT FIGURE]` / `[RESULT]`.

---

## 4. What's already verified to work
Every script in this repo was smoke-tested end-to-end before delivery (CPU-only sandbox, synthetic data standing in for the real downloads, since this authoring environment has neither GPU nor open internet access):
- `src/common/models.py` — all 5 model builders construct and run a forward pass.
- `src/common/data.py` — CIFAR-10/MNIST loaders and PS data-sharding logic verified against a synthetic drop-in dataset.
- `src/parameter_server/ps_server.py` — the synchronous barrier was stress-tested with concurrent threads (no deadlock across 5 rounds / 3 workers); the staleness-bounded scaling formula was verified numerically.
- `src/parameter_server/run_ps_experiment.py` — full multi-process run (1 server + 2 workers) completes successfully end-to-end for all three modes (`sync`, `async`, `staleness_bounded`) via `torch.distributed.rpc`. **One real race condition was found and fixed** during this testing: the server's `init_server()` must run *before* it joins the RPC group, or a worker's first RPC can arrive before the server object exists. Already fixed in the shipped code — see the comment in `run_ps_experiment.py`.
- `src/ddp_fsdp/train_ddp.py` — full 2-process run completes end-to-end (CPU/gloo backend here; NCCL on your real GPUs).
- `src/ddp_fsdp/train_fsdp.py` — confirmed to correctly require a CUDA accelerator (this is a genuine PyTorch FSDP constraint, not a bug — you'll run this one on Kaggle/Colab only).
- `scripts/plot_results.py` — runs cleanly against partial and complete result sets.

What **hasn't** been run by me: the actual multi-GPU training (no GPU in this authoring sandbox) and the real CIFAR-10/MNIST downloads (no open internet here) — you'll get the first real numbers when you run the sweeps on your own Kaggle/VM. That's expected and is exactly the "reimplement on my machine" part of the assignment.

---

## 5. Submission checklist
- [x] Original paper reference — `paper/REFERENCE.md`
- [x] Implementation code + reproduction steps — `src/`, `scripts/`, this README
- [ ] Saved output files, logs, benchmark tables/charts — populate `results/` and `report/figures/` by running the sweeps
- [x] IEEE-formatted report draft — `report/IEEE_report_draft.md`
- [x] Proposed improvement + ablation plan — staleness-bounded PS, see Section 5 of the report draft and `scripts/run_ps_sweep.sh`
- [x] Demo video script/outline — `demo/video_script.md`
- [x] Presentation slides outline — `slides/presentation_outline.md`
- [x] Supporting files — `requirements.txt`, this `README.md`

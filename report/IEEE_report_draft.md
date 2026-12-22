# Reproducing and Extending a Distributed Deep Learning Performance Study: DDP, FSDP, and Staleness-Bounded Parameter Server Training

**[Your Name]**
**[Your Department / University]**
**[Your Email]**

> Formatting note: this draft follows IEEE conference paper structure (Abstract, Index Terms, I. Introduction, II. Related Work, III. Methodology, IV. Experimental Setup, V. Results, VI. Proposed Improvement, VII. Discussion/Limitations, VIII. Conclusion, References) in two-column-ready section order. Paste into the official IEEE conference LaTeX/Word template for final formatting; the content below is already organized to drop in section-by-section. Everything marked `[RESULT: ...]` or `[INSERT FIGURE: ...]` is a placeholder — fill it in after running `scripts/run_ddp_fsdp_sweep.sh`, `scripts/run_ps_sweep.sh`, and `scripts/plot_results.py`.

---

## Abstract

Training modern deep neural networks increasingly requires distributing computation across multiple GPUs or machines, and practitioners must choose among several fundamentally different parallelization strategies. Ovi (2025) empirically characterized three such strategies — Distributed Data Parallel (DDP), Fully Sharded Data Parallel (FSDP), and Parameter Server (PS) architectures — on an institutional GPU cluster (2x/4x NVIDIA A100 80GB; 4x NVIDIA A10G). This project reproduces both of that paper's core experiments on freely available student-scale hardware (Kaggle's dual NVIDIA T4 GPUs for DDP/FSDP; CPU-simulated multi-process Parameter Server on a local VM), compares our measured runtime, peak memory, throughput, and accuracy against the original paper's reported numbers, and identifies the clearest actionable weakness exposed by the original study: asynchronous PS training trades up to 17 percentage points of accuracy for a 28% speed gain, with no mechanism to control that trade-off. We propose and implement **staleness-bounded asynchronous PS**, which down-weights gradients in proportion to how stale they are once a configurable staleness budget `k` is exceeded, and ablate `k ∈ {0,1,2,4,8}` to show where this recovers accuracy at minimal speed cost. [RESULT: one-sentence headline finding, e.g. "At k=2, our method recovers X of the accuracy gap while retaining Y% of async's speed advantage."]

**Index Terms**— distributed training, data parallelism, fully sharded data parallelism, parameter server, stale synchronous parallel, GPU clusters, reproducibility

---

## I. Introduction

As deep neural networks have grown in parameter count and dataset size, training them on a single accelerator has become infeasible for all but the smallest models [1]. Distributed training spreads this work across multiple GPUs or machines using one of several parallelization paradigms, each with different trade-offs in communication pattern, memory footprint, and fault tolerance:

- **Distributed Data Parallel (DDP)** replicates the full model on every worker and synchronizes gradients after every step via all-reduce [2].
- **Fully Sharded Data Parallel (FSDP)**, also known as ZeRO-3 [3], shards model parameters, gradients, and optimizer state across workers, trading additional communication for dramatically reduced per-device memory.
- **Parameter Server (PS)** architectures [4] separate the roles of *worker* (computes gradients) and *server* (holds the authoritative model and applies updates), and can run synchronously (all workers' gradients are aggregated before any update) or asynchronously (each gradient is applied the moment it arrives).

Ovi [5] presents a unified, empirical comparison of all three on modern GPU clusters, reporting (among other findings) that FSDP can be up to 5.8x slower in wall-clock training time than DDP despite its memory advantages, and that asynchronous PS training is roughly 28% faster than synchronous PS but loses between 4 and 17 percentage points of test accuracy.

This project has three goals, matching the semester-project brief:
1. **Reproduce** both of the paper's core experiments on freely available hardware.
2. **Measure and compare** our own runtime, speedup, parallel efficiency, memory, and accuracy numbers against the paper's reported Tables II-IV.
3. **Propose and evaluate a concrete improvement** to the weakest link exposed by the original study — the uncontrolled accuracy/speed trade-off of asynchronous PS training.

---

## II. Related Work

- **Data and model parallelism surveys.** Baligodugula and Amsaad [6] and others compare data-, model-, and hybrid-parallel strategies, reporting up to 3.2x speedup from hybrid approaches, consistent with the general finding that no single strategy dominates across model architectures.
- **Memory-efficient training.** FSDP/ZeRO [3] and related sharding techniques trade communication volume for memory savings; our reproduction directly measures this trade-off for three model families.
- **Stale-synchronous and bounded-asynchrony training.** The Stale Synchronous Parallel (SSP) model of Ho et al. [7] formalizes bounding staleness in parameter servers to interpolate between BSP (synchronous) and fully asynchronous execution; our proposed improvement is a lightweight, soft-penalty approximation of this idea rather than a hard staleness cutoff, chosen for simplicity of implementation within a semester-project scope.
- **Gradient compression for communication efficiency.** PacTrain [8] and related work reduce all-reduce communication volume via sparsification; this is a complementary direction to staleness bounding and is noted as future work in Section VII.

---

## III. Methodology

### A. Models and datasets
We use the exact model families and datasets as the reference paper, with no synthetic substitutions:

| Experiment | Models | Dataset | Why these |
|---|---|---|---|
| DDP vs FSDP | VGG16, EfficientNet_V2 (S), ConvNeXt_Large | CIFAR-10 (60,000 32x32 color images, 10 classes; resized to 224x224 for ImageNet-style backbones) [9] | Spans a classic CNN (VGG16, ~138M params), an efficiency-optimized architecture (EfficientNet_V2), and a modern large architecture (ConvNeXt_Large), matching the paper's architecture diversity |
| Parameter Server | ResNet50, DenseNet121, VGG16 | MNIST (70,000 28x28 grayscale handwritten digits, 10 classes; resized to 224x224, first conv layer patched to accept 1 input channel) [10] | Matches the paper's model/dataset choice for this experiment exactly |

All models are standard, pretrained-weights-disabled `torchvision.models` implementations (`src/common/models.py`), so there is no risk of us accidentally reproducing a different architecture than the one named in the paper.

### B. DDP and FSDP implementation
Both use PyTorch's native `torch.nn.parallel.DistributedDataParallel` and `torch.distributed.fsdp.FullyShardedDataParallel` respectively, launched via `torchrun` with one process per GPU (`src/ddp_fsdp/train_ddp.py`, `train_fsdp.py`). FSDP uses a size-based auto-wrap policy (shard any submodule with ≥1M parameters). Training uses SGD with momentum 0.9 and weight decay 5e-4; batch size and epoch count are recorded per run in the results CSV for exact reproducibility.

### C. Parameter Server implementation
We implement a genuine Downpour-SGD-style [4] parameter server using `torch.distributed.rpc` (`src/parameter_server/`): one process holds the authoritative model (`ParameterServer`), and `N` worker processes each train on a disjoint shard of the training set, pulling the latest weights, computing a gradient locally, and pushing it back. We implement three modes behind the same code path:

- **sync**: the server blocks (via a condition variable barrier) until all `N` workers have pushed a gradient for the current round, averages them, applies one update, and releases all workers together.
- **async**: the server applies every incoming gradient immediately, with no coordination between workers.
- **staleness_bounded** (our contribution, Section VI): identical to `async`, except each gradient's staleness — the number of server versions that have elapsed since the worker last pulled weights — is tracked, and gradients exceeding a configurable budget `k` are down-scaled before being applied.

Because our instance runs on a single physical machine (VM or notebook), all `N+1` roles are separate OS processes communicating over TensorPipe RPC rather than over a real network; the aggregation logic under test is identical, but network latency — a real contributor to staleness in the original multi-machine cluster — is not reproduced. This is stated plainly as a scope limitation (Section VII), not something we have papered over.

### D. Metrics
Every run logs, via `src/common/bench_utils.py`:
- **Training wall-clock time** (CUDA-synchronized where applicable)
- **Peak GPU memory** (`torch.cuda.max_memory_allocated`)
- **Throughput** (images/sec, aggregated across all workers/GPUs)
- **Final training loss** and **test-set accuracy**
- **Speedup** = baseline_time / compare_time, and **parallel efficiency** = speedup / world_size

---

## IV. Experimental Setup

| | Paper (Ovi, 2025) | This reproduction |
|---|---|---|
| DDP/FSDP hardware | 2x and 4x NVIDIA A100 80GB (GMU Hopper Cluster) | 2x NVIDIA T4 16GB (Kaggle free tier) [RESULT: confirm actual GPU/count used] |
| PS hardware | 4x NVIDIA A10G 24GB workers + 1 CPU server (Lightning.AI) | `[RESULT: N]` CPU processes on `[RESULT: VM spec / notebook type]` |
| Software | Not fully specified in the paper | PyTorch `[RESULT: torch.__version__]`, CUDA `[RESULT: ...]`, see `results/*/env_info.json` for the exact logged environment |
| Epochs | 10 (DDP/FSDP), 100 (PS) | `[RESULT: as run]` — we note where reduced epoch counts were necessary for time budget reasons |

All hyperparameters actually used for our runs are recorded per-row in `results/ddp_fsdp/ddp_fsdp_results.csv` and `results/parameter_server/ps_results.csv`, and are not asserted from memory anywhere in this report.

---

## V. Results

### A. DDP vs FSDP

[INSERT FIGURE: report/figures/ddp_vs_fsdp_time.png]
[INSERT FIGURE: report/figures/ddp_vs_fsdp_memory.png]

**Table I. DDP vs FSDP training time: ours vs. paper (seconds)**

| Model | GPUs | Paper DDP | Our DDP | Paper FSDP | Our FSDP | Paper FSDP/DDP | Our FSDP/DDP |
|---|---|---|---|---|---|---|---|
| VGG16 | 2 | 230.74 | `[RESULT]` | 490.32 | `[RESULT]` | 2.1x | `[RESULT]` |
| EfficientNet_V2 | 2 | 836.28 | `[RESULT]` | 4882.40 | `[RESULT]` | 5.8x | `[RESULT]` |
| ConvNeXt_Large | 2 | 794.65 | `[RESULT]` | 2786.49 | `[RESULT]` | 3.5x | `[RESULT]` |

*Generated automatically by `scripts/plot_results.py` into `report/comparison_vs_paper.csv` — copy the live numbers from there once your sweep finishes; the above are only the paper's reference values.*

**Discussion template:** Our absolute times will differ substantially from the paper's (different GPU generation: T4 vs A100 — A100 has roughly 5-8x the FP32/TF32 throughput of a T4, and far more memory bandwidth). The quantity that *is* meaningfully comparable is the **relative** ranking and the **FSDP/DDP ratio** — if our ratio for each model is directionally consistent with the paper's (FSDP consistently slower, by a larger margin for EfficientNet_V2 than for VGG16), that is a successful qualitative reproduction even though absolute seconds differ. `[RESULT: state whether this held]`

### B. Parameter Server: synchronous vs. asynchronous

[INSERT FIGURE: report/figures/ps_sync_vs_async_tradeoff.png]

**Table II. Parameter Server: ours vs. paper**

| Model | Paper sync time | Our sync time | Paper async time | Our async time | Paper sync acc | Our sync acc | Paper async acc | Our async acc |
|---|---|---|---|---|---|---|---|---|
| DenseNet121 | 537.8s | `[RESULT]` | 451.8s | `[RESULT]` | 65.4% | `[RESULT]` | 55.4% | `[RESULT]` |
| ResNet50 | 520.8s | `[RESULT]` | 419.6s | `[RESULT]` | 50.5% | `[RESULT]` | 41.3% | `[RESULT]` |
| VGG16 | 1008.96s | `[RESULT]` | 702.2s | `[RESULT]` | 98.2% | `[RESULT]` | 79.8% | `[RESULT]` |

**Discussion template:** `[RESULT: did async training show the same speed-for-accuracy trade-off direction we expected? Note that the paper's own sync accuracies for DenseNet121/ResNet50 on MNIST (65.4%/50.5%) are unusually low for this dataset and are not explained in the paper — compare against your own numbers and discuss, rather than assuming a bug in your own code if yours are higher.]`

---

## VI. Proposed Improvement: Staleness-Bounded Asynchronous Parameter Server

### A. Motivation
Section V-B shows (both in the paper and, we expect, in our own reproduction) that asynchronous PS training is faster but meaningfully less accurate than synchronous PS, with **no way to trade between the two**. This is the clearest actionable gap in the original study.

### B. Method
We soften the pure-async update rule. Let `v_server` be the server's current parameter version and `v_grad` the version a worker's gradient was computed against; define staleness `s = v_server − v_grad`. For a staleness budget `k`:

```
scale = 1                     if s ≤ k
scale = 1 / (1 + (s − k))     if s > k
θ ← θ − η · scale · g
```

At `k=0` this reduces to a soft form of staleness-aware averaging for every update; as `k → ∞` it reduces exactly to plain asynchronous PS. This is implemented in `src/parameter_server/ps_server.py::ParameterServer.push_gradients_async` and selected via `--mode staleness_bounded --max-staleness k`.

### C. Ablation plan
`scripts/run_ps_sweep.sh` sweeps `k ∈ {0, 1, 2, 4, 8}` for all three models, logging accuracy, training time, and the fraction of updates that were actually scaled down (`server_updates_scaled_down` / `server_updates_applied` in the results CSV — a direct measurement of how often staleness exceeded budget in practice).

[INSERT FIGURE: report/figures/ps_staleness_ablation.png]

**Table III. Staleness ablation (our results)**

| Model | k | Accuracy | Train time (s) | % of sync accuracy recovered | % of async speed retained |
|---|---|---|---|---|---|
| ResNet50 | 0 | `[RESULT]` | `[RESULT]` | `[RESULT]` | `[RESULT]` |
| ResNet50 | 1 | `[RESULT]` | `[RESULT]` | `[RESULT]` | `[RESULT]` |
| ResNet50 | 2 | `[RESULT]` | `[RESULT]` | `[RESULT]` | `[RESULT]` |
| ResNet50 | 4 | `[RESULT]` | `[RESULT]` | `[RESULT]` | `[RESULT]` |
| ResNet50 | 8 | `[RESULT]` | `[RESULT]` | `[RESULT]` | `[RESULT]` |
| *(repeat for DenseNet121, VGG16)* | | | | | |

**Expected/claimed result (verify and correct against your actual numbers):** there should exist a `k` in the low single digits (e.g. 1-2) at which most of the accuracy gap to synchronous training closes while most of the speed advantage over synchronous training is retained — i.e., a knee in the accuracy-vs-time Pareto curve that neither pure baseline can reach. `[RESULT: state the actual knee point you observe, or state plainly if no such knee appears and discuss why]`.

---

## VII. Discussion and Limitations

1. **Hardware gap.** A100/A10G vs. T4 GPUs differ substantially in compute throughput and memory bandwidth; absolute times are not directly comparable, only relative rankings and ratios (addressed in V-A).
2. **Single-machine PS simulation.** Our Parameter Server workers are OS processes on one machine (RPC over loopback), not separate physical machines over a real network — real network latency, a genuine source of staleness in production PS deployments, is absent here. This likely makes our measured staleness *lower* than a true multi-machine deployment would see, meaning our staleness-bounded improvement's benefit may be *understated* relative to a real cluster where staleness (and thus the accuracy gap it causes) would be larger.
3. **Unspecified paper hyperparameters.** The original paper does not report batch size, optimizer, or learning rate for either experiment; we chose standard defaults and documented them in our result logs rather than guessing at the paper's exact choices.
4. **Scale-down of epoch counts / GPU counts where compute budget required it.** `[RESULT: state explicitly if/where you had to reduce epochs or GPU count from the paper's setup, and why]`.

---

## VIII. Conclusion

`[RESULT: 3-4 sentences — summarize whether DDP/FSDP relative trends reproduced, whether PS sync/async trends reproduced, and the headline staleness-bounded result.]`

---

## References

[1] P. Goyal et al., "Accurate, Large Minibatch SGD: Training ImageNet in 1 Hour," arXiv:1706.02677, 2017.
[2] PyTorch Distributed Data Parallel documentation, https://pytorch.org/docs/stable/notes/ddp.html
[3] S. Rajbhandari et al., "ZeRO: Memory Optimizations Toward Training Trillion Parameter Models," SC 2020.
[4] J. Dean et al., "Large Scale Distributed Deep Networks," NeurIPS, 2012.
[5] M. S. I. Ovi, "Performance Characterization of Distributed Deep Learning Strategies: A Quantitative Evaluation of DDP, FSDP, and Parameter Server Architectures on GPU Clusters," arXiv:2505.12832, 2025.
[6] V. V. Baligodugula and F. Amsaad, "Optimizing Distributed Training Approaches for Scaling Neural Networks," arXiv:2503.23186, 2025.
[7] Q. Ho et al., "More Effective Distributed ML via a Stale Synchronous Parallel Parameter Server," NeurIPS, 2013.
[8] Y. Wang et al., "PacTrain: Pruning and Adaptive Sparse Gradient Compression for Efficient Collective Communication in Distributed Deep Learning," arXiv:2505.18563, 2025.
[9] A. Krizhevsky, "Learning Multiple Layers of Features from Tiny Images," Tech. Report, Univ. of Toronto, 2009.
[10] Y. LeCun, C. Cortes, and C. J. Burges, "The MNIST Database of Handwritten Digits," 1998.

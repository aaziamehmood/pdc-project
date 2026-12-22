# Original Paper Reference

**Title:** Performance Characterization of Distributed Deep Learning Strategies: A Quantitative Evaluation of DDP, FSDP, and Parameter Server Architectures on GPU Clusters
(v1 title: "A Study on Distributed Strategies for Deep Learning Applications in GPU Clusters")

**Author:** Md Sultanul Islam Ovi, Department of Computer Science, George Mason University, Fairfax, VA, USA (movi@gmu.edu)

**arXiv ID:** 2505.12832
**v1:** 19 May 2025 · **v2:** 5 Jan 2026 (currently under journal review)
**PDF:** https://arxiv.org/pdf/2505.12832
**Abstract page:** https://arxiv.org/abs/2505.12832

## BibTeX
```bibtex
@article{ovi2025distributed,
  title   = {Performance Characterization of Distributed Deep Learning Strategies:
             A Quantitative Evaluation of DDP, FSDP, and Parameter Server
             Architectures on GPU Clusters},
  author  = {Ovi, Md Sultanul Islam},
  journal = {arXiv preprint arXiv:2505.12832},
  year    = {2025}
}
```

## Key reported results (transcribed from Tables II-IV; also hard-coded in
`scripts/plot_results.py` for the automated ours-vs-paper comparison)

### DDP vs FSDP training time, seconds (CIFAR-10)
| Model | GPUs | DDP | FSDP | FSDP/DDP |
|---|---|---|---|---|
| VGG16 | 2 | 230.74 | 490.32 | 2.1x |
| VGG16 | 4 | 113.81 | 279.53 | 2.5x |
| EfficientNet_V2 | 2 | 836.28 | 4882.40 | 5.8x |
| EfficientNet_V2 | 4 | 365.63 | 2110.95 | 5.8x |
| ConvNeXt_Large | 2 | 794.65 | 2786.49 | 3.5x |
| ConvNeXt_Large | 4 | 485.89 | 1490.43 | 3.1x |

FSDP reduced ConvNeXt_Large peak memory by **>60%** versus DDP (exact per-config
numbers are only in the paper's Figures 7-11, not its text).

### Parameter Server, synchronous vs asynchronous (MNIST)
| Model | Sync time (s) | Async time (s) | Sync acc (%) | Async acc (%) |
|---|---|---|---|---|
| DenseNet121 | 537.807 | 451.802 | 65.4 | 55.43 |
| ResNet50 | 520.769 | 419.578 | 50.5 | 41.33 |
| VGG16 | 1008.9597 | 702.1924 | 98.2 | 79.8 |

Asynchronous PS is **~28% faster** but **4-17 percentage points less accurate**
than synchronous PS — this is exactly the gap our staleness-bounded
improvement targets.

## Honest caveats about the original paper (state these in the report too)
- No GitHub repository or code release is referenced anywhere in the paper.
- Hyperparameters (batch size, optimizer, learning rate, exact epoch counts
  used for each table) are not fully specified — we chose reasonable defaults
  and documented them explicitly in our own code/report.
- The Parameter-Server experiment's synchronous accuracies on MNIST (65.4% for
  DenseNet121, 50.5% for ResNet50) are unusually low for a dataset where >99%
  is routine; the paper does not explain this. Our reproduction uses standard
  training practice and may land on different absolute numbers for this
  reason — we report this explicitly rather than silently "fixing" the
  comparison.

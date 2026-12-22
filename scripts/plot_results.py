"""
Builds every chart and comparison table for the report from the two result
CSVs produced by the sweeps, and prints/saves a side-by-side comparison
against the numbers reported in the reference paper (Ovi, 2025,
arXiv:2505.12832, Tables II-IV), which are hard-coded below exactly as
published so the "ours vs. paper" delta is explicit and auditable.

Usage (after running both sweeps):
    python scripts/plot_results.py

Outputs (all written to ./report/figures/):
    ddp_vs_fsdp_time.png
    ddp_vs_fsdp_memory.png
    ps_sync_vs_async_tradeoff.png
    ps_staleness_ablation.png
    comparison_vs_paper.csv   (machine-readable table for the report)
"""
from __future__ import annotations

import os

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd

FIG_DIR = "./report/figures"
os.makedirs(FIG_DIR, exist_ok=True)

# ---------------------------------------------------------------------------
# Numbers reported in the reference paper (Ovi, 2025, arXiv:2505.12832),
# transcribed exactly from Tables II-IV, so our reproduction can be compared
# against them even though we run at a smaller GPU count (2x T4 vs 2x/4x A100).
# ---------------------------------------------------------------------------
PAPER_DDP_FSDP = pd.DataFrame(
    [
        {"model": "vgg16", "gpus": 2, "ddp_time_s": 230.74, "fsdp_time_s": 490.32},
        {"model": "vgg16", "gpus": 4, "ddp_time_s": 113.81, "fsdp_time_s": 279.53},
        {"model": "efficientnet_v2_s", "gpus": 2, "ddp_time_s": 836.28, "fsdp_time_s": 4882.40},
        {"model": "efficientnet_v2_s", "gpus": 4, "ddp_time_s": 365.63, "fsdp_time_s": 2110.95},
        {"model": "convnext_large", "gpus": 2, "ddp_time_s": 794.65, "fsdp_time_s": 2786.49},
        {"model": "convnext_large", "gpus": 4, "ddp_time_s": 485.89, "fsdp_time_s": 1490.43},
    ]
)
PAPER_DDP_FSDP["source"] = "paper (A100 cluster)"

PAPER_PS = pd.DataFrame(
    [
        {"model": "densenet121", "sync_time_s": 537.807, "async_time_s": 451.802,
         "sync_acc": 65.4, "async_acc": 55.43},
        {"model": "resnet50", "sync_time_s": 520.769, "async_time_s": 419.578,
         "sync_acc": 50.5, "async_acc": 41.33},
        {"model": "vgg16", "sync_time_s": 1008.9597, "async_time_s": 702.1924,
         "sync_acc": 98.2, "async_acc": 79.8},
    ]
)
PAPER_PS["source"] = "paper (4x A10G cluster)"


def load_ours():
    ddp_fsdp_path = "./results/ddp_fsdp/ddp_fsdp_results.csv"
    ps_path = "./results/parameter_server/ps_results.csv"
    ddp_fsdp = pd.read_csv(ddp_fsdp_path) if os.path.exists(ddp_fsdp_path) else pd.DataFrame()
    ps = pd.read_csv(ps_path) if os.path.exists(ps_path) else pd.DataFrame()
    return ddp_fsdp, ps


def plot_ddp_vs_fsdp(ddp_fsdp: pd.DataFrame) -> None:
    if ddp_fsdp.empty:
        print("No DDP/FSDP results yet — run scripts/run_ddp_fsdp_sweep.sh first.")
        return

    pivot_time = ddp_fsdp.pivot_table(index=["model", "world_size"], columns="strategy", values="train_time_sec")
    ax = pivot_time.plot(kind="bar", figsize=(9, 5))
    ax.set_ylabel("Training time (s)")
    ax.set_title("DDP vs FSDP training time — our reproduction")
    plt.tight_layout()
    plt.savefig(os.path.join(FIG_DIR, "ddp_vs_fsdp_time.png"), dpi=150)
    plt.close()

    pivot_mem = ddp_fsdp.pivot_table(index=["model", "world_size"], columns="strategy", values="peak_mem_mb")
    ax = pivot_mem.plot(kind="bar", figsize=(9, 5), color=["#4C72B0", "#DD8452"])
    ax.set_ylabel("Peak GPU memory (MB)")
    ax.set_title("DDP vs FSDP peak memory — our reproduction")
    plt.tight_layout()
    plt.savefig(os.path.join(FIG_DIR, "ddp_vs_fsdp_memory.png"), dpi=150)
    plt.close()
    print(f"Saved ddp_vs_fsdp_time.png and ddp_vs_fsdp_memory.png to {FIG_DIR}")


def plot_ps_tradeoff(ps: pd.DataFrame) -> None:
    if ps.empty:
        print("No Parameter Server results yet — run scripts/run_ps_sweep.sh first.")
        return

    baseline = ps[ps["strategy"].isin(["ps_sync", "ps_async"])]
    fig, ax = plt.subplots(figsize=(7, 6))
    for model, group in baseline.groupby("model"):
        ax.scatter(group["train_time_sec"], group["test_accuracy"], label=model, s=80)
        for _, row in group.iterrows():
            ax.annotate(row["strategy"].replace("ps_", ""), (row["train_time_sec"], row["test_accuracy"]))
    ax.set_xlabel("Training time (s)")
    ax.set_ylabel("Test accuracy (%)")
    ax.set_title("Speed/accuracy trade-off: sync vs async PS — our reproduction")
    ax.legend()
    plt.tight_layout()
    plt.savefig(os.path.join(FIG_DIR, "ps_sync_vs_async_tradeoff.png"), dpi=150)
    plt.close()

    staleness = ps[ps["strategy"] == "ps_staleness_bounded"].copy()
    if not staleness.empty and "max_staleness" in staleness.columns:
        fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12, 5))
        for model, group in staleness.groupby("model"):
            group = group.sort_values("max_staleness")
            ax1.plot(group["max_staleness"], group["test_accuracy"], marker="o", label=model)
            ax2.plot(group["max_staleness"], group["train_time_sec"], marker="o", label=model)
        ax1.set_xlabel("max_staleness (k)")
        ax1.set_ylabel("Test accuracy (%)")
        ax1.set_title("Our improvement: accuracy vs staleness budget")
        ax1.legend()
        ax2.set_xlabel("max_staleness (k)")
        ax2.set_ylabel("Training time (s)")
        ax2.set_title("Our improvement: time vs staleness budget")
        ax2.legend()
        plt.tight_layout()
        plt.savefig(os.path.join(FIG_DIR, "ps_staleness_ablation.png"), dpi=150)
        plt.close()
    print(f"Saved ps_sync_vs_async_tradeoff.png (and ablation plot, if data present) to {FIG_DIR}")


def build_comparison_table(ddp_fsdp: pd.DataFrame, ps: pd.DataFrame) -> None:
    rows = []
    if not ddp_fsdp.empty:
        merged = ddp_fsdp.pivot_table(
            index=["model", "world_size"], columns="strategy", values="train_time_sec"
        ).reset_index()
        for _, row in merged.iterrows():
            paper_row = PAPER_DDP_FSDP[
                (PAPER_DDP_FSDP.model == row["model"]) & (PAPER_DDP_FSDP.gpus == row["world_size"])
            ]
            paper_ddp = paper_row["ddp_time_s"].values[0] if not paper_row.empty else None
            paper_fsdp = paper_row["fsdp_time_s"].values[0] if not paper_row.empty else None
            our_ddp = row.get("ddp") if "ddp" in row.index else None
            our_fsdp = row.get("fsdp") if "fsdp" in row.index else None
            ratio = None
            if our_ddp is not None and our_fsdp is not None and pd.notna(our_ddp) and pd.notna(our_fsdp) and our_ddp:
                ratio = our_fsdp / our_ddp
            rows.append(
                {
                    "experiment": "ddp_vs_fsdp",
                    "model": row["model"],
                    "world_size": row["world_size"],
                    "our_ddp_time_s": our_ddp,
                    "paper_ddp_time_s": paper_ddp,
                    "our_fsdp_time_s": our_fsdp,
                    "paper_fsdp_time_s": paper_fsdp,
                    "our_fsdp_over_ddp_ratio": ratio,
                }
            )
    if not ps.empty:
        for model, group in ps.groupby("model"):
            sync_row = group[group.strategy == "ps_sync"]
            async_row = group[group.strategy == "ps_async"]
            paper_row = PAPER_PS[PAPER_PS.model == model]
            rows.append(
                {
                    "experiment": "parameter_server",
                    "model": model,
                    "our_sync_time_s": sync_row["train_time_sec"].values[0] if not sync_row.empty else None,
                    "our_async_time_s": async_row["train_time_sec"].values[0] if not async_row.empty else None,
                    "our_sync_acc": sync_row["test_accuracy"].values[0] if not sync_row.empty else None,
                    "our_async_acc": async_row["test_accuracy"].values[0] if not async_row.empty else None,
                    "paper_sync_time_s": paper_row["sync_time_s"].values[0] if not paper_row.empty else None,
                    "paper_async_time_s": paper_row["async_time_s"].values[0] if not paper_row.empty else None,
                    "paper_sync_acc": paper_row["sync_acc"].values[0] if not paper_row.empty else None,
                    "paper_async_acc": paper_row["async_acc"].values[0] if not paper_row.empty else None,
                }
            )
    table = pd.DataFrame(rows)
    out_path = os.path.join("./report", "comparison_vs_paper.csv")
    table.to_csv(out_path, index=False)
    print(f"Saved comparison table to {out_path}")
    print(table.to_string(index=False))


if __name__ == "__main__":
    ddp_fsdp_df, ps_df = load_ours()
    plot_ddp_vs_fsdp(ddp_fsdp_df)
    plot_ps_tradeoff(ps_df)
    build_comparison_table(ddp_fsdp_df, ps_df)

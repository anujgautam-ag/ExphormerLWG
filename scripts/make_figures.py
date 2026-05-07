"""
Generate the figures used in the report & presentation from the CSVs
written by the training/analysis scripts.

Produces:
    results/figures/topology_metrics.png
    results/figures/receptive_field_growth.png
    results/figures/topology_accuracy.png
    results/figures/dynamic_vs_static.png
"""

from __future__ import annotations

import argparse
import os
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

REPO_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO_ROOT))


# A clean palette from the project's "Ocean Gradient" theme.
COLORS = {
    "expander":      "#065A82",
    "small_world":   "#1C7293",
    "scale_free":    "#21295C",
    "erdos_renyi":   "#9CA3AF",
    "static":        "#065A82",
    "dynamic":       "#F96167",
}


def fig_topology_metrics(csv_path: str, out_path: str):
    """Bar plots of spectral gap, diameter, clustering at n=512."""
    df = pd.read_csv(csv_path)
    df = df[df["n"] == df["n"].max()].copy()

    metrics = [("spectral_gap",      "Spectral gap (higher = better mixing)"),
               ("avg_shortest_path", "Avg shortest path (lower = closer nodes)"),
               ("clustering",        "Clustering coefficient (higher = more local structure)")]

    fig, axes = plt.subplots(1, 3, figsize=(15, 4.5))
    for ax, (col, title) in zip(axes, metrics):
        topos = df["topology"].tolist()
        vals = df[col].tolist()
        bars = ax.bar(topos, vals,
                      color=[COLORS[t] for t in topos],
                      edgecolor="white", linewidth=2)
        ax.set_title(title, fontsize=11)
        ax.tick_params(axis="x", rotation=20)
        ax.spines["top"].set_visible(False)
        ax.spines["right"].set_visible(False)
        for b, v in zip(bars, vals):
            ax.text(b.get_x() + b.get_width() / 2, v,
                    f"{v:.2f}", ha="center", va="bottom", fontsize=9)
    fig.suptitle(f"Structural properties of overlay topologies "
                 f"(n={int(df['n'].iloc[0])}, avg_deg≈{df['avg_degree'].iloc[0]:.0f})",
                 fontsize=13)
    plt.tight_layout()
    fig.savefig(out_path, dpi=150, bbox_inches="tight")
    print(f"[ok] {out_path}")


def fig_receptive_field(csv_path: str, out_path: str):
    df = pd.read_csv(csv_path)
    agg = df.groupby("k_layers").agg(
        static_mean=("static_mean_rf", "mean"),
        static_std=("static_mean_rf", "std"),
        dyn_mean=("dynamic_mean_rf", "mean"),
        dyn_std=("dynamic_mean_rf", "std"),
    ).reset_index()

    fig, ax = plt.subplots(figsize=(7, 5))
    ax.fill_between(agg["k_layers"],
                    agg["static_mean"] - agg["static_std"],
                    agg["static_mean"] + agg["static_std"],
                    color=COLORS["static"], alpha=0.15)
    ax.fill_between(agg["k_layers"],
                    agg["dyn_mean"] - agg["dyn_std"],
                    agg["dyn_mean"] + agg["dyn_std"],
                    color=COLORS["dynamic"], alpha=0.15)
    ax.plot(agg["k_layers"], agg["static_mean"],
            "-o", color=COLORS["static"],
            label="Static (paper Exphormer)", linewidth=2.5)
    ax.plot(agg["k_layers"], agg["dyn_mean"],
            "-s", color=COLORS["dynamic"],
            label="Dynamic (Pitch A: layer-wise rewiring)", linewidth=2.5)
    ax.set_xlabel("Number of transformer layers", fontsize=12)
    ax.set_ylabel("Mean receptive field (fraction of nodes reached)",
                  fontsize=12)
    ax.set_title("Dynamic rewiring grows the receptive field faster",
                 fontsize=13)
    ax.set_ylim(0, 1.05)
    ax.legend(loc="lower right", fontsize=10, frameon=False)
    ax.grid(True, alpha=0.3)
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    plt.tight_layout()
    fig.savefig(out_path, dpi=150, bbox_inches="tight")
    print(f"[ok] {out_path}")


def fig_topology_accuracy(csv_path: str, out_path: str):
    """Reads results/topology_results.csv (one row per run) and plots the
    mean test accuracy across seeds for each topology."""
    if not Path(csv_path).exists():
        print(f"[skip] {csv_path} not found yet")
        return
    df = pd.read_csv(csv_path)
    df = df[df["dynamic"] == False].copy()           # static-only chart
    agg = df.groupby("topology").agg(
        mean=("best_test_acc", "mean"),
        std=("best_test_acc", "std"),
        n=("best_test_acc", "size"),
    ).reset_index()

    fig, ax = plt.subplots(figsize=(7, 5))
    bars = ax.bar(agg["topology"], agg["mean"],
                  yerr=agg["std"].fillna(0),
                  color=[COLORS.get(t, "#888") for t in agg["topology"]],
                  edgecolor="white", linewidth=2,
                  capsize=4, error_kw={"linewidth": 1.4})
    for b, m in zip(bars, agg["mean"]):
        ax.text(b.get_x() + b.get_width() / 2, m,
                f"{m:.3f}", ha="center", va="bottom", fontsize=10)
    ax.set_ylabel("CIFAR10 test accuracy", fontsize=12)
    ax.set_title("Topology comparison (Pitch C): static Exphormer w/ different overlays",
                 fontsize=12)
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    plt.tight_layout()
    fig.savefig(out_path, dpi=150, bbox_inches="tight")
    print(f"[ok] {out_path}")


def fig_dynamic_vs_static(csv_path: str, out_path: str):
    """Dynamic vs static, grouped per dataset."""
    if not Path(csv_path).exists():
        print(f"[skip] {csv_path} not found yet")
        return
    df = pd.read_csv(csv_path)
    agg = df.groupby(["dataset", "dynamic"]).agg(
        mean=("best_test_acc", "mean"),
        std=("best_test_acc", "std"),
    ).reset_index()

    datasets = sorted(agg["dataset"].unique())
    x = np.arange(len(datasets))
    width = 0.35

    fig, ax = plt.subplots(figsize=(8, 5))
    for i, dyn in enumerate([False, True]):
        sub = agg[agg["dynamic"] == dyn].set_index("dataset").reindex(datasets)
        ax.bar(x + (i - 0.5) * width, sub["mean"].fillna(0),
               width=width, yerr=sub["std"].fillna(0).values,
               color=COLORS["dynamic" if dyn else "static"],
               label="Dynamic (ours)" if dyn else "Static (paper)",
               edgecolor="white", linewidth=1.5,
               capsize=3, error_kw={"linewidth": 1.2})
    ax.set_xticks(x)
    ax.set_xticklabels(datasets)
    ax.set_ylabel("Best test accuracy", fontsize=12)
    ax.set_title("Pitch A: layer-wise rewiring vs static Exphormer",
                 fontsize=12)
    ax.legend(loc="lower right", frameon=False)
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    plt.tight_layout()
    fig.savefig(out_path, dpi=150, bbox_inches="tight")
    print(f"[ok] {out_path}")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--results-dir", default="results")
    args = parser.parse_args()

    fig_dir = os.path.join(args.results_dir, "figures")
    os.makedirs(fig_dir, exist_ok=True)

    fig_topology_metrics(
        os.path.join(args.results_dir, "topology_analysis.csv"),
        os.path.join(fig_dir, "topology_metrics.png"),
    )
    fig_receptive_field(
        os.path.join(args.results_dir, "receptive_field.csv"),
        os.path.join(fig_dir, "receptive_field_growth.png"),
    )
    fig_topology_accuracy(
        os.path.join(args.results_dir, "topology_results.csv"),
        os.path.join(fig_dir, "topology_accuracy.png"),
    )
    fig_dynamic_vs_static(
        os.path.join(args.results_dir, "main_results.csv"),
        os.path.join(fig_dir, "dynamic_vs_static.png"),
    )


if __name__ == "__main__":
    main()

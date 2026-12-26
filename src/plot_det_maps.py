"""Plot per-task detection metrics as a grouped bar chart.

The production ResNet50 CenterNet model (seed 42) reaches a high mAP50 on
every task, while mAP75 and mAP50:95 drop sharply for the tiny-target task.
This chart makes the "the object is found but the box is not tight enough"
pattern visible across the three detection tasks.

The values are the single-view validation metrics of the production model
and match the stage-zero verification output.

Usage:
    python plot_det_maps.py --out outputs/figures/det_maps.png
"""
from __future__ import annotations

import argparse
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

TASK_IDS = ["DET_01", "DET_02", "DET_03"]
METRICS = ["mAP50", "mAP75", "mAP50:95"]
# Rows are tasks and columns follow the metric order in METRICS.
SCORES = np.array(
    [
        [0.9167, 0.9167, 0.6417],
        [0.8182, 0.5455, 0.4576],
        [1.0000, 0.1111, 0.3222],
    ]
)

BAR_COLORS = ["#4c78a8", "#f58518", "#54a24b"]


def main() -> None:
    """Parse arguments, draw the grouped bars, and save the figure."""
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--out",
        default="outputs/figures/det_maps.png",
        help="Output image path.",
    )
    args = parser.parse_args()

    n_tasks = len(TASK_IDS)
    n_metrics = len(METRICS)
    base = np.arange(n_tasks)
    width = 0.25

    fig, ax = plt.subplots(figsize=(9, 5.5))
    for metric_index in range(n_metrics):
        offset = (metric_index - (n_metrics - 1) / 2.0) * width
        positions = base + offset
        values = SCORES[:, metric_index]
        bars = ax.bar(
            positions,
            values,
            width,
            label=METRICS[metric_index],
            color=BAR_COLORS[metric_index],
            edgecolor="#2c3e50",
        )
        for bar, value in zip(bars, values):
            ax.annotate(
                f"{value:.3f}",
                xy=(bar.get_x() + bar.get_width() / 2, bar.get_height()),
                xytext=(0, 3),
                textcoords="offset points",
                ha="center",
                va="bottom",
                fontsize=8,
            )

    ax.set_xticks(base)
    ax.set_xticklabels(TASK_IDS)
    ax.set_ylim(0, 1.12)
    ax.set_ylabel("Average precision")
    ax.set_title(
        "Per-task detection metrics: high recall but weak high-IoU precision",
        fontsize=12,
    )
    ax.grid(axis="y", linestyle="--", alpha=0.4)
    ax.set_axisbelow(True)
    ax.legend(loc="upper right", framealpha=0.9)

    out_path = Path(args.out)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.tight_layout()
    fig.savefig(out_path, dpi=130, bbox_inches="tight")
    print(f"Saved detection metric figure to {out_path}")


if __name__ == "__main__":
    main()

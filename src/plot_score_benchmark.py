"""Plot the final leaderboard score of every task against the reference levels.

The four tasks use different metrics and directions, so each task is drawn in
its own panel. The three reference levels (Naive, Moderate, Strong) are shown
as neutral bars and the Group 4 result is highlighted with an accent bar.
Value labels are printed on top of every bar.

Reference values come from the task leaderboards. The detection Naive and
Moderate values are cross-checked in two local records. The regression Naive
and Moderate values appear in a single secondary record, so confirm them on
the live leaderboard if an exact citation is needed.

Usage:
    python plot_score_benchmarks.py --out outputs/figures/score_benchmarks.png
"""
from __future__ import annotations

import argparse
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt

# Reference levels and the Group 4 result. Higher is better for the first three
# tasks, while regression MAE is better when it is lower.
TASK_DATA = [
    {
        "title": "Classification (Macro F1, higher is better)",
        "levels": [("Naive", 55.98), ("Moderate", 62.68), ("Strong", 69.48)],
        "ours": ("Ours", 66.19),
    },
    {
        "title": "Segmentation (DSC, higher is better)",
        "levels": [("Naive", 66.24), ("Moderate", 81.57), ("Strong", 88.05)],
        "ours": ("Ours", 86.41),
    },
    {
        "title": "Detection (mAP50:95, higher is better)",
        "levels": [("Naive", 0.22), ("Moderate", 21.70), ("Strong", 36.84)],
        "ours": ("Ours", 39.59),
    },
    {
        "title": "Regression (MAE, lower is better)",
        "levels": [("Naive", 31.07), ("Moderate", 12.01), ("Strong", 8.38)],
        "ours": ("Ours", 5.14),
    },
]

REF_COLOR = "#7fb3d5"
OURS_COLOR = "#e67e22"


def draw_panel(ax, panel: dict) -> None:
    """Draw one task panel with reference bars and the highlighted result.

    Args:
        ax: Matplotlib axes to draw on.
        panel: Dictionary with the panel title, reference levels, and our score.
    """
    labels = [name for name, _ in panel["levels"]]
    values = [value for _, value in panel["levels"]]
    labels.append(panel["ours"][0])
    values.append(panel["ours"][1])
    colors = [REF_COLOR] * len(panel["levels"]) + [OURS_COLOR]

    positions = list(range(len(labels)))
    bars = ax.bar(positions, values, color=colors, edgecolor="#2c3e50", width=0.65)
    ax.set_xticks(positions)
    ax.set_xticklabels(labels)
    ax.set_title(panel["title"], fontsize=11)
    ax.grid(axis="y", linestyle="--", alpha=0.4)
    ax.set_axisbelow(True)

    for bar, value in zip(bars, values):
        ax.annotate(
            f"{value:g}",
            xy=(bar.get_x() + bar.get_width() / 2, bar.get_height()),
            xytext=(0, 3),
            textcoords="offset points",
            ha="center",
            va="bottom",
            fontsize=9,
        )
    ax.margins(y=0.15)


def main() -> None:
    """Parse arguments, build the 2x2 figure, and save it."""
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--out",
        default="outputs/figures/score_benchmarks.png",
        help="Output image path.",
    )
    args = parser.parse_args()

    fig, axes = plt.subplots(2, 2, figsize=(12, 9))
    for ax, panel in zip(axes.flat, TASK_DATA):
        draw_panel(ax, panel)

    fig.suptitle(
        "Group 4 final scores versus Naive, Moderate, and Strong references",
        fontsize=13,
    )
    fig.tight_layout(rect=[0, 0, 1, 0.96])

    out_path = Path(args.out)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, dpi=130, bbox_inches="tight")
    print(f"Saved score benchmark figure to {out_path}")


if __name__ == "__main__":
    main()

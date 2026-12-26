"""Diagnose per-keypoint errors for v2 heatmap models or their ensemble.

This is the v2 counterpart of inspect_reg_errors.py. It is built on
train_regression_heatmap_v2.py (task-aware flip) and can average several seed
checkpoints, reusing the same member loading as ensemble_regression_heatmap.py.

It reports:
  - per-task: keypoints, samples, GT/pred coordinate ranges, MAE, border pin;
  - per-sample, per-keypoint detail for the worst task;
  - overlay images plus, for every rendered sample, each keypoint's heatmap
    channel with the GT and predicted positions marked. This reveals whether
    a large error is a wrong peak in a multi-peak (ambiguous) heatmap or a
    complete miss.

Usage
-----
    python inspect_reg_errors_v2.py \
        --ckpt-dirs outputs/reg_heatmap_v2_r50_s42,outputs/reg_v2_s123,outputs/reg_v2_s2026 \
        --save-heatmaps --viz-per-task 10
"""
from __future__ import annotations

import argparse
from collections import defaultdict
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

from train_regression_heatmap import (
    RegHeatmapDatasetV2, soft_argmax,
)
from verify_reg_heatmap_ensemble import load_ensemble
from train_regression import MEAN, STD


def denormalize(image: torch.Tensor) -> torch.Tensor:
    """Undo ImageNet normalization; return an image in [0, 1].

    Args:
        image: A normalized CHW tensor.

    Returns:
        The denormalized tensor clipped to [0, 1].
    """
    mean = image.new_tensor(MEAN).view(3, 1, 1)
    std = image.new_tensor(STD).view(3, 1, 1)
    return (image * std + mean).clamp(0, 1)


@torch.no_grad()
def predict_ensemble(models, images, task_ids, hm_size, beta, no_tta_tasks):
    """Average heatmaps across models with per-task TTA, then soft-argmax.

    Args:
        models: List of v2 heatmap models.
        images: N x 3 x H x W input tensor.
        task_ids: Task id per sample.
        hm_size: Heatmap grid side length.
        beta: Softmax temperature.
        no_tta_tasks: Set of task ids for which flip TTA is disabled.

    Returns:
        Tuple (N x K x 2 predictions in 0-1, {task_id: averaged heatmap tensor}).
    """
    out_channels = models[0].segmentation_head[0].out_channels
    pred = torch.zeros(
        images.shape[0], out_channels, 2,
        device=images.device, dtype=images.dtype,
    )
    heatmap_by_tid = {}
    for tid in set(task_ids):
        indices = [i for i, t in enumerate(task_ids) if t == tid]
        idx = torch.as_tensor(indices, device=images.device)
        imgs = images[idx]
        use_tta = tid not in no_tta_tasks

        heatmap_sum = None
        for model in models:
            heatmap1 = model(imgs)
            if use_tta:
                heatmap2 = torch.flip(
                    model(torch.flip(imgs, dims=[3])), dims=[3]
                )
                heatmap = (heatmap1 + heatmap2) / 2.0
            else:
                heatmap = heatmap1
            heatmap = F.interpolate(
                heatmap, size=(hm_size, hm_size),
                mode="bilinear", align_corners=False,
            )
            heatmap_sum = heatmap if heatmap_sum is None else heatmap_sum + heatmap

        avg_heatmap = heatmap_sum / len(models)
        heatmap_by_tid[tid] = avg_heatmap.cpu()
        pred[idx] = soft_argmax(avg_heatmap, beta)
    return pred, heatmap_by_tid


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--dataset-root", default="data")
    parser.add_argument("--ckpt-dirs", required=True,
                        help="Comma-separated v2 checkpoint directories.")
    parser.add_argument("--batch-size", type=int, default=16)
    parser.add_argument("--no-tta-tasks", default="REG_03")
    parser.add_argument("--save-heatmaps", action="store_true")
    parser.add_argument("--viz-per-task", type=int, default=10,
                        help="Number of samples to render per task.")
    parser.add_argument("--out-dir", default="reg_error_diagnose_v2")
    args = parser.parse_args()

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    ckpt_dirs = [d.strip() for d in args.ckpt_dirs.split(",") if d.strip()]
    no_tta_tasks = set(t.strip() for t in args.no_tta_tasks.split(",") if t.strip())

    models, metas = load_ensemble(ckpt_dirs, device)
    hm_size = int(metas[0]["hm_size"])
    beta = float(metas[0]["beta"])
    sigma = float(metas[0]["sigma"])
    num_points_map = metas[0]["task_id_to_num_points"]

    val_set = RegHeatmapDatasetV2(
        Path(args.dataset_root) / "val.npz", training=False,
        hm_size=hm_size, sigma=sigma, no_flip_tasks=set(), flip_p=0.0,
    )
    loader = DataLoader(
        val_set, batch_size=args.batch_size, shuffle=False, num_workers=4
    )

    rows = []
    viz_count = defaultdict(int)
    for images, _, _, coords_gt, task_ids, point_counts in loader:
        images_d = images.to(device)
        pred, heatmap_by_tid = predict_ensemble(
            models, images_d, task_ids, hm_size, beta, no_tta_tasks
        )
        pred = pred.cpu()

        for i, tid in enumerate(task_ids):
            point_count = int(point_counts[i])
            for k in range(point_count):
                gx, gy = float(coords_gt[i, k, 0]), float(coords_gt[i, k, 1])
                px, py = float(pred[i, k, 0]), float(pred[i, k, 1])
                rows.append({
                    "task": tid, "point": k,
                    "gt_x": gx, "gt_y": gy, "pred_x": px, "pred_y": py,
                    "err_x": abs(px - gx) * 255,
                    "err_y": abs(py - gy) * 255,
                    "border_pinned": (
                        px < 0.02 or px > 0.98 or py < 0.02 or py > 0.98
                    ),
                })

        if args.save_heatmaps:
            for tid in set(task_ids):
                indices = [i for i, t in enumerate(task_ids) if t == tid]
                avg_hm = heatmap_by_tid[tid]
                for j, i in enumerate(indices):
                    if viz_count[tid] >= args.viz_per_task:
                        break
                    viz_count[tid] += 1
                    point_count = int(point_counts[i])
                    fig, axes = plt.subplots(
                        1, 1 + point_count,
                        figsize=(3.2 * (1 + point_count), 3.4),
                    )
                    img = denormalize(images[i]).permute(1, 2, 0).numpy()
                    axes[0].imshow(img)
                    for k in range(point_count):
                        axes[0].plot(
                            coords_gt[i, k, 0] * 255,
                            coords_gt[i, k, 1] * 255, "go", ms=7,
                        )
                        axes[0].plot(
                            pred[i, k, 0] * 255,
                            pred[i, k, 1] * 255, "rx", ms=8, mew=2,
                        )
                    axes[0].set_title("overlay", fontsize=9)
                    axes[0].axis("off")

                    for k in range(point_count):
                        ax = axes[1 + k]
                        channel = avg_hm[j, k].numpy()
                        ax.imshow(channel, cmap="hot")
                        ax.plot(
                            coords_gt[i, k, 0] * (hm_size - 1),
                            coords_gt[i, k, 1] * (hm_size - 1),
                            "go", ms=7,
                        )
                        ax.plot(
                            pred[i, k, 0] * (hm_size - 1),
                            pred[i, k, 1] * (hm_size - 1),
                            "rx", ms=8, mew=2,
                        )
                        ax.set_title(f"point {k} heatmap", fontsize=9)
                        ax.axis("off")

                    plt.tight_layout()
                    fig.savefig(
                        out_dir / f"{tid}_sample{viz_count[tid]}.png",
                        dpi=110,
                    )
                    plt.close(fig)

    df = pd.DataFrame(rows)
    df.to_csv(out_dir / "reg_perpoint_errors.csv", index=False)

    summary = []
    for tid, group in df.groupby("task"):
        num_points = int(num_points_map[tid])
        mae = float((group["err_x"].mean() + group["err_y"].mean()) / 2.0)
        summary.append({
            "task": tid, "keypoints": num_points,
            "samples": len(group) // num_points,
            "gt_x_min": group["gt_x"].min(), "gt_x_max": group["gt_x"].max(),
            "gt_y_min": group["gt_y"].min(), "gt_y_max": group["gt_y"].max(),
            "pred_x_min": group["pred_x"].min(),
            "pred_x_max": group["pred_x"].max(),
            "pred_y_min": group["pred_y"].min(),
            "pred_y_max": group["pred_y"].max(),
            "MAE": mae,
            "border_pinned_%": 100.0 * group["border_pinned"].mean(),
        })

    summary_df = pd.DataFrame(summary).sort_values("MAE", ascending=False)
    print("=== Per-task summary (ensemble) ===")
    print(summary_df.to_string(index=False))
    print(f"\nTask-mean MAE: {summary_df['MAE'].mean():.3f}")

    worst = summary_df.iloc[0]["task"]
    print(f"\n=== Worst task {worst}: per-point detail (top 20 by point error) ===")
    worst_df = df[df["task"] == worst].copy()
    worst_df["point_mae"] = (worst_df["err_x"] + worst_df["err_y"]) / 2.0
    print(worst_df.sort_values("point_mae", ascending=False).head(20).to_string(index=False))
    print(f"\nSaved per-point CSV and overlays to {out_dir}/")


if __name__ == "__main__":
    main()

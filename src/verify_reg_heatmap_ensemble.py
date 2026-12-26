"""Ensemble heatmap regression across multiple v2 checkpoints (seeds).

Loads several best_reg_heatmap_model.pth files produced by
train_regression_heatmap_v2.py, averages their heatmaps, and applies a single
soft-argmax. This reduces prediction variance without any additional training.

Workflow
--------
    # Train several seeds (each run is short, ~10-15 min):
    python train_regression_heatmap_v2.py --output-dir outputs/reg_v2_s42  --seed 42
    python train_regression_heatmap_v2.py --output-dir outputs/reg_v2_s123 --seed 123
    python train_regression_heatmap_v2.py --output-dir outputs/reg_v2_s2026 --seed 2026

    # Evaluate the ensemble:
    python ensemble_regression_heatmap.py \
        --ckpt-dirs outputs/reg_v2_s42,outputs/reg_v2_s123,outputs/reg_v2_s2026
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
from tqdm import tqdm

from train_regression_heatmap import (
    RegHeatmapDatasetV2,
    build_model,
    parse_task_list,
)
from utils import set_seed


def load_ensemble(ckpt_dirs, device):
    """Load one v2 model per checkpoint directory.

    Args:
        ckpt_dirs: List of directories containing best_reg_heatmap_model.pth.
        device: Compute device.

    Returns:
        Tuple (list of models, list of checkpoint metadata).
    """
    models = []
    metas = []
    for directory in ckpt_dirs:
        weight_path = Path(directory) / "best_reg_heatmap_model.pth"
        ckpt = torch.load(weight_path, map_location=device, weights_only=False)
        model = build_model(
            ckpt["decoder"], encoder_name_for_build(ckpt), ckpt["max_points"]
        )
        model.load_state_dict(ckpt["model_state_dict"])
        model.to(device).eval()
        models.append(model)
        metas.append(ckpt)
    return models, metas


def encoder_name_for_build(ckpt):
    """Return the smp encoder name recorded in a checkpoint.

    Args:
        ckpt: Loaded checkpoint dict.

    Returns:
        Encoder name usable by smp.
    """
    name = ckpt["encoder_name"]
    return name[: -len("_heatmap")] if name.endswith("_heatmap") else name


@torch.no_grad()
def evaluate_ensemble(models, val_loader, device, hm_size, beta, no_tta_tasks):
    """Compute per-task and task-mean MAE of the averaged heatmap ensemble.

    Args:
        models: List of v2 heatmap models.
        val_loader: Validation loader.
        device: Compute device.
        hm_size: Heatmap grid side length.
        beta: Softmax temperature.
        no_tta_tasks: Set of task ids for which flip TTA is disabled.

    Returns:
        Tuple (per-task report DataFrame, task-mean MAE).
    """
    task_error = defaultdict(float)
    task_coords = defaultdict(int)
    task_samples = defaultdict(int)

    for images, _, _, coords_gt, task_ids, point_counts in tqdm(
        val_loader, desc="Ensemble evaluation"
    ):
        images = images.to(device)
        coords_gt = coords_gt.to(device)

        # Per-task: average each model's (optionally TTA'd) heatmap, then run a
        # single soft-argmax on the averaged heatmap.
        pred = torch.zeros(
            images.shape[0], models[0].segmentation_head[0].out_channels, 2,
            device=device, dtype=images.dtype,
        )
        for tid in set(task_ids):
            indices = [i for i, t in enumerate(task_ids) if t == tid]
            idx = torch.as_tensor(indices, device=device)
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
            pred[idx] = _soft_argmax(avg_heatmap, beta)

        for tid in set(task_ids):
            indices = [i for i, t in enumerate(task_ids) if t == tid]
            idx = torch.as_tensor(indices, device=device)
            pc = [point_counts[i] for i in indices]
            error, n_coords = _coords_error(pred[idx], coords_gt[idx], pc)
            task_error[tid] += error
            task_coords[tid] += n_coords
            task_samples[tid] += len(indices)

    rows = []
    for tid in sorted(task_error):
        rows.append({
            "Task ID": tid,
            "Task Name": "Regression",
            "Samples": task_samples[tid],
            "MAE (pixels)": task_error[tid] / task_coords[tid],
        })
    report = pd.DataFrame(rows)
    return report, float(report["MAE (pixels)"].mean())


def _soft_argmax(heatmap, beta):
    """Differentiable integral regression from heatmaps to 0-1 coordinates.

    Args:
        heatmap: N x K x H x W heatmap logits.
        beta: Softmax temperature.

    Returns:
        N x K x 2 tensor in 0-1 (x, y).
    """
    from train_regression_heatmap import soft_argmax
    return soft_argmax(heatmap, beta)


def _coords_error(pred_01, gt_01, point_counts):
    """Accumulate pixel absolute error and coordinate count for real points.

    Args:
        pred_01: N x K x 2 predicted coordinates in 0-1.
        gt_01: N x K x 2 ground-truth coordinates in 0-1.
        point_counts: Number of real keypoints per sample.

    Returns:
        Tuple (total absolute error in pixels, total coordinate count).
    """
    pred = pred_01 * 255.0
    gt = gt_01 * 255.0
    total_error = 0.0
    total_coords = 0
    for i, pc in enumerate(point_counts):
        n_pts = int(pc)
        total_error += float((pred[i, :n_pts] - gt[i, :n_pts]).abs().sum().item())
        total_coords += n_pts * 2
    return total_error, total_coords


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--dataset-root", default="data")
    parser.add_argument("--output-dir", default="outputs")
    parser.add_argument("--ckpt-dirs", required=True,
                        help="Comma-separated v2 checkpoint directories.")
    parser.add_argument("--hm-size", type=int, default=64)
    parser.add_argument("--beta", type=float, default=50.0)
    parser.add_argument("--no-tta-tasks", default="REG_03")
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    set_seed(args.seed)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    out_dir = Path(args.output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    ckpt_dirs = [d.strip() for d in args.ckpt_dirs.split(",") if d.strip()]
    no_tta_tasks = parse_task_list(args.no_tta_tasks)

    models, metas = load_ensemble(ckpt_dirs, device)
    print(f"Loaded {len(models)} v2 models:")
    for directory, ckpt in zip(ckpt_dirs, metas):
        print(f"  {directory}: seed run, best val MAE={ckpt['best_mae']:.3f}")

    val_set = RegHeatmapDatasetV2(
        Path(args.dataset_root) / "val.npz", training=False,
        hm_size=args.hm_size, sigma=2.0,
        no_flip_tasks=set(), flip_p=0.0,
    )
    val_loader = DataLoader(
        val_set, batch_size=16, shuffle=False, num_workers=4, pin_memory=True
    )

    report, mean_mae = evaluate_ensemble(
        models, val_loader, device, args.hm_size, args.beta, no_tta_tasks
    )
    print("\n=== Ensemble per-task validation ===")
    print(report.to_string(index=False))
    print(f"Ensemble task-mean MAE: {mean_mae:.3f} px")
    print("Top-3 leaderboard target: MAE <= 3.92.")

    report.to_csv(out_dir / "validation_reg_ensemble.csv", index=False)
    # Persist the list of member checkpoints so test inference can rebuild it.
    with open(out_dir / "reg_ensemble_members.txt", "w", encoding="utf-8") as f:
        f.write("\n".join(str(Path(d) / "best_reg_heatmap_model.pth")
                          for d in ckpt_dirs))
    print(f"Saved report and member list to {out_dir}")


if __name__ == "__main__":
    main()

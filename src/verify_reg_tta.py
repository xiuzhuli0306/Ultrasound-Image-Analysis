"""Verify regression decoding and heatmap ensembles without retraining.

The production regression submission averages three v2 heatmaps and applies a
single soft-argmax (beta = 50), with task-aware flip TTA. The remaining
failures are highly concentrated: on REG_03, two keypoints have large y errors
while every other point is within a few pixels. This script tests pre-registered
inference-side mechanisms that could reduce those errors:

  hmavg_b50_flip     : current production baseline (heatmap average, beta 50)
  hmavg_b35_flip     : softer soft-argmax temperature beta 35
  hmavg_b20_flip     : softer soft-argmax temperature beta 20
  coordavg_b50_flip  : decode each model first, then average coordinates
  coordmed_b50_flip  : decode each model first, then take coordinate medians
  hmavg_b50_ms       : add scales 0.9 / 1.0 / 1.1 on top of flip TTA
                       (snapped to 224 / 256 / 288 for smp divisibility)

Per-task MAE follows the official protocol (0-1 coordinates x 255, real
keypoints only). A paired bootstrap compares the strongest candidate against
the production baseline, and REG_03 maximum / 90th-percentile coordinate
errors are reported to check whether catastrophic failures are affected.

Example
-------
    python verify_reg_tta.py \
        --ckpt-dirs outputs/reg_heatmap_v2_r50_s42,\
outputs/reg_v2_s123,outputs/reg_v2_s2026
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader
from tqdm import tqdm

import segmentation_models_pytorch as smp
from train_regression_heatmap import RegHeatmapDatasetV2, soft_argmax

CANDIDATES = [
    "hmavg_b50_flip",
    "hmavg_b35_flip",
    "hmavg_b20_flip",
    "coordavg_b50_flip",
    "coordmed_b50_flip",
    "hmavg_b50_ms",
]
BETA_BY_CANDIDATE = {
    "hmavg_b50_flip": 50.0, "hmavg_b35_flip": 35.0, "hmavg_b20_flip": 20.0,
    "coordavg_b50_flip": 50.0, "coordmed_b50_flip": 50.0, "hmavg_b50_ms": 50.0,
}
SCALES_BY_CANDIDATE = {
    "hmavg_b50_flip": (1.0,), "hmavg_b35_flip": (1.0,), "hmavg_b20_flip": (1.0,),
    "coordavg_b50_flip": (1.0,), "coordmed_b50_flip": (1.0,),
    "hmavg_b50_ms": (0.9, 1.0, 1.1),
}


def divisible_size(native_size: int, scale: float, divisor: int = 32):
    """Snap a scaled side length to the nearest multiple of the divisor.

    smp encoders require input height and width divisible by 32. For the
    native 256 grid, scales 0.9 and 1.1 therefore snap to 224 and 288.

    Args:
        native_size: Native input side length.
        scale: Scale factor relative to the native size.
        divisor: Required divisor (32 for smp encoders).

    Returns:
        Snapped side length, at least one divisor.
    """
    raw = native_size * scale
    lower = int(raw) // divisor * divisor
    upper = lower + divisor
    target = lower if abs(raw - lower) <= abs(raw - upper) else upper
    return max(int(target), divisor)


def load_reg_model(weight_path: str, device: torch.device):
    """Build an smp model and load one v2 heatmap checkpoint.

    Args:
        weight_path: Path to best_reg_heatmap_model.pth.
        device: Compute device.

    Returns:
        Tuple (model, checkpoint dict).
    """
    ckpt = torch.load(weight_path, map_location="cpu", weights_only=False)
    encoder = str(ckpt["encoder_name"]).replace("_heatmap", "")
    decoder = str(ckpt["decoder"])
    max_points = int(ckpt["max_points"])
    builder = smp.FPN if decoder == "fpn" else smp.Unet
    model = builder(
        encoder_name=encoder, encoder_weights=None,
        in_channels=3, classes=max_points,
    )
    model.load_state_dict(ckpt["model_state_dict"])
    return model.to(device).eval(), ckpt


@torch.no_grad()
def collect_heatmaps(model, images: torch.Tensor, use_flip: bool,
                     scales, hm_size: int):
    """Return per-view heatmaps resampled to the common heatmap grid.

    Args:
        model: Heatmap regression network.
        images: Native-size batch [B, 3, H, W].
        use_flip: Whether to apply horizontal-flip TTA.
        scales: Tuple of input scales relative to the native size.
        hm_size: Common heatmap grid side length.

    Returns:
        List of heatmap tensors [B, K, hm_size, hm_size].
    """
    views = []
    native_size = int(images.shape[-1])
    for scale in scales:
        x = images
        if scale != 1.0:
            target_size = divisible_size(native_size, scale)
            x = F.interpolate(
                x, size=(target_size, target_size),
                mode="bilinear", align_corners=False,
            )
        heatmap = model(x)
        if use_flip:
            flipped = model(torch.flip(x, dims=[3]))
            heatmap = (heatmap + torch.flip(flipped, dims=[3])) / 2.0
        views.append(F.interpolate(
            heatmap, size=(hm_size, hm_size),
            mode="bilinear", align_corners=False,
        ))
    return views


def sample_error_parts(pred_01: np.ndarray, gt_01: np.ndarray,
                       point_count: int):
    """Return the pixel error sum and coordinate count for one sample.

    Args:
        pred_01: Predicted coordinates [K, 2] in 0-1.
        gt_01: Ground-truth coordinates [K, 2] in 0-1.
        point_count: Number of real keypoints.

    Returns:
        Tuple (sum of absolute pixel errors, number of scored coordinates).
    """
    pred_px = pred_01[:point_count] * 255.0
    gt_px = gt_01[:point_count] * 255.0
    return float(np.abs(pred_px - gt_px).sum()), point_count * 2


def per_task_mae(parts, task_ids):
    """Aggregate per-sample error parts into per-task MAE values."""
    sums, counts = {}, {}
    for (err, n_coords), tid in zip(parts, task_ids):
        sums[tid] = sums.get(tid, 0.0) + err
        counts[tid] = counts.get(tid, 0) + n_coords
    return {tid: sums[tid] / counts[tid] for tid in sorted(sums)}


def paired_bootstrap(parts_a, parts_b, task_ids, n_boot, rng):
    """Bootstrap the task-mean MAE difference (b minus a) within tasks.

    Args:
        parts_a: Per-sample (error, count) parts of candidate A.
        parts_b: Per-sample (error, count) parts of candidate B.
        task_ids: Task identifier per sample.
        n_boot: Number of bootstrap replicates.
        rng: NumPy random generator.

    Returns:
        Dict with point values, percentile interval and win frequency.
    """
    groups = {
        tid: np.array([i for i, t in enumerate(task_ids) if t == tid])
        for tid in sorted(set(task_ids))
    }

    def task_mean(parts):
        mae = per_task_mae(parts, task_ids)
        return float(np.mean(list(mae.values())))

    point_a, point_b = task_mean(parts_a), task_mean(parts_b)
    deltas = []
    for _ in range(n_boot):
        boot_a, boot_b = [], []
        for indices in groups.values():
            picked = rng.choice(indices, size=len(indices), replace=True)
            boot_a.extend([parts_a[i] for i in picked])
            boot_b.extend([parts_b[i] for i in picked])
        # Reconstruct full-order parts lists is unnecessary; compute per-task means
        # directly from the resampled parts grouped by the current task order.
        def mean_of(boot_parts, group_indices):
            values = []
            start = 0
            for indices in group_indices:
                size = len(indices)
                chunk = boot_parts[start:start + size]
                err = sum(p[0] for p in chunk)
                n = sum(p[1] for p in chunk)
                values.append(err / n)
                start += size
            return float(np.mean(values))
        deltas.append(mean_of(boot_b, list(groups.values()))
                      - mean_of(boot_a, list(groups.values())))
    deltas = np.asarray(deltas)
    return {
        "point_a": point_a,
        "point_b": point_b,
        "point_difference": point_b - point_a,
        "p2.5": float(np.percentile(deltas, 2.5)),
        "p50": float(np.percentile(deltas, 50)),
        "p97.5": float(np.percentile(deltas, 97.5)),
        "win_frequency": float(np.mean(deltas < 0.0)),
    }


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--dataset-root", default="data")
    parser.add_argument(
        "--ckpt-dirs",
        default=("outputs/reg_heatmap_v2_r50_s42,outputs/reg_v2_s123,"
                 "outputs/reg_v2_s2026"),
        help="Comma-separated v2 checkpoint directories.",
    )
    parser.add_argument("--out-dir", default="outputs/verify_reg_tta")
    parser.add_argument("--batch-size", type=int, default=16)
    parser.add_argument("--n-boot", type=int, default=2000)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    rng = np.random.default_rng(args.seed)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    root = Path(args.dataset_root)

    ckpt_dirs = [d.strip() for d in args.ckpt_dirs.split(",") if d.strip()]
    models, metas = [], []
    for directory in ckpt_dirs:
        model, ckpt = load_reg_model(
            str(Path(directory) / "best_reg_heatmap_model.pth"), device
        )
        models.append(model)
        metas.append(ckpt)
        print(f"Loaded {directory} (encoder={ckpt['encoder_name']}, "
              f"decoder={ckpt['decoder']}, hm_size={ckpt['hm_size']})")

    hm_size = int(metas[0]["hm_size"])
    if any(int(ckpt["hm_size"]) != hm_size for ckpt in metas):
        raise RuntimeError("Checkpoints use inconsistent heatmap sizes.")
    no_tta_tasks = set(metas[0]["no_tta_tasks"])
    sigma = float(metas[0]["sigma"])
    val_set = RegHeatmapDatasetV2(
        root / "val.npz", training=False, hm_size=hm_size, sigma=sigma,
        no_flip_tasks=set(metas[0]["no_flip_tasks"]), flip_p=0.5,
    )
    loader = DataLoader(
        val_set, batch_size=args.batch_size, shuffle=False,
        num_workers=4, pin_memory=True,
    )
    sample_count = len(val_set)
    max_points = int(metas[0]["max_points"])

    gts = np.zeros((sample_count, max_points, 2), dtype=np.float64)
    point_counts = np.zeros(sample_count, dtype=np.int64)
    task_ids = [""] * sample_count
    # Per-model native heatmaps (flip TTA) and multi-scale heatmaps.
    native_heatmaps = [
        np.zeros((sample_count, max_points, hm_size, hm_size), dtype=np.float32)
        for _ in models
    ]
    scale_heatmaps = [
        np.zeros((sample_count, max_points, hm_size, hm_size), dtype=np.float32)
        for _ in models
    ]

    offset = 0
    for images, _, _, coords_gt, batch_tasks, batch_point_counts in tqdm(
        loader, desc="Val regression TTA"
    ):
        images = images.to(device)
        batch_n = images.shape[0]
        positions = np.arange(offset, offset + batch_n)
        gts[positions] = coords_gt.numpy()
        point_counts[offset:offset + batch_n] = np.asarray(batch_point_counts)
        task_ids[offset:offset + batch_n] = list(batch_tasks)

        for tid in sorted(set(batch_tasks)):
            mask = [i for i, t in enumerate(batch_tasks) if t == tid]
            use_flip = tid not in no_tta_tasks
            for m_index, model in enumerate(models):
                native_views = collect_heatmaps(
                    model, images[mask], use_flip, (1.0,), hm_size
                )
                native_heatmaps[m_index][positions[mask]] = native_views[0].cpu().numpy()
                scale_views = collect_heatmaps(
                    model, images[mask], use_flip, (0.9, 1.0, 1.1), hm_size
                )
                averaged = torch.stack(scale_views).mean(dim=0)
                scale_heatmaps[m_index][positions[mask]] = averaged.cpu().numpy()
        offset += batch_n

    candidate_coords = {}
    summary_rows, per_task_rows = [], []
    for candidate in CANDIDATES:
        beta = BETA_BY_CANDIDATE[candidate]
        source = scale_heatmaps if candidate == "hmavg_b50_ms" else native_heatmaps

        if candidate.startswith("hmavg"):
            merged = torch.as_tensor(np.mean(source, axis=0))
            coords = soft_argmax(merged, beta).numpy()
        else:
            decoded = []
            for heatmap in source:
                decoded.append(soft_argmax(torch.as_tensor(heatmap), beta).numpy())
            if candidate.startswith("coordavg"):
                coords = np.mean(decoded, axis=0)
            else:
                coords = np.median(decoded, axis=0)
        candidate_coords[candidate] = coords

        parts = [
            sample_error_parts(coords[i], gts[i], int(point_counts[i]))
            for i in range(sample_count)
        ]
        mae = per_task_mae(parts, task_ids)
        task_mean = float(np.mean(list(mae.values())))
        summary_rows.append({"candidate": candidate, "task_mean_MAE": task_mean})
        for tid, value in mae.items():
            per_task_rows.append({
                "candidate": candidate, "task_id": tid, "MAE": value,
            })

    summary = pd.DataFrame(summary_rows)
    per_task_table = pd.DataFrame(per_task_rows)
    print("\n=== Task-mean MAE by candidate ===")
    print(summary.to_string(index=False))
    print("\n=== Per-task MAE ===")
    print(per_task_table.to_string(index=False))

    # REG_03 catastrophic-error audit on the production baseline.
    base_coords = candidate_coords["hmavg_b50_flip"]
    reg03_idx = [i for i, t in enumerate(task_ids) if t == "REG_03"]
    reg03_errors = []
    for i in reg03_idx:
        pc = int(point_counts[i])
        err = np.abs(base_coords[i, :pc] * 255.0 - gts[i, :pc] * 255.0)
        reg03_errors.append(err.reshape(-1))
    reg03_errors = np.concatenate(reg03_errors)
    print("\n=== REG_03 coordinate error audit (baseline) ===")
    print(f"  samples={len(reg03_idx)} p50={np.percentile(reg03_errors,50):.2f} "
          f"p90={np.percentile(reg03_errors,90):.2f} max={reg03_errors.max():.2f}")

    baseline_parts = [
        sample_error_parts(candidate_coords["hmavg_b50_flip"][i], gts[i],
                           int(point_counts[i]))
        for i in range(sample_count)
    ]
    best_row = summary.loc[summary["task_mean_MAE"].idxmin()]
    best_candidate = str(best_row["candidate"])
    best_parts = [
        sample_error_parts(candidate_coords[best_candidate][i], gts[i],
                           int(point_counts[i]))
        for i in range(sample_count)
    ]
    bootstrap = paired_bootstrap(
        baseline_parts, best_parts, task_ids, args.n_boot, rng
    )
    print(f"\n=== Paired bootstrap: {best_candidate} vs baseline (MAE, lower is better) ===")
    for key, value in bootstrap.items():
        print(f"  {key}: {value:.4f}" if isinstance(value, float) else f"  {key}: {value}")

    summary.to_csv(out_dir / "reg_tta_summary.csv", index=False)
    per_task_table.to_csv(out_dir / "reg_tta_per_task.csv", index=False)
    with open(out_dir / "reg_tta_bootstrap.json", "w", encoding="utf-8") as handle:
        json.dump(bootstrap, handle, indent=2)
    np.savez(
        out_dir / "reg_tta_coords.npz",
        gts=gts,
        point_counts=point_counts,
        task_ids=np.asarray(task_ids),
        candidates=np.asarray(CANDIDATES),
        **{candidate: candidate_coords[candidate] for candidate in CANDIDATES},
    )
    print(f"\nSaved summary -> {out_dir / 'reg_tta_summary.csv'}")
    print(f"Saved per-task -> {out_dir / 'reg_tta_per_task.csv'}")
    print(f"Saved bootstrap -> {out_dir / 'reg_tta_bootstrap.json'}")
    print(f"Saved coords -> {out_dir / 'reg_tta_coords.npz'}")


if __name__ == "__main__":
    main()

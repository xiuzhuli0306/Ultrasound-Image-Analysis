"""Verify detection TTA and multi-model box ensembles without retraining.

Stage 0 diagnosis on the production CenterNet checkpoint showed that the
remaining errors are high-IoU precision failures rather than recall failures:
DET_03 reaches mAP50 = 1.0 but only mAP75 = 0.111, and DET_02 shows the same
decay (0.818 -> 0.545). Averaging boxes across independent views and models
reduces coordinate variance, which directly targets the strict IoU thresholds
of mAP50:95.

This script evaluates four pre-registered TTA configurations:
  single     : native view only
  flip       : native + horizontal flip (current production setting)
  ms3        : scales 0.875 / 1.0 / 1.125, no flip
  ms3_flip   : three scales x flip = six views
For every configuration it reports each individual model and the box-averaged
multi-model ensemble, per-task mAP50 / mAP75 / mAP50:95, and a paired
bootstrap comparison of the strongest ensemble against the flip baseline.

The FPN is fully convolutional, so resized inputs are supported; decoded boxes
are always in normalized 0-1 coordinates and therefore need no rescaling.

Example
-------
    python verify_det_tta.py \
        --ckpt-paths outputs/resnet50_det_centernet_s42/best_det_model.pth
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

from train_detection_fpn import DetFPNDataset, box_iou_np, detection_maps

# Each view is (scale relative to the native size, apply horizontal flip).
VIEW_SPECS = {
    "single": [(1.0, False)],
    "flip": [(1.0, False), (1.0, True)],
    "ms3": [(0.875, False), (1.0, False), (1.125, False)],
    "ms3_flip": [
        (0.875, False), (0.875, True),
        (1.0, False), (1.0, True),
        (1.125, False), (1.125, True),
    ],
}
CONFIG_ORDER = ["single", "flip", "ms3", "ms3_flip"]


def load_det_model(weight_path: str, device: torch.device):
    """Load one detection checkpoint and build the matching network.

    Args:
        weight_path: Path to a detection checkpoint.
        device: Compute device.

    Returns:
        Tuple (model, normalization tag, encoder name).
    """
    ckpt = torch.load(weight_path, map_location="cpu", weights_only=False)
    encoder_name = str(ckpt.get("encoder_name", ""))
    if "centernet" in encoder_name:
        from train_detection_centernet import DetCenterNetNet

        model = DetCenterNetNet.from_checkpoint(ckpt)
    elif "fpn" in encoder_name:
        from train_detection_fpn import DetFPNNet

        model = DetFPNNet.from_checkpoint(ckpt)
    else:
        raise ValueError(
            f"Unsupported detection checkpoint (encoder_name={encoder_name}): "
            "only FPN and CenterNet checkpoints are supported."
        )
    model.load_state_dict(ckpt["model_state_dict"])
    norm_tag = str(ckpt.get("norm", "imagenet"))
    return model.to(device).eval(), norm_tag, encoder_name


@torch.no_grad()
def predict_views(model, images: torch.Tensor, task_id: str, config: str):
    """Run one TTA configuration and return averaged boxes and scores.

    Args:
        model: Detection network exposing model(images, task_id).
        images: Native-size normalized batch [B, 3, H, W].
        task_id: Detection task identifier for the per-task heads.
        config: Key of VIEW_SPECS.

    Returns:
        Tuple (boxes [B,4] in 0-1 xyxy, scores [B] in 0-1).
    """
    box_views, score_views = [], []
    native_size = int(images.shape[-1])
    for scale, do_flip in VIEW_SPECS[config]:
        x = images
        if do_flip:
            x = torch.flip(x, dims=[3])
        if scale != 1.0:
            target_size = int(round(native_size * scale))
            x = F.interpolate(
                x, size=(target_size, target_size),
                mode="bilinear", align_corners=False,
            )
        out = model(x, task_id)
        boxes = out[:, :4].detach().clone()
        scores = torch.sigmoid(out[:, 4]).detach()
        if do_flip:
            # Map the flipped-view box back to the native orientation.
            boxes = torch.stack([
                1.0 - boxes[:, 2], boxes[:, 1],
                1.0 - boxes[:, 0], boxes[:, 3],
            ], dim=1)
        box_views.append(boxes)
        score_views.append(scores)
    return torch.stack(box_views).mean(dim=0), torch.stack(score_views).mean(dim=0)


def evaluate(boxes: np.ndarray, gts: np.ndarray, task_ids: list[str]):
    """Compute per-task and task-mean detection metrics.

    Args:
        boxes: Predicted boxes [N, 4] in 0-1 xyxy.
        gts: Ground-truth boxes [N, 4] in 0-1 xyxy.
        task_ids: Task identifier per sample.

    Returns:
        Tuple (per-task dict, task-mean mAP50:95).
    """
    per_task = {}
    for tid in sorted(set(task_ids)):
        idx = [i for i, t in enumerate(task_ids) if t == tid]
        ious = np.array([box_iou_np(gts[i], boxes[i]) for i in idx])
        m50, m75, m5095 = detection_maps(ious)
        per_task[tid] = {
            "n": len(idx), "mAP50": m50, "mAP75": m75, "mAP5095": m5095,
        }
    task_mean = float(np.mean([v["mAP5095"] for v in per_task.values()]))
    return per_task, task_mean


def paired_bootstrap(boxes_a, boxes_b, gts, task_ids, n_boot, rng):
    """Bootstrap the task-mean mAP50:95 difference (b minus a) within tasks.

    Args:
        boxes_a: Candidate A boxes [N, 4].
        boxes_b: Candidate B boxes [N, 4].
        gts: Ground-truth boxes [N, 4].
        task_ids: Task identifier per sample.
        n_boot: Number of bootstrap replicates.
        rng: NumPy random generator.

    Returns:
        Dict with point difference, percentile interval and win frequency.
    """
    iou_a = np.array([box_iou_np(gts[i], boxes_a[i]) for i in range(len(gts))])
    iou_b = np.array([box_iou_np(gts[i], boxes_b[i]) for i in range(len(gts))])
    groups = {
        tid: np.array([i for i, t in enumerate(task_ids) if t == tid])
        for tid in sorted(set(task_ids))
    }

    def task_mean_from_ious(iou_array):
        values = []
        for indices in groups.values():
            _, _, m5095 = detection_maps(iou_array[indices])
            values.append(m5095)
        return float(np.mean(values))

    point_a = task_mean_from_ious(iou_a)
    point_b = task_mean_from_ious(iou_b)
    deltas = []
    for _ in range(n_boot):
        boot_a = np.empty_like(iou_a)
        boot_b = np.empty_like(iou_b)
        for indices in groups.values():
            picked = rng.choice(indices, size=len(indices), replace=True)
            boot_a[indices] = iou_a[picked]
            boot_b[indices] = iou_b[picked]
        deltas.append(task_mean_from_ious(boot_b) - task_mean_from_ious(boot_a))
    deltas = np.asarray(deltas)
    return {
        "point_a": point_a,
        "point_b": point_b,
        "point_difference": point_b - point_a,
        "p2.5": float(np.percentile(deltas, 2.5)),
        "p50": float(np.percentile(deltas, 50)),
        "p97.5": float(np.percentile(deltas, 97.5)),
        "win_frequency": float(np.mean(deltas > 0.0)),
    }


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--dataset-root", default="data")
    parser.add_argument(
        "--ckpt-paths",
        default="outputs/resnet50_det_centernet_s42/best_det_model.pth",
        help="Comma-separated detection checkpoint paths for box averaging.",
    )
    parser.add_argument("--out-dir", default="outputs/verify_det_tta")
    parser.add_argument("--batch-size", type=int, default=16)
    parser.add_argument("--n-boot", type=int, default=2000)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    rng = np.random.default_rng(args.seed)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    root = Path(args.dataset_root)

    weight_paths = [p.strip() for p in args.ckpt_paths.split(",") if p.strip()]
    loaded = []
    for weight_path in weight_paths:
        model, norm_tag, encoder_name = load_det_model(weight_path, device)
        tag = Path(weight_path).parent.name
        loaded.append({"model": model, "norm": norm_tag, "tag": tag})
        print(f"Loaded {tag} ({encoder_name}, norm={norm_tag})")

    # Group models by normalization so each one uses its matching val loader.
    norm_groups = {}
    for item in loaded:
        norm_groups.setdefault(item["norm"], []).append(item)

    sample_count = None
    gts, val_task_ids = None, None
    # Per-model predictions: model_tag -> config -> (boxes [N,4], scores [N]).
    model_predictions = {item["tag"]: {} for item in loaded}

    for norm_tag, items in norm_groups.items():
        val_set = DetFPNDataset(root / "val.npz", training=False, norm=norm_tag)
        loader = DataLoader(
            val_set, batch_size=args.batch_size, shuffle=False,
            num_workers=4, pin_memory=True,
        )
        if sample_count is None:
            sample_count = len(val_set)
        elif len(val_set) != sample_count:
            raise RuntimeError("Validation loaders with different norms have different sizes.")

        offset = 0
        for images, bboxes, task_ids in tqdm(loader, desc=f"Val TTA ({norm_tag})"):
            images = images.to(device)
            batch_n = images.shape[0]
            positions = np.arange(offset, offset + batch_n)
            if gts is None:
                gts = np.zeros((sample_count, 4), dtype=np.float64)
                val_task_ids = np.empty(sample_count, dtype=object)
            gts[positions] = bboxes.numpy()
            val_task_ids[positions] = list(task_ids)

            for item in items:
                for config in CONFIG_ORDER:
                    store = model_predictions[item["tag"]].setdefault(
                        config, (
                            np.zeros((sample_count, 4), dtype=np.float64),
                            np.zeros(sample_count, dtype=np.float64),
                        )
                    )
                    for tid in sorted(set(task_ids)):
                        mask = [i for i, t in enumerate(task_ids) if t == tid]
                        boxes, scores = predict_views(
                            item["model"], images[mask], tid, config
                        )
                        store[0][positions[mask]] = boxes.cpu().numpy()
                        store[1][positions[mask]] = scores.cpu().numpy()
            offset += batch_n

    summary_rows, per_task_rows = [], []
    ensemble_boxes = {}
    model_tags = [item["tag"] for item in loaded]

    for config in CONFIG_ORDER:
        # Multi-model box ensemble: average normalized boxes and scores.
        boxes_ensemble = np.mean(
            [model_predictions[tag][config][0] for tag in model_tags], axis=0
        )
        scores_ensemble = np.mean(
            [model_predictions[tag][config][1] for tag in model_tags], axis=0
        )
        ensemble_boxes[config] = boxes_ensemble

        for tag in model_tags:
            per_task, task_mean = evaluate(
                model_predictions[tag][config][0], gts, val_task_ids
            )
            summary_rows.append({
                "entity": tag, "config": config, "task_mean_mAP5095": task_mean,
            })
            append_per_task(per_task_rows, tag, config, per_task)

        per_task, task_mean = evaluate(boxes_ensemble, gts, val_task_ids)
        summary_rows.append({
            "entity": "ensemble", "config": config, "task_mean_mAP5095": task_mean,
        })
        append_per_task(per_task_rows, "ensemble", config, per_task)

    summary = pd.DataFrame(summary_rows)
    per_task_table = pd.DataFrame(per_task_rows)
    print("\n=== Task-mean mAP50:95 by entity and TTA configuration ===")
    print(summary.pivot(index="entity", columns="config", values="task_mean_mAP5095")
          .reindex(columns=CONFIG_ORDER).to_string())
    print("\n=== Per-task details ===")
    print(per_task_table.to_string(index=False))

    bootstrap = paired_bootstrap(
        ensemble_boxes["flip"], ensemble_boxes["ms3_flip"],
        gts, val_task_ids, args.n_boot, rng,
    )
    print("\n=== Paired bootstrap: ensemble ms3_flip vs flip ===")
    for key, value in bootstrap.items():
        print(f"  {key}: {value:.4f}" if isinstance(value, float) else f"  {key}: {value}")

    summary.to_csv(out_dir / "det_tta_summary.csv", index=False)
    per_task_table.to_csv(out_dir / "det_tta_per_task.csv", index=False)
    with open(out_dir / "det_tta_bootstrap.json", "w", encoding="utf-8") as handle:
        json.dump(bootstrap, handle, indent=2)
    np.savez(
        out_dir / "det_tta_boxes.npz",
        gts=gts,
        task_ids=np.asarray(val_task_ids),
        model_tags=np.asarray(model_tags),
        configs=np.asarray(CONFIG_ORDER),
        **{f"ensemble_{c}": ensemble_boxes[c] for c in CONFIG_ORDER},
        **{
            f"{tag}_{c}": model_predictions[tag][c][0]
            for tag in model_tags for c in CONFIG_ORDER
        },
    )
    print(f"\nSaved summary -> {out_dir / 'det_tta_summary.csv'}")
    print(f"Saved per-task -> {out_dir / 'det_tta_per_task.csv'}")
    print(f"Saved bootstrap -> {out_dir / 'det_tta_bootstrap.json'}")
    print(f"Saved boxes -> {out_dir / 'det_tta_boxes.npz'}")


def append_per_task(rows, entity, config, per_task):
    """Flatten a per-task metric dict into summary rows."""
    for tid, metrics in per_task.items():
        rows.append({
            "entity": entity, "config": config, "task_id": tid,
            "samples": metrics["n"], "mAP50": metrics["mAP50"],
            "mAP75": metrics["mAP75"], "mAP5095": metrics["mAP5095"],
        })


if __name__ == "__main__":
    main()

"""Visualise segmentation errors and separate boundary shift from whole-region error.

Teacher's guidance: before adding any Boundary Loss, draw the error regions of
the weak tasks (SEG_01 / SEG_11 / SEG_12) and decide whether the dominant error
is a narrow BOUNDARY OFFSET (prediction edge sits slightly inside/outside the
GT edge) or a whole-REGION failure (an entire structure is missed or a false
structure is invented).
  * boundary offset -> a light boundary loss may help;
  * whole-region error -> fix data / features / generalisation instead;
    adding boundary supervision would not address it.
  The teacher also asked not to sacrifice the global score for one or two
  weak subtasks, so this script targets the specific tasks only.

For every target task this script reproduces the EXACT submitted prediction
(per-task routing, per-model training resolution, horizontal-flip TTA, and the
optional per-task background bias from seg_thresholds.json), all on the
official 256x256 grid, and produces:

  1. One 4-panel figure per worst sample:
       [image] [GT overlay] [prediction overlay]
       [error overlay: TP green / FP red / FN blue, GT edge yellow, pred edge cyan]
  2. A quantitative boundary-band analysis. For every error pixel we compute
     its distance to the GT boundary with cv2.distanceTransform:
       - FN pixel inside GT with a small distance -> edge shrink (boundary);
       - FN pixel deep inside GT -> a whole area is missed (region);
       - FP pixel just outside GT -> edge dilation (boundary);
       - FP pixel far from GT -> a false area is invented (region).
     Errors are binned into distance bands [0-2, 2-4, 4-8, 8-16, >=16] px,
     and each task gets a near-boundary vs far-region fraction and a verdict.
  3. boundary_region_summary.csv and a grouped bar chart of the band fractions.

Usage:
    python visualize_seg_errors.py --route seg_route.json \
        --seg-threshold seg_thresholds.json \
        --tasks SEG_01,SEG_11,SEG_12 --max-per-task 8
"""
from __future__ import annotations

import argparse
import json
from collections import defaultdict
from pathlib import Path

import cv2
import numpy as np
import pandas as pd
import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader
from tqdm import tqdm

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import Patch

# Reuse the exact routing/forward implementation and the segmentation dataset.
from verify_seg_ensemble import load_model, forward_logits
from train_segment import SegOnlyDataset, seg_transforms

ENSEMBLE_TAG = "ensemble"

# ImageNet normalisation used by seg_transforms (for de-normalising the image).
MEAN = torch.tensor([0.485, 0.456, 0.406]).view(3, 1, 1)
STD = torch.tensor([0.229, 0.224, 0.225]).view(3, 1, 1)

# Fixed label colours (index 0 is background -> black).
PALETTE = np.array(
    [
        [0, 0, 0],        # 0 background
        [240, 92, 92],    # 1
        [78, 186, 112],   # 2
        [74, 126, 232],   # 3
        [245, 170, 40],   # 4
    ],
    dtype=np.uint8,
)

# Error overlay colours (RGB, 0-255).
C_TP = np.array([60, 185, 95], dtype=np.uint8)
C_FP = np.array([232, 70, 60], dtype=np.uint8)
C_FN = np.array([55, 115, 235], dtype=np.uint8)
C_GT_EDGE = (255, 255, 0)     # yellow
C_PRED_EDGE = (0, 235, 235)   # cyan

# Distance bands in pixels on the 256 grid (DIST_L2).
BAND_EDGES = np.array([0, 2, 4, 8, 16, 256], dtype=np.float32)
BAND_LABELS = ["0-2", "2-4", "4-8", "8-16", ">=16"]
N_BANDS = len(BAND_LABELS)


def apply_seg_bg_bias(probs: torch.Tensor, bias: float) -> torch.Tensor:
    """Apply a per-task background logit bias to softmax probabilities.

    Identical to test_inference.apply_seg_bg_bias: multiplies the background
    probability by exp(bias), renormalises, and argmaxes. bias=0 is a no-op.

    Args:
        probs: Softmax probabilities of shape (N, C, H, W).
        bias: Background logit bias.

    Returns:
        Hard class map of shape (N, H, W).
    """
    if bias is None or float(bias) == 0.0:
        return probs.argmax(dim=1)
    scale = torch.ones(probs.shape[1], dtype=probs.dtype, device=probs.device)
    scale[0] = float(np.exp(float(bias)))
    scaled = probs * scale.view(1, -1, 1, 1)
    scaled = scaled / scaled.sum(dim=1, keepdim=True).clamp_min(1e-12)
    return scaled.argmax(dim=1)


def denormalise(img: torch.Tensor) -> np.ndarray:
    """Undo ImageNet normalisation for display.

    Args:
        img: Float tensor of shape (3, H, W) on CPU.

    Returns:
        uint8 RGB image of shape (H, W, 3).
    """
    x = (img * STD + MEAN).clamp(0.0, 1.0).permute(1, 2, 0).numpy()
    return (x * 255.0).astype(np.uint8)


def draw_contours(image_u8: np.ndarray, binary: np.ndarray,
                  color, thickness: int = 1) -> np.ndarray:
    """Draw external contours of a binary label onto an RGB uint8 image.

    Args:
        image_u8: RGB uint8 image to draw on (not modified).
        binary: Boolean/uint8 HxW mask.
        color: RGB tuple for the contour.
        thickness: Contour thickness.

    Returns:
        Image with contours drawn.
    """
    out = image_u8.copy()
    contours, _ = cv2.findContours(
        binary.astype(np.uint8), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE
    )
    cv2.drawContours(out, contours, -1, color, thickness,
                     lineType=cv2.LINE_AA)
    return out


def overlay_labels(image_u8: np.ndarray, label: np.ndarray,
                   alpha: float = 0.45) -> np.ndarray:
    """Overlay the coloured label with its yellow edge on the image.

    Args:
        image_u8: RGB uint8 image.
        label: Integer class map HxW.
        alpha: Label colour strength.

    Returns:
        Blended RGB uint8 image.
    """
    out = image_u8.copy()
    colored = PALETTE[label]
    fg = label > 0
    out[fg] = (
        (1.0 - alpha) * out[fg].astype(np.float32)
        + alpha * colored[fg].astype(np.float32)
    ).astype(np.uint8)
    return draw_contours(out, fg, C_GT_EDGE, 1)


def overlay_errors(image_u8: np.ndarray, gt: np.ndarray,
                   pred: np.ndarray) -> np.ndarray:
    """Build the TP/FP/FN error overlay with GT and prediction edges.

    Args:
        image_u8: RGB uint8 image.
        gt: Boolean foreground GT map HxW.
        pred: Boolean foreground prediction map HxW.

    Returns:
        RGB uint8 error overlay.
    """
    out = (image_u8.astype(np.float32) * 0.35).astype(np.uint8)
    tp = gt & pred
    fp = pred & ~gt
    fn = gt & ~pred

    def paint(mask, color):
        out[mask] = (
            0.5 * out[mask].astype(np.float32)
            + 0.5 * color.astype(np.float32)
        ).astype(np.uint8)

    paint(tp, C_TP)
    paint(fp, C_FP)
    paint(fn, C_FN)
    out = draw_contours(out, gt, C_GT_EDGE, 1)
    out = draw_contours(out, pred, C_PRED_EDGE, 1)
    return out


def boundary_band_hist(gt_fg: np.ndarray, pred_fg: np.ndarray):
    """Histogram FN and FP pixels by their distance to the GT boundary.

    distanceTransform gives each foreground pixel its distance to the nearest
    background pixel (inside depth) and each background pixel its distance to
    the nearest foreground pixel (outside gap). Near-boundary FN/FP indicate an
    edge offset; far-from-edge FN/FP indicate a whole-region error.

    Args:
        gt_fg: Boolean foreground GT map HxW.
        pred_fg: Boolean foreground prediction map HxW.

    Returns:
        Tuple (fn_hist, fp_hist, n_fn, n_fp) where each histogram has length
        N_BANDS and counts pixels per distance band.
    """
    gt_u8 = gt_fg.astype(np.uint8)
    fn = gt_fg & ~pred_fg
    fp = pred_fg & ~gt_fg

    dt_inside = cv2.distanceTransform(gt_u8, cv2.DIST_L2, 3)
    dt_outside = cv2.distanceTransform((1 - gt_u8).astype(np.uint8),
                                       cv2.DIST_L2, 3)

    fn_dist = dt_inside[fn]
    fp_dist = dt_outside[fp]
    fn_hist, _ = np.histogram(fn_dist, bins=BAND_EDGES)
    fp_hist, _ = np.histogram(fp_dist, bins=BAND_EDGES)
    return fn_hist.astype(np.int64), fp_hist.astype(np.int64), int(fn.sum()), int(fp.sum())


def save_sample_figure(out_path: Path, task: str, sample_idx: int,
                       image_u8: np.ndarray, gt: np.ndarray,
                       pred: np.ndarray, dice: float,
                       n_fp: int, n_fn: int) -> None:
    """Save the 4-panel diagnostic figure for one sample.

    Args:
        out_path: Destination png path.
        task: Task id.
        sample_idx: Global index of the sample within the seg dataset.
        image_u8: RGB uint8 image.
        gt: Integer GT class map.
        pred: Integer predicted class map.
        dice: Foreground Dice of this sample.
        n_fp: Foreground FP pixel count.
        n_fn: Foreground FN pixel count.
    """
    gt_fg = gt > 0
    pred_fg = pred > 0
    fig, axes = plt.subplots(1, 4, figsize=(16, 4.4))

    axes[0].imshow(image_u8)
    axes[0].set_title("Image")
    axes[1].imshow(overlay_labels(image_u8, gt))
    axes[1].set_title("GT overlay (yellow edge)")
    axes[2].imshow(overlay_labels(image_u8, pred))
    axes[2].set_title("Prediction overlay (yellow edge)")
    axes[3].imshow(overlay_errors(image_u8, gt_fg, pred_fg))
    axes[3].set_title("Errors: TP green / FP red / FN blue")
    axes[3].legend(
        handles=[
            Patch(facecolor=(C_TP / 255.0).tolist(), label="TP"),
            Patch(facecolor=(C_FP / 255.0).tolist(), label="FP (over-seg)"),
            Patch(facecolor=(C_FN / 255.0).tolist(), label="FN (under-seg)"),
            Patch(facecolor=(1.0, 1.0, 0.0), label="GT edge"),
            Patch(facecolor=(0.0, 0.92, 0.92), label="pred edge"),
        ],
        loc="upper right",
        fontsize=7,
        framealpha=0.8,
    )

    for ax in axes:
        ax.axis("off")
    fig.suptitle(
        f"{task}  sample {sample_idx}   fg Dice={dice:.3f}   "
        f"FP={n_fp}  FN={n_fn}",
        fontsize=11,
    )
    fig.tight_layout(rect=(0, 0, 1, 0.95))
    fig.savefig(out_path, dpi=120, bbox_inches="tight")
    plt.close(fig)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--dataset-root", default="data")
    parser.add_argument("--route", default="seg_route.json")
    parser.add_argument(
        "--seg-threshold", default="seg_thresholds.json",
        help="Background-bias json; use 'none' to disable (bias=0).",
    )
    parser.add_argument("--tasks", default="SEG_01,SEG_11,SEG_12")
    parser.add_argument("--out", default="seg_error_viz")
    parser.add_argument("--max-per-task", type=int, default=8,
                        help="Only the worst N samples per task are drawn.")
    parser.add_argument("--all-samples", action="store_true",
                        help="Draw every sample instead of the worst N.")
    parser.add_argument("--batch-size", type=int, default=8)
    parser.add_argument("--tta", dest="tta", action="store_true", default=None)
    parser.add_argument("--no-tta", dest="tta", action="store_false")
    args = parser.parse_args()

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    target_tasks = [t.strip() for t in args.tasks.split(",") if t.strip()]
    out_dir = Path(args.out)
    out_dir.mkdir(parents=True, exist_ok=True)

    with open(args.route, "r", encoding="utf-8") as f:
        route_cfg = json.load(f)
    tags = route_cfg["model_tags"]
    weights = route_cfg["model_weights"]
    sizes = route_cfg["model_resolutions"]
    route = route_cfg["route"]
    use_tta = route_cfg.get("tta", True) if args.tta is None else args.tta

    bias_map = {}
    if args.seg_threshold.lower() != "none" and Path(args.seg_threshold).exists():
        with open(args.seg_threshold, "r", encoding="utf-8") as f:
            bias_map = json.load(f).get("bias", {})
        active = {k: v for k, v in bias_map.items() if float(v) != 0.0}
        print(f"Thresholds: {args.seg_threshold} | active biases: {active}")
    else:
        print("Thresholds: none (bias=0, plain argmax)")

    print(f"Route: {args.route} | models={tags} | TTA={use_tta} | "
          f"tasks={target_tasks}")

    val_set = SegOnlyDataset(
        Path(args.dataset_root) / "val.npz",
        transform=seg_transforms(False),
    )
    C = val_set.num_classes
    val_loader = DataLoader(
        val_set, batch_size=args.batch_size, shuffle=False,
        num_workers=4, pin_memory=True,
    )

    models = []
    for k, wp in enumerate(weights):
        model, _, ckpt_size = load_model(wp, C, device)
        img_size = int(sizes[k]) if sizes is not None else ckpt_size
        models.append(model)
        sizes[k] = img_size

    # Per-task storage: sample figures and cumulative boundary-band histograms.
    samples = defaultdict(list)
    fn_hist_sum = defaultdict(lambda: np.zeros(N_BANDS, dtype=np.int64))
    fp_hist_sum = defaultdict(lambda: np.zeros(N_BANDS, dtype=np.int64))
    glob = defaultdict(lambda: {"tp": 0, "fp": 0, "fn": 0, "gt": 0, "pred": 0})

    global_idx = 0
    with torch.no_grad():
        for images, masks, task_ids in tqdm(val_loader, desc="Error visualisation"):
            images = images.to(device)
            masks = masks.to(device)
            base_size = int(images.shape[-1])

            probs_each = []
            for k, model in enumerate(models):
                logits = forward_logits(
                    model, images, use_tta, int(sizes[k]), base_size
                )
                probs_each.append(F.softmax(logits, dim=1))
            ensemble_probs = torch.stack(probs_each, dim=0).mean(dim=0)

            for tid in set(task_ids):
                if tid not in target_tasks:
                    continue
                idx = [i for i, t in enumerate(task_ids) if t == tid]
                idx_t = torch.as_tensor(idx, device=device)
                chosen = route.get(tid, ENSEMBLE_TAG)
                if chosen == ENSEMBLE_TAG:
                    sel = ensemble_probs[idx_t]
                else:
                    k = tags.index(chosen)
                    sel = probs_each[k][idx_t]

                bias = float(bias_map.get(tid, 0.0))
                pred_maps = apply_seg_bg_bias(sel, bias).cpu().numpy().astype(np.uint8)
                gt_maps = masks[idx_t].cpu().numpy().astype(np.uint8)
                imgs_cpu = images[idx_t].cpu()

                for j in range(len(idx)):
                    sample_idx = global_idx + idx[j]
                    image_u8 = denormalise(imgs_cpu[j])
                    gt = gt_maps[j]
                    pred = pred_maps[j]
                    gt_fg = gt > 0
                    pred_fg = pred > 0

                    tp = gt_fg & pred_fg
                    fp = pred_fg & ~gt_fg
                    fn = gt_fg & ~pred_fg
                    n_tp, n_fp, n_fn = int(tp.sum()), int(fp.sum()), int(fn.sum())
                    denom = 2 * n_tp + n_fp + n_fn
                    dice = 2.0 * n_tp / denom if denom > 0 else 0.0

                    fn_hist, fp_hist, _, _ = boundary_band_hist(gt_fg, pred_fg)
                    fn_hist_sum[tid] += fn_hist
                    fp_hist_sum[tid] += fp_hist
                    g = glob[tid]
                    g["tp"] += n_tp
                    g["fp"] += n_fp
                    g["fn"] += n_fn
                    g["gt"] += int(gt_fg.sum())
                    g["pred"] += int(pred_fg.sum())

                    samples[tid].append({
                        "sample_idx": sample_idx,
                        "image": image_u8,
                        "gt": gt,
                        "pred": pred,
                        "dice": dice,
                        "fp": n_fp,
                        "fn": n_fn,
                        "n_err": n_fp + n_fn,
                    })
            global_idx += len(task_ids)

    # ---- Per-task quantitative summary and figures ----
    summary_rows = []
    summary_data = {}
    for tid in target_tasks:
        if tid not in samples:
            print(f"[warn] {tid} not found in the validation set, skipped.")
            continue
        task_dir = out_dir / tid
        task_dir.mkdir(parents=True, exist_ok=True)

        g = glob[tid]
        dice_global = (
            2.0 * g["tp"] / (2.0 * g["tp"] + g["fp"] + g["fn"])
            if (2 * g["tp"] + g["fp"] + g["fn"]) > 0 else 0.0
        )

        fn_h = fn_hist_sum[tid].astype(np.float64)
        fp_h = fp_hist_sum[tid].astype(np.float64)
        fn_total = fn_h.sum()
        fp_total = fp_h.sum()
        err_total = fn_total + fp_total

        # Near-boundary = first two bands (distance < 4px).
        # Far-region = last two bands (distance >= 8px); the 4-8 band is a
        # transition and is excluded from both for a conservative verdict.
        fn_near = fn_h[0:2].sum()
        fn_far = fn_h[3:5].sum()
        fp_near = fp_h[0:2].sum()
        fp_far = fp_h[3:5].sum()
        near_pct = (fn_near + fp_near) / err_total if err_total > 0 else 0.0
        far_pct = (fn_far + fp_far) / err_total if err_total > 0 else 0.0

        if far_pct >= 0.5:
            verdict = "REGION-dominant (whole-area errors): boundary loss unlikely to help"
        elif near_pct >= 0.5:
            verdict = "BOUNDARY-dominant (edge offset): a light boundary loss is justified"
        else:
            verdict = "MIXED boundary/region"

        row = {
            "task": tid,
            "samples": len(samples[tid]),
            "GT_fg": g["gt"],
            "pred_fg": g["pred"],
            "TP": g["tp"],
            "FP": g["fp"],
            "FN": g["fn"],
            "global_fg_dice": round(dice_global, 4),
            "FN_near_d<4": int(fn_near),
            "FN_far_d>=8": int(fn_far),
            "FN_near_pct": round(float(fn_near / fn_total), 4) if fn_total else 0.0,
            "FN_far_pct": round(float(fn_far / fn_total), 4) if fn_total else 0.0,
            "FP_near_d<4": int(fp_near),
            "FP_far_d>=8": int(fp_far),
            "FP_near_pct": round(float(fp_near / fp_total), 4) if fp_total else 0.0,
            "FP_far_pct": round(float(fp_far / fp_total), 4) if fp_total else 0.0,
            "all_error_near_pct": round(float(near_pct), 4),
            "all_error_far_pct": round(float(far_pct), 4),
            "verdict": verdict,
        }
        summary_rows.append(row)
        summary_data[tid] = (fn_h, fp_h, fn_total, fp_total)

        # Draw the worst-N samples (or all).
        ordered = sorted(samples[tid], key=lambda s: s["n_err"], reverse=True)
        chosen = ordered if args.all_samples else ordered[: args.max_per_task]
        for s in chosen:
            save_sample_figure(
                task_dir / f"sample_{s['sample_idx']:04d}.png",
                tid, s["sample_idx"], s["image"], s["gt"], s["pred"],
                s["dice"], s["fp"], s["fn"],
            )
        print(
            f"[{tid}] global fg dice={dice_global:.4f}  FP={g['fp']} FN={g['fn']}  "
            f"near(d<4)={near_pct:.1%}  far(d>=8)={far_pct:.1%}  -> {verdict}"
        )

    if not summary_rows:
        print("No target tasks were processed; check --tasks.")
        return

    summary_df = pd.DataFrame(summary_rows)
    summary_csv = out_dir / "boundary_region_summary.csv"
    summary_df.to_csv(summary_csv, index=False)
    print(f"\nSaved quantitative summary to {summary_csv}")

    # Grouped bar chart: per-task FN/FP distance-band fractions.
    present_tasks = [r["task"] for r in summary_rows]
    n_tasks = len(present_tasks)
    fig, axes = plt.subplots(1, n_tasks, figsize=(5.2 * n_tasks, 4.4),
                             squeeze=False)
    x = np.arange(N_BANDS)
    width = 0.38
    for ax_i, tid in enumerate(present_tasks):
        fn_h, fp_h, fn_total, fp_total = summary_data[tid]
        fn_frac = fn_h / fn_total if fn_total > 0 else np.zeros(N_BANDS)
        fp_frac = fp_h / fp_total if fp_total > 0 else np.zeros(N_BANDS)
        ax = axes[0][ax_i]
        ax.bar(x - width / 2, fn_frac, width, label="FN (missed)",
               color=(C_FN / 255.0).tolist())
        ax.bar(x + width / 2, fp_frac, width, label="FP (extra)",
               color=(C_FP / 255.0).tolist())
        ax.set_xticks(x)
        ax.set_xticklabels(BAND_LABELS)
        ax.set_xlabel("distance to GT boundary (px)")
        ax.set_ylabel("fraction of error pixels")
        row = next(r for r in summary_rows if r["task"] == tid)
        ax.set_title(
            f"{tid}  dice={row['global_fg_dice']}\n"
            f"near={row['all_error_near_pct']:.0%}  far={row['all_error_far_pct']:.0%}",
            fontsize=10,
        )
        ax.legend(fontsize=8)
    fig.suptitle(
        "Boundary-band distribution: bars near 0 = boundary offset; "
        "bars far right = whole-region error",
        fontsize=11,
    )
    fig.tight_layout(rect=(0, 0, 1, 0.94))
    band_png = out_dir / "boundary_band_distribution.png"
    fig.savefig(band_png, dpi=130, bbox_inches="tight")
    plt.close(fig)
    print(f"Saved boundary-band chart to {band_png}")

    print("\n" + "=" * 90)
    print("How to read the verdict")
    print("=" * 90)
    print("  near (d<4px) high  -> errors hug the GT edge = boundary offset")
    print("                         -> a light boundary loss is justified.")
    print("  far  (d>=8px) high -> errors are deep inside/outside the region")
    print("                         = whole-area miss/false area -> boundary loss")
    print("                         will not help; focus on data/features.")
    print("  Inspect the per-sample pngs in each task folder to confirm visually.")


if __name__ == "__main__":
    main()

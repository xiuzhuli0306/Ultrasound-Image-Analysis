"""Per-task routing and ensembling verification for segmentation models
(supports mixed training resolutions).

Loads several segmentation models trained with different losses, backbones and
training resolutions, and compares them on the validation set per task:
- If one single model beats the runner-up by more than `threshold` (a large and
  reliable gap), that task uses that single model directly.
- Otherwise (small gap), the task uses the equal-weight ensemble of averaged
  softmax probabilities, which is more robust.
- If the equal-weight ensemble itself scores higher than the selected single
  model, the task also uses the ensemble.

A pure oracle upper bound (the highest candidate per task) is reported as a
ceiling reference. Finally, seg_route.json (including each model's training
resolution) is exported so test_inference.py can route by task_id, keeping the
validation and submission pipelines exactly consistent.

Cross-resolution convention: the validation set is always scored on the 256
grid (matching the test submission). Each model first resizes the input to its
own training resolution (img_size) before the forward pass, then resizes the
output logits back to 256, after which softmax, ensembling, routing and Dice
all run on the same grid. This lets a 320-trained model contribute correctly
instead of being fed a 256 input by mistake.

Resolution sources (in priority order):
1. The --resolutions command-line argument (aligned one-to-one with --weights;
   the most reliable source).
2. The img_size field stored in the checkpoint.
3. If neither is available, the default is 256.

Usage (mixing 256 and 320 models):
python verify_seg_ensemble.py \
    --weights outputs/resnet50_segment_only_augment/best_seg_model.pth \
        outputs/resnet50_seg_weightedce/best_seg_model.pth \
        outputs/resnet50_seg_geo_f0/best_seg_model.pth \
        outputs/seg_geo_effb4/best_seg_model.pth \
        outputs/seg_geo_effb4_320/best_seg_model.pth \
        outputs/seg_geo_r50_320/best_seg_model.pth \
    --resolutions 256 256 256 256 320 320 \
    --threshold 0.03
"""
from __future__ import annotations

import argparse
import json
from collections import defaultdict
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader
from tqdm import tqdm
import segmentation_models_pytorch as smp

# Reuse the dataset, transforms and official Dice definition from the training script.
from train_segment import (
    SegOnlyDataset,
    seg_transforms,
    compute_dice_official,
    accumulate_class_stats,
)

ENSEMBLE_TAG = "ensemble"


def global_fg_dice(inter: np.ndarray, tot_t: np.ndarray, tot_p: np.ndarray) -> float:
    """Official foreground Dice from globally accumulated per-class counts.

    Classes 1..C-1 are pooled and summed across the whole task before the
    2*TP/(GT+PRED) ratio, matching compute_dice_official but aggregated over
    the entire validation set rather than averaged per batch.
    """
    i = float(inter[1:].sum())
    tt = float(tot_t[1:].sum())
    pp = float(tot_p[1:].sum())
    return float(2.0 * i / (tt + pp)) if (tt + pp) > 0 else 0.0


def select_route(single_means, ens_mean: float, tags, threshold: float):
    """Pick a single model only when it beats the runner-up by `threshold`
    and also beats the ensemble; otherwise fall back to the ensemble.
    """
    order = np.argsort(single_means)[::-1]
    best_k = int(order[0])
    gap = float(single_means[best_k]) - float(single_means[int(order[1])])
    if gap > threshold:
        if ens_mean > single_means[best_k]:
            return ENSEMBLE_TAG, float(ens_mean)
        return tags[best_k], float(single_means[best_k])
    return ENSEMBLE_TAG, float(ens_mean)


def load_model(weight_path: str, num_classes: int, device: torch.device):
    """Load a segmentation checkpoint and return (model, num_classes, img_size).

    img_size is the square resolution the model was trained at; legacy
    checkpoints without this field fall back to 256. The command-line
    --resolutions argument can override this returned value.
    """
    checkpoint = torch.load(weight_path, map_location=device, weights_only=False)
    model_classes = int(checkpoint.get("num_classes", num_classes))
    encoder_backbone = checkpoint.get("encoder_backbone", "resnet50")
    img_size = int(checkpoint.get("img_size", 256))
    model = smp.Unet(
        encoder_name=encoder_backbone,
        encoder_weights=None,
        in_channels=3,
        classes=model_classes,
    )
    model.load_state_dict(checkpoint["model_state_dict"])
    model.to(device).eval()
    return model, model_classes, img_size


def forward_logits(model, imgs, use_tta: bool, img_size: int, base_size: int):
    """Run one model and return logits aligned to the common base resolution.

    The input (already normalized at base_size) is resized to the model's
    training resolution before the forward pass, and the output logits are
    resized back to base_size so models trained at different resolutions can
    be ensembled and scored on one grid. Bilinear resize is linear and
    commutes with the per-channel normalization.
    """
    if img_size != base_size:
        imgs = F.interpolate(imgs, size=(img_size, img_size), mode="bilinear",
                             align_corners=False)
    if not use_tta:
        logits = model(imgs)
    else:
        logits1 = model(imgs)
        logits2 = torch.flip(model(torch.flip(imgs, dims=[3])), dims=[3])
        logits = (logits1 + logits2) / 2.0
    if img_size != base_size:
        logits = F.interpolate(logits, size=(base_size, base_size), mode="bilinear",
                               align_corners=False)
    return logits


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--dataset-root", default="data")
    parser.add_argument("--weights", nargs="+", default=None,
                        help="Paths to the best_seg_model.pth files participating "
                        "in routing/ensembling; multiple values are allowed. If "
                        "omitted, the list is read from --from-route.")
    parser.add_argument("--from-route", default=None,
                        help="Reuse model_weights / resolutions / tta / threshold "
                        "from an existing seg_route.json to avoid retyping the "
                        "weight paths.")
    parser.add_argument("--resolutions", type=int, nargs="+", default=None,
                        help="Optional per-model training resolution (square), "
                        "aligned one-to-one with --weights. Overrides the "
                        "img_size stored in each checkpoint. Example: "
                        "--resolutions 256 256 256 256 320 320")
    parser.add_argument("--batch-size", type=int, default=8)
    parser.add_argument("--threshold", type=float, default=None,
                        help="A single model is selected on its own only when its "
                        "lead exceeds this threshold; otherwise the ensemble is "
                        "used. If omitted, the threshold inside --from-route is "
                        "used, or 0.03.")
    parser.add_argument("--out-route", default="seg_route.json")
    parser.add_argument("--tta", action=argparse.BooleanOptionalAction, default=None,
                        help="Enable horizontal-flip TTA (on by default; the "
                        "setting from --from-route is reused when given).")
    args = parser.parse_args()

    # Resolve model list / resolution / threshold / TTA, optionally reusing an
    # existing route so the re-routing exactly reproduces the live ensemble.
    weights = args.weights
    resolutions = args.resolutions
    threshold = args.threshold
    use_tta = args.tta
    if args.from_route:
        with open(args.from_route, "r", encoding="utf-8") as f:
            old_cfg = json.load(f)
        if weights is None:
            weights = old_cfg["model_weights"]
        if resolutions is None and "model_resolutions" in old_cfg:
            resolutions = [int(x) for x in old_cfg["model_resolutions"]]
        if threshold is None:
            threshold = float(old_cfg.get("threshold", 0.03))
        if use_tta is None:
            use_tta = bool(old_cfg.get("tta", True))
    if not weights:
        raise SystemExit("provide --weights ... or --from-route ...")
    if threshold is None:
        threshold = 0.03
    if use_tta is None:
        use_tta = True

    if resolutions is not None and len(resolutions) != len(weights):
        raise ValueError(
            f"--resolutions has {len(resolutions)} values but --weights has "
            f"{len(weights)}; they must be aligned one-to-one."
        )

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    val_set = SegOnlyDataset(
        Path(args.dataset_root) / "val.npz",
        transform=seg_transforms(False),
    )
    val_loader = DataLoader(
        val_set,
        batch_size=args.batch_size,
        shuffle=False,
        num_workers=4,
        pin_memory=True,
    )

    models = []
    sizes = []
    tags = []
    for k, weight_path in enumerate(weights):
        model, _, ckpt_size = load_model(weight_path, val_set.num_classes, device)
        img_size = int(resolutions[k]) if resolutions is not None else ckpt_size
        models.append(model)
        sizes.append(img_size)
        tags.append(Path(weight_path).parent.name)
    print(f"Models (tag -> train resolution): {list(zip(tags, sizes))} | TTA: {use_tta}")

    single_dice = [defaultdict(list) for _ in models]
    ensemble_dice = defaultdict(list)
    task_samples = defaultdict(int)

    # Global (official, sum-based) per-class accumulation across all batches.
    n_class = val_set.num_classes

    def zero_counts():
        return np.zeros(n_class, dtype=np.float64)

    single_inter = [defaultdict(zero_counts) for _ in models]
    single_tt = [defaultdict(zero_counts) for _ in models]
    single_pp = [defaultdict(zero_counts) for _ in models]
    ens_inter = defaultdict(zero_counts)
    ens_tt = defaultdict(zero_counts)
    ens_pp = defaultdict(zero_counts)

    with torch.no_grad():
        for images, masks, task_ids in tqdm(val_loader, desc="Routing validation"):
            images = images.to(device)
            masks = masks.to(device)
            base_size = int(images.shape[-1])

            logits_each = [
                forward_logits(models[k], images, use_tta, sizes[k], base_size)
                for k in range(len(models))
            ]

            probs_each = [F.softmax(logits, dim=1) for logits in logits_each]
            ensemble_probs = torch.stack(probs_each, dim=0).mean(dim=0)

            for tid in set(task_ids):
                idx = [i for i, t in enumerate(task_ids) if t == tid]
                idx_t = torch.as_tensor(idx, device=device)

                # Legacy per-batch Dice (kept only for comparison).
                ensemble_dice[tid].append(
                    float(compute_dice_official(ensemble_probs[idx_t], masks[idx_t]))
                )
                for k, logits in enumerate(logits_each):
                    single_dice[k][tid].append(
                        float(compute_dice_official(logits[idx_t], masks[idx_t]))
                    )

                # Global accumulation for the official (sum-based) Dice.
                ei, et, ep = accumulate_class_stats(ensemble_probs[idx_t], masks[idx_t])
                ens_inter[tid] += ei
                ens_tt[tid] += et
                ens_pp[tid] += ep
                for k, logits in enumerate(logits_each):
                    si, st, sp = accumulate_class_stats(logits[idx_t], masks[idx_t])
                    single_inter[k][tid] += si
                    single_tt[k][tid] += st
                    single_pp[k][tid] += sp

                task_samples[tid] += len(idx)

    rows = []
    route_g = {}   # global (official) routing — exported
    route_b = {}   # legacy batch-averaged routing — comparison only
    routed_g_sum = 0.0
    legacy_g_sum = 0.0
    routed_b_sum = 0.0
    oracle_g_sum = 0.0
    ens_g_sum = 0.0

    for tid in sorted(ensemble_dice.keys()):
        # Legacy batch-averaged metric (what the router used before).
        single_b = [float(np.mean(single_dice[k][tid])) for k in range(len(models))]
        ens_b = float(np.mean(ensemble_dice[tid]))

        # Official global (sum-based) metric.
        single_g = [
            global_fg_dice(single_inter[k][tid], single_tt[k][tid], single_pp[k][tid])
            for k in range(len(models))
        ]
        ens_g = global_fg_dice(ens_inter[tid], ens_tt[tid], ens_pp[tid])

        chosen_b, chosen_dice_b = select_route(single_b, ens_b, tags, threshold)
        chosen_g, chosen_dice_g = select_route(single_g, ens_g, tags, threshold)
        oracle_g = max(single_g + [ens_g])

        # Score the legacy batch route under the global metric, so the gain from
        # re-selecting on the official metric is a fair apples-to-apples number.
        legacy_g_dice = (
            ens_g if chosen_b == ENSEMBLE_TAG else single_g[tags.index(chosen_b)]
        )

        route_g[tid] = chosen_g
        route_b[tid] = chosen_b
        routed_g_sum += chosen_dice_g
        legacy_g_sum += legacy_g_dice
        routed_b_sum += chosen_dice_b
        oracle_g_sum += oracle_g
        ens_g_sum += ens_g

        row = {"Task ID": tid, "Samples": task_samples[tid]}
        for k, tag in enumerate(tags):
            row[tag] = round(single_g[k], 5)
        row[ENSEMBLE_TAG.upper() + "_G"] = round(ens_g, 5)
        row["ROUTED_G"] = chosen_g
        row["ROUTED_G_DICE"] = round(chosen_dice_g, 5)
        row["ROUTED_B"] = chosen_b
        row["ROUTED_B_DICE_G"] = round(legacy_g_dice, 5)
        row["ORACLE_G"] = round(oracle_g, 5)
        rows.append(row)

    report = pd.DataFrame(rows)
    n = len(ensemble_dice)
    print("\n=== Per-task Dice (GLOBAL official metric; _B = legacy batch route) ===")
    print(report.to_string(index=False))

    print("\n=== Mean Dice ===")
    for k, tag in enumerate(tags):
        print(f"  {tag:40s}: {report[tag].mean():.4f}  (global)")
    print(f"  {ENSEMBLE_TAG.upper():40s}: {ens_g_sum / n:.4f}  (global)")
    print(f"  {'ROUTED_GLOBAL (exported)':40s}: {routed_g_sum / n:.4f}")
    print(f"  {'legacy batch route under GLOBAL':40s}: {legacy_g_sum / n:.4f}")
    print(f"  {'legacy batch route under BATCH':40s}: {routed_b_sum / n:.4f}")
    print(f"  {'ORACLE upper bound (global)':40s}: {oracle_g_sum / n:.4f}")
    gain = (routed_g_sum - legacy_g_sum) / n
    print(f"  -> global re-routing gain over the live route: {gain:+.4f}")

    print("\n=== Routing decision (GLOBAL, exported) ===")
    for tid in sorted(route_g.keys()):
        flag = "" if route_g[tid] == route_b[tid] else f"   [batch had picked: {route_b[tid]}]"
        print(f"  {tid}: {route_g[tid]}{flag}")

    with open(args.out_route, "w", encoding="utf-8") as f:
        json.dump(
            {
                "threshold": threshold,
                "metric": "global_fg_dice (official, sum-based)",
                "tta": bool(use_tta),
                "model_tags": tags,
                "model_weights": weights,
                "model_resolutions": sizes,
                "route": route_g,
                "route_legacy_batch": route_b,
            },
            f,
            ensure_ascii=False,
            indent=2,
        )
    print(f"\nSaved GLOBAL routing map to {args.out_route}")
    report.to_csv("validation_seg_route.csv", index=False)
    print("Saved per-task report to validation_seg_route.csv")


if __name__ == "__main__":
    main()

"""Data-centric segmentation retraining: CLAHE + ultrasound physics
augmentation + low-alpha MixUp on top of the existing geo-augmented UNet.

Motivation (from the collapse / boundary-region diagnostics):
  * The remaining segmentation errors are REGION-level (SEG_11 far FP 65.9%),
    not boundary offsets, so boundary loss is not the right tool.
  * The classification diagnosis showed the pipeline memorises the train set
    and fails on val with over-confident errors, especially on dark frames /
    device gain shifts (CLS_03 black images). Segmentation shares the same
    images.
  * This run therefore attacks the DOMAIN / GENERALISATION side instead of the
    model side (backbone/loss/ensembling, which are exhausted):

    1. CLAHE (local contrast normalisation) -- randomised during training, so
       the model becomes invariant to global gain / shading and dark frames.
    2. Ultrasound physics augmentation:
         - RandomGamma  -> gain / depth-compensation variation across devices;
         - MultiplicativeNoise -> speckle (coherent-fading), the noise actually
           present in ultrasound, more faithful than additive Gaussian.
       (Kept on top of the proven geo augmentation: flip / ShiftScaleRotate /
        elastic / brightness / blur.)
    3. Low-alpha MixUp for segmentation: mixes two images AND their masks with
       the same lambda, a well-established regulariser that reduces small-sample
       over-fitting and over-confident errors. Implemented as a lambda-weighted
       pair of the SAME DiceFocalLoss, so the original loss code is untouched.

  Validation/test stay on the original preprocessing (Normalize only, no CLAHE):
  CLAHE/gamma/speckle are train-time DOMAIN RANDOMISATION, not a fixed preprocess,
  so the model learns invariance and the eval pipeline stays identical to the
  existing ensemble members.

The output checkpoint uses the same keys as train_seg_only.py
(best_seg_model.pth with encoder_name f"{encoder}_unet"), so it can be added to
the existing verify_seg_ensemble / route evaluation directly.

Examples:
    # Recommended: EfficientNet-B4 (strongest single model) + full data-centric
    # recipe, output to a distinct folder.
    python train_seg_datacentric.py \
        --encoder efficientnet-b4 \
        --output-dir outputs/seg_datacentric_effb4

    # ResNet50 variant (cheaper; matches the r50 ensemble members).
    python train_seg_datacentric.py \
        --encoder resnet50 \
        --output-dir outputs/seg_datacentric_r50

    # Ablation: MixUp off (data augmentation only).
    python train_seg_datacentric.py --mixup-alpha 0 \
        --output-dir outputs/seg_datacentric_effb4_nomix
"""
from __future__ import annotations

import argparse
from collections import defaultdict
from pathlib import Path

import cv2
import albumentations as A
import numpy as np
import pandas as pd
import torch
from albumentations.pytorch import ToTensorV2
from torch.utils.data import DataLoader
from tqdm import tqdm
import segmentation_models_pytorch as smp

from utils import set_seed
from train_segment import (
    SegOnlyDataset,
    DiceFocalLoss,
    compute_dice_official,
    accumulate_class_stats,
    MEAN,
    STD,
)


def seg_transforms_datacentric(training: bool, geo_aug: bool = True,
                               clahe: bool = True, ultrasound: bool = True):
    """Build the data-centric training transform (eval is Normalize only).

    Args:
        training: Include training-time augmentation.
        geo_aug: Include the proven flip / ShiftScaleRotate / elastic set.
        clahe: Include randomised CLAHE (local contrast / gain invariance).
        ultrasound: Include gamma gain randomisation and multiplicative speckle.

    Returns:
        An albumentations Compose transform.
    """
    items = []
    if training:
        # Geometric augmentation (applied first; image/mask stay in sync).
        items.append(A.HorizontalFlip(p=0.5))
        if geo_aug:
            items.append(
                A.ShiftScaleRotate(
                    shift_limit=0.1,
                    scale_limit=(-0.2, 0.3),
                    rotate_limit=10,
                    border_mode=cv2.BORDER_CONSTANT,
                    fill=0,
                    fill_mask=0,
                    p=0.7,
                )
            )
        # Pixel-level / data-centric augmentation (the new contribution).
        if clahe:
            # Local contrast normalisation: robust to global gain and dark frames.
            items.append(A.CLAHE(clip_limit=(1.0, 3.0),
                                 tile_grid_size=(8, 8), p=0.5))
        if ultrasound:
            # Device gain / depth-compensation variation.
            items.append(A.RandomGamma(gamma_limit=(80, 120), p=0.4))
            items.append(A.RandomBrightnessContrast(p=0.5))
            # Multiplicative speckle (per-pixel), the coherent-fading noise of
            # ultrasound; more faithful than additive Gaussian noise.
            items.append(A.MultiplicativeNoise(
                multiplier=(0.85, 1.15), elementwise=True, p=0.3))
        else:
            # Fallback to the original conservative pixel augmentation.
            items.append(A.RandomBrightnessContrast(p=0.5))
            items.append(A.GaussNoise(p=0.2))
        items.append(A.GaussianBlur(blur_limit=(3, 5), p=0.1))
        items.append(A.ElasticTransform(alpha=20, sigma=5, p=0.2))
    # Validation/test keep the original preprocessing; the new transforms are
    # train-time randomisation only.
    items.append(A.Normalize(MEAN, STD))
    items.append(ToTensorV2())
    return A.Compose(items)


def mixup_batch(images: torch.Tensor, masks: torch.Tensor, alpha: float):
    """Mix one batch with a permutation of itself, image and mask alike.

    Args:
        images: Batch image tensor (B, C, H, W).
        masks: Batch integer label masks (B, H, W).
        alpha: Beta(alpha, alpha) parameter; small values make lambda stay near
            1, so mixing is gentle (appropriate for small-sample segmentation).

    Returns:
        Tuple (mixed_images, lam, perm) where perm indexes the partner batch.
    """
    lam = float(np.random.beta(alpha, alpha))
    perm = torch.randperm(images.size(0), device=images.device)
    mixed_images = lam * images + (1.0 - lam) * images[perm]
    return mixed_images, lam, perm


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--dataset-root", default="data")
    parser.add_argument("--output-dir", default="outputs/seg_datacentric_effb4")
    parser.add_argument("--epochs", type=int, default=50)
    parser.add_argument("--batch-size", type=int, default=8)
    parser.add_argument("--lr", type=float, default=1e-4)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--focal-weight", type=float, default=0.1)
    parser.add_argument("--bg-weight", type=float, default=0.1)
    parser.add_argument("--gamma", type=float, default=2.0)
    parser.add_argument("--unfreeze-epoch", type=int, default=11)
    parser.add_argument("--encoder", default="efficientnet-b4",
                        help="smp encoder name (efficientnet-b4 / resnet50 ...).")
    # Data-centric switches.
    parser.add_argument("--no-clahe", dest="clahe", action="store_false",
                        help="Disable CLAHE.")
    parser.add_argument("--no-ultrasound", dest="ultrasound",
                        action="store_false",
                        help="Disable gamma/speckle ultrasound augmentation.")
    parser.add_argument("--mixup-alpha", type=float, default=0.2,
                        help="Beta alpha for MixUp; 0 disables MixUp.")
    parser.add_argument("--mixup-p", type=float, default=0.5,
                        help="Per-batch probability of applying MixUp.")
    parser.add_argument("--mixup-start", type=int, default=None,
                        help="Epoch to start MixUp (default = unfreeze-epoch).")
    parser.set_defaults(clahe=True, ultrasound=True)
    args = parser.parse_args()

    if args.mixup_start is None:
        args.mixup_start = args.unfreeze_epoch

    set_seed(args.seed)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    root = Path(args.dataset_root)
    out_dir = Path(args.output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    train_set = SegOnlyDataset(
        root / "train.npz",
        transform=seg_transforms_datacentric(
            True, geo_aug=True, clahe=args.clahe, ultrasound=args.ultrasound
        ),
    )
    val_set = SegOnlyDataset(
        root / "val.npz", transform=seg_transforms_datacentric(False)
    )
    train_loader = DataLoader(
        train_set, batch_size=args.batch_size, shuffle=True,
        num_workers=4, pin_memory=True,
    )
    val_loader = DataLoader(
        val_set, batch_size=args.batch_size, shuffle=False,
        num_workers=4, pin_memory=True,
    )

    model = smp.Unet(
        encoder_name=args.encoder,
        encoder_weights="imagenet",
        in_channels=3,
        classes=train_set.num_classes,
    ).to(device)

    optimizer = torch.optim.AdamW(
        [
            {"params": model.encoder.parameters(), "lr": args.lr},
            {"params": model.decoder.parameters(), "lr": args.lr * 10},
        ]
    )
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(
        optimizer, T_max=args.epochs, eta_min=1e-6
    )
    criterion = DiceFocalLoss(
        num_classes=train_set.num_classes,
        focal_weight=args.focal_weight,
        bg_weight=args.bg_weight,
        gamma=args.gamma,
    ).to(device)

    for p in model.encoder.parameters():
        p.requires_grad = False

    nc = train_set.num_classes
    best_dice = 0.0
    loss_log_rows = []
    best_per_class_rows = None

    print(
        f"[Config] encoder={args.encoder} seed={args.seed} epochs={args.epochs} "
        f"clahe={args.clahe} ultrasound={args.ultrasound} "
        f"mixup_alpha={args.mixup_alpha} mixup_p={args.mixup_p} "
        f"mixup_start={args.mixup_start}"
    )

    for epoch in range(1, args.epochs + 1):
        if epoch == args.unfreeze_epoch:
            for p in model.encoder.parameters():
                p.requires_grad = True
            print("Unfroze encoder for fine-tuning")

        model.train()
        train_loss = 0.0
        train_dice = 0.0
        train_focal_raw = 0.0
        train_focal_w = 0.0
        n_mix = 0
        for images, masks, _ in tqdm(
            train_loader,
            desc=f"DataCentric Epoch {epoch}/{args.epochs} [Train]",
        ):
            images = images.to(device)
            masks = masks.to(device)

            do_mix = (
                args.mixup_alpha > 0
                and epoch >= args.mixup_start
                and np.random.rand() < args.mixup_p
            )
            if do_mix:
                images, lam, perm = mixup_batch(images, masks, args.mixup_alpha)
                logits = model(images)
                loss_a, parts_a = criterion.forward_parts(logits, masks)
                loss_b, _ = criterion.forward_parts(logits, masks[perm])
                loss = lam * loss_a + (1.0 - lam) * loss_b
                parts = parts_a
                n_mix += 1
            else:
                logits = model(images)
                loss, parts = criterion.forward_parts(logits, masks)

            optimizer.zero_grad()
            loss.backward()
            optimizer.step()

            nb = len(images)
            train_loss += loss.item() * nb
            train_dice += parts["dice_loss"].item() * nb
            train_focal_raw += parts["focal_loss_raw"].item() * nb
            train_focal_w += parts["focal_weighted"].item() * nb
        train_loss /= len(train_set)
        train_dice /= len(train_set)
        train_focal_raw /= len(train_set)
        train_focal_w /= len(train_set)

        # Validation (identical to train_seg_only.py: no augmentation, no MixUp).
        model.eval()
        task_dice = defaultdict(list)
        task_samples = defaultdict(int)
        acc_inter = defaultdict(lambda: np.zeros(nc, dtype=np.float64))
        acc_true = defaultdict(lambda: np.zeros(nc, dtype=np.float64))
        acc_pred = defaultdict(lambda: np.zeros(nc, dtype=np.float64))
        with torch.no_grad():
            for images, masks, task_ids in val_loader:
                images = images.to(device)
                masks = masks.to(device)
                logits = model(images)

                for tid in set(task_ids):
                    tid_mask = [i for i, t in enumerate(task_ids) if t == tid]
                    tid_logits = logits[tid_mask]
                    tid_masks = masks[tid_mask]
                    dice_val = compute_dice_official(tid_logits, tid_masks)
                    task_dice[tid].append(dice_val)
                    task_samples[tid] += len(tid_mask)
                    _inter, _tt, _tp = accumulate_class_stats(tid_logits, tid_masks)
                    acc_inter[tid] += _inter
                    acc_true[tid] += _tt
                    acc_pred[tid] += _tp

        rows = []
        for tid in sorted(task_dice.keys()):
            rows.append({
                "Task ID": tid,
                "Task Name": "segmentation",
                "Samples": task_samples[tid],
                "Dice": float(np.mean(task_dice[tid])),
            })
        report = pd.DataFrame(rows)
        mean_dice = report["Dice"].mean()

        print(f"\n--- Epoch {epoch} Segmentation Validation Report ---")
        print(report.to_string(index=False))
        print(f"Mean Dice (batch average, model selection): {mean_dice:.4f}")
        print(f"[Train] mixed batches this epoch: {n_mix}")

        frac = train_focal_w / max(train_loss, 1e-8)
        print(f"[Train loss] total={train_loss:.4f} | dice={train_dice:.4f} "
              f"|| focal(weighted)={train_focal_w:.4f} ({frac * 100:.1f}%)")

        per_class_rows = []
        for tid in sorted(task_dice.keys()):
            inter, tt, tp = acc_inter[tid], acc_true[tid], acc_pred[tid]
            fg_global = (2.0 * inter[1:].sum() + 1e-6) / (
                tt[1:].sum() + tp[1:].sum() + 1e-6
            )
            cells = []
            for c in range(1, nc):
                if tt[c] + tp[c] <= 0:
                    continue
                d = (2.0 * inter[c] + 1e-6) / (tt[c] + tp[c] + 1e-6)
                if tt[c] <= 0:
                    cells.append(f"c{c}:FP")
                    note, dice_cell = "absent_in_gt", np.nan
                else:
                    cells.append(f"c{c}={d:.3f}")
                    note, dice_cell = "", float(d)
                per_class_rows.append({
                    "Task ID": tid, "Samples": task_samples[tid], "class": c,
                    "gt_pixels": int(tt[c]), "pred_pixels": int(tp[c]),
                    "dice": dice_cell, "fg_global_dice": float(fg_global),
                    "note": note,
                })
            print(f"  {tid}: fg_global={fg_global:.4f} | " + " ".join(cells))

        log_row = {
            "epoch": epoch, "train_total": train_loss,
            "train_dice": train_dice, "train_focal_raw": train_focal_raw,
            "train_focal_weighted": train_focal_w, "focal_frac": frac,
            "val_mean_dice": mean_dice, "mixed_batches": n_mix,
        }
        for r in rows:
            log_row[r["Task ID"]] = r["Dice"]
        loss_log_rows.append(log_row)
        pd.DataFrame(loss_log_rows).to_csv(out_dir / "loss_log.csv", index=False)

        if mean_dice > best_dice:
            best_dice = mean_dice
            best_per_class_rows = per_class_rows
            torch.save(
                {
                    "model_state_dict": model.state_dict(),
                    "num_classes": train_set.num_classes,
                    "best_dice": best_dice,
                    "encoder_name": f"{args.encoder}_unet",
                    "encoder_backbone": args.encoder,
                    "loss_cfg": {
                        "focal_weight": args.focal_weight,
                        "bg_weight": args.bg_weight,
                        "gamma": args.gamma,
                        "geo_aug": True,
                        "aug": "datacentric",
                        "clahe": args.clahe,
                        "ultrasound": args.ultrasound,
                        "mixup_alpha": args.mixup_alpha,
                        "mixup_p": args.mixup_p,
                    },
                },
                out_dir / "best_seg_model.pth",
            )
            report.to_csv(out_dir / "validation_seg_best.csv", index=False)
            pd.DataFrame(best_per_class_rows).to_csv(
                out_dir / "validation_seg_per_class_best.csv", index=False
            )
            print(f"Saved best seg model (mean dice={best_dice:.4f})")

        scheduler.step()

    print(f"Training done. Best mean Dice: {best_dice:.4f}")
    print("Next: add this folder to verify_seg_ensemble and compare per-task / "
          "global Dice against the existing ensemble before any submission.")


if __name__ == "__main__":
    main()

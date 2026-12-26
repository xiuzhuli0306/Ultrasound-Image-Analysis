"""Train a segmentation-only model with ResNet50 and UNet.

The instructor's data loading and loss conventions are fully reused.

The loss combines Dice and per-pixel Focal cross entropy. The background
class is down-weighted and the focal term focuses on hard pixels, which
balances small-target tasks (SEG_08/11) and tasks with large foreground
regions (SEG_01/12). With gamma=0 the loss reduces to Dice plus
foreground-weighted cross entropy.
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
import torch.nn as nn
import torch.nn.functional as F
from albumentations.pytorch import ToTensorV2
from torch.utils.data import DataLoader, Dataset
from tqdm import tqdm

# Reuse the instructor's modules directly so that the data loading and metric
# conventions stay identical to the shared pipeline.
from dataset import _load_arrays, read_task_configurations
from utils import set_seed
import segmentation_models_pytorch as smp

# ImageNet statistics, consistent with the pre-trained encoder.
MEAN = (0.485, 0.456, 0.406)
STD = (0.229, 0.224, 0.225)


class SegOnlyDataset(Dataset):
    """Dataset that loads only the samples belonging to segmentation tasks."""

    def __init__(self, npz_path: Path, transform=None):
        """Build the segmentation-only sample index.

        Args:
            npz_path: Path to the source .npz file (train or val).
            transform: Albumentations transform applied to image and mask.
        """
        arrays = _load_arrays(npz_path, require_gt=True)
        task_configs = read_task_configurations(npz_path)

        # Collect the segmentation task ids and their class counts.
        seg_task_ids = set()
        self.task_id_to_num_classes = {}
        for c in task_configs:
            if c["task_name"] == "segmentation":
                seg_task_ids.add(c["task_id"])
                self.task_id_to_num_classes[c["task_id"]] = c["num_classes"]

        index_to_task_id = [c["task_id"] for c in task_configs]
        task_indices = arrays["task_indices"]
        seg_mask = np.array(
            [index_to_task_id[int(idx)] in seg_task_ids for idx in task_indices]
        )

        # Keep only the rows that belong to segmentation tasks.
        self.images = arrays["images"][seg_mask]
        self.seg_targets = arrays["segmentation_targets"]
        self.label_indices = arrays["label_indices"][seg_mask]

        sample_task_ids_list = [
            index_to_task_id[int(idx)] for idx in task_indices
        ]
        self.sample_task_ids = list(np.array(sample_task_ids_list)[seg_mask])
        self.transform = transform

        # The output head is fixed to the largest class count in the data.
        self.num_classes = max(self.task_id_to_num_classes.values())

    def __len__(self):
        """Return the number of segmentation samples."""
        return len(self.images)

    def __getitem__(self, idx):
        """Return one image and its integer label mask.

        Args:
            idx: Sample index.

        Returns:
            Tuple (image, mask, task_id).
        """
        image = self.images[idx]
        task_id = self.sample_task_ids[idx]
        label_idx = int(self.label_indices[idx])
        mask = self.seg_targets[label_idx].astype(np.float32)

        if self.transform is not None:
            transformed = self.transform(image=image, mask=mask)
            image, mask = transformed["image"], transformed["mask"]

        mask = torch.as_tensor(mask, dtype=torch.long)
        return image, mask, task_id


class DiceFocalLoss(nn.Module):
    """Hybrid Dice and Focal loss, interface-compatible with the original loss.

    The Dice term is identical to the instructor's DiceLoss and supervises
    the global foreground region. The Focal term is computed per pixel. The
    background class has a base weight of bg_weight while foreground classes
    use 1.0, then each pixel is multiplied by the (1-p_t)^gamma focusing
    factor. Easy background pixels (high p_t) are automatically pushed close
    to zero so they do not overwhelm small foreground targets, while hard
    boundary pixels (low p_t) keep their full gradient so large-foreground
    tasks are not damaged either. With gamma=0 the loss reduces to Dice plus
    foreground-weighted cross entropy for direct comparison.
    """

    def __init__(
        self,
        num_classes: int,
        focal_weight: float = 0.1,
        bg_weight: float = 0.1,
        gamma: float = 2.0,
    ):
        """Initialize the class weight buffer and focal parameters.

        Args:
            num_classes: Number of segmentation classes including background.
            focal_weight: Scalar weight applied to the Focal term.
            bg_weight: Base cross-entropy weight for the background class.
            gamma: Focal focusing exponent.
        """
        super().__init__()
        self.focal_weight = focal_weight
        self.gamma = gamma

        class_weights = torch.ones(num_classes, dtype=torch.float32)
        class_weights[0] = bg_weight
        self.register_buffer("class_weights", class_weights)

    def forward_parts(self, logits: torch.Tensor, targets: torch.Tensor):
        """Return the total loss together with its diagnostic components.

        Args:
            logits: Raw model logits of shape (B, C, H, W).
            targets: Integer label masks of shape (B, H, W).

        Returns:
            Tuple (total, parts) where parts contains the Dice scalar, the
            unweighted Focal cross entropy, the weighted Focal term that
            actually enters backpropagation, and the per-class soft Dice
            values over the foreground classes.
        """
        # Soft Dice, kept identical to the instructor's DiceLoss.
        classes = logits.shape[1]
        probabilities = torch.softmax(logits, dim=1)
        one_hot = (
            F.one_hot(targets.long(), classes)
            .permute(0, 3, 1, 2)
            .float()
        )

        intersection = (
            probabilities[:, 1:] * one_hot[:, 1:]
        ).sum((0, 2, 3))
        denominator = (
            probabilities[:, 1:].sum((0, 2, 3))
            + one_hot[:, 1:].sum((0, 2, 3))
        )
        dice_per_class = (2.0 * intersection + 1e-6) / (denominator + 1e-6)
        dice_loss = 1.0 - dice_per_class.mean()

        # Per-pixel Focal cross entropy. With gamma=0 this is equivalent to
        # foreground-weighted cross entropy.
        targets_long = targets.long()
        ce = F.cross_entropy(
            logits, targets_long, reduction="none"
        )  # (B, H, W)
        p_t = (
            probabilities.gather(1, targets_long.unsqueeze(1)).squeeze(1)
        )  # Probability assigned to the true class at each pixel.
        alpha = self.class_weights[targets_long]  # bg_weight for background,
        # 1.0 for foreground.
        focal_term = alpha * (
            (1.0 - p_t)
            .clamp(min=0.0, max=1.0)
            .pow(self.gamma)
        )
        focal_loss = (focal_term * ce).mean()

        total = dice_loss + self.focal_weight * focal_loss
        parts = {
            "dice_loss": dice_loss.detach(),
            "focal_loss_raw": focal_loss.detach(),
            "focal_weighted": (
                self.focal_weight * focal_loss
            ).detach(),
            "dice_per_class": dice_per_class.detach(),
        }
        return total, parts

    def forward(self, logits: torch.Tensor, targets: torch.Tensor) -> torch.Tensor:
        """Return the scalar hybrid loss."""
        total, _ = self.forward_parts(logits, targets)
        return total


def compute_dice_official(logits, masks):
    """Compute foreground Dice under the instructor's exact convention.

    The background class is skipped and the statistic is computed over the
    global foreground pixels.

    Args:
        logits: Raw model logits of shape (B, C, H, W).
        masks: Integer ground-truth masks of shape (B, H, W).

    Returns:
        The foreground Dice coefficient as a float.
    """
    predictions = logits.argmax(dim=1)
    class_count = logits.shape[1]

    # Skip the background class (index 0).
    true_oh = F.one_hot(masks.long(), class_count)[..., 1:]
    pred_oh = F.one_hot(predictions.long(), class_count)[..., 1:]

    denominator = true_oh.sum() + pred_oh.sum()
    dice = (2 * (true_oh * pred_oh).sum() + 1e-6) / (denominator + 1e-6)
    return float(dice)


def accumulate_class_stats(logits, masks):
    """Accumulate per-class intersection and pixel counts over one batch.

    Like compute_dice_official this uses hard (argmax) predictions, but the
    statistics are split by class so they can be aggregated across every
    sample of a task. The result is a strict global DSC rather than an
    average of batch-level values.

    Args:
        logits: Raw model logits of shape (B, C, H, W).
        masks: Integer ground-truth masks of shape (B, H, W).

    Returns:
        Tuple (intersection, true_pixels, pred_pixels), each a numpy array
        of length C.
    """
    C = logits.shape[1]
    preds = logits.argmax(dim=1)

    true_oh = (
        F.one_hot(masks.long(), C).permute(0, 3, 1, 2).float()
    )
    pred_oh = (
        F.one_hot(preds.long(), C).permute(0, 3, 1, 2).float()
    )

    inter = (true_oh * pred_oh).sum((0, 2, 3)).cpu().numpy()
    tot_t = true_oh.sum((0, 2, 3)).cpu().numpy()
    tot_p = pred_oh.sum((0, 2, 3)).cpu().numpy()
    return inter, tot_t, tot_p


def seg_transforms(training: bool, geo_aug: bool = False, img_size: int = 256):
    """Build the image and mask transforms.

    Args:
        training: Include training-time augmentations.
        geo_aug: Include shift, scale and rotate augmentation.
        img_size: Square resolution applied to image and mask.

    Returns:
        An albumentations Compose transform.
    """
    items = []
    if training:
        # Geometric augmentation is applied before pixel-level transforms.
        items += [A.HorizontalFlip(p=0.5)]
        if geo_aug:
            # EDA showed that foreground coverage varies sharply from 0.6%
            # to 41%/72% across SEG_11/10 and that positions are scattered
            # in SEG_01/11/12. The original augmentation only had flip and
            # conservative elastic deformation, so it lacked scale and
            # translation diversity. Out-of-bounds pixels are filled with 0
            # for both image and mask: black borders are natural for dark
            # ultrasound backgrounds, and mask fill 0 is background rather
            # than fabricated foreground. In albumentations 2.x the fill
            # arguments are fill/fill_mask; the older value/mask_value are
            # ignored, but both default to 0 so the behavior is equivalent.
            items += [
                A.ShiftScaleRotate(
                    shift_limit=0.1,
                    scale_limit=(-0.2, 0.3),
                    rotate_limit=10,
                    border_mode=cv2.BORDER_CONSTANT,
                    fill=0,
                    fill_mask=0,
                    p=0.7,
                ),
            ]
        items += [
            A.RandomBrightnessContrast(p=0.5),
            A.GaussNoise(p=0.2),
            A.GaussianBlur(blur_limit=(3, 5), p=0.1),
            # Conservative elastic deformation mimics tissue deformation
            # caused by light probe pressure.
            A.ElasticTransform(
                alpha=20,
                sigma=5,
                p=0.2,
            ),
        ]
    items += [A.Resize(height=img_size, width=img_size)]
    items += [A.Normalize(MEAN, STD), ToTensorV2()]
    return A.Compose(items)


def main():
    """Run the segmentation-only training and validation loop."""
    parser = argparse.ArgumentParser()
    parser.add_argument("--dataset-root", default="data")
    parser.add_argument("--output-dir", default="outputs")
    parser.add_argument("--epochs", type=int, default=50)
    parser.add_argument("--batch-size", type=int, default=8)
    parser.add_argument("--lr", type=float, default=1e-4)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--focal-weight", type=float, default=0.1)
    parser.add_argument("--bg-weight", type=float, default=0.1)
    parser.add_argument("--gamma", type=float, default=2.0)
    parser.add_argument(
        "--geo-aug",
        action="store_true",
        help="Enable shift/scale/rotate augmentation for scale and position "
             "variation in SEG_11/10/01/12.",
    )
    parser.add_argument("--unfreeze-epoch", type=int, default=11)
    parser.add_argument(
        "--encoder",
        default="resnet50",
        help="smp encoder name (resnet50 / efficientnet-b4 / resnet101 ...).",
    )
    parser.add_argument(
        "--img-size",
        type=int,
        default=256,
        help="Square training resolution for image and mask.",
    )
    args = parser.parse_args()

    set_seed(args.seed)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    root = Path(args.dataset_root)
    out_dir = Path(args.output_dir)
    out_dir.mkdir(exist_ok=True)

    # Load the train and val sets with their respective transforms.
    train_set = SegOnlyDataset(
        root / "train.npz",
        transform=seg_transforms(
            True, geo_aug=args.geo_aug, img_size=args.img_size
        ),
    )
    val_set = SegOnlyDataset(
        root / "val.npz",
        transform=seg_transforms(False, img_size=args.img_size),
    )

    train_loader = DataLoader(
        train_set,
        batch_size=args.batch_size,
        shuffle=True,
        num_workers=4,
        pin_memory=True,
    )
    val_loader = DataLoader(
        val_set,
        batch_size=args.batch_size,
        shuffle=False,
        num_workers=4,
        pin_memory=True,
    )

    # Build UNet with the selected encoder. The default is resnet50, but a
    # stronger encoder such as efficientnet-b4 can be selected.
    model = smp.Unet(
        encoder_name=args.encoder,
        encoder_weights="imagenet",
        in_channels=3,
        classes=train_set.num_classes,
        # decoder_attention_type="scse",  # Kept commented due to historical
        # smp version compatibility issues.
    ).to(device)

    # Match the instructor's optimization strategy: a small learning rate for
    # the encoder and a larger one for the decoder.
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

    # Freeze the encoder for the first few epochs so the decoder is trained
    # first; the full model is fine-tuned after the unfreeze epoch.
    for p in model.encoder.parameters():
        p.requires_grad = False

    best_dice = 0.0
    loss_log_rows = []
    best_per_class_rows = None

    for epoch in range(1, args.epochs + 1):
        if epoch == args.unfreeze_epoch:
            for p in model.encoder.parameters():
                p.requires_grad = True
            print("Unfroze encoder for fine-tuning")

        # Training.
        model.train()
        train_loss = 0.0
        train_dice = 0.0
        train_focal_raw = 0.0
        train_focal_w = 0.0
        for images, masks, _ in tqdm(
            train_loader,
            desc=f"Segment Epoch {epoch}/{args.epochs} [Train]",
        ):
            images = images.to(device)
            masks = masks.to(device)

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

        # Validation.
        model.eval()
        task_dice = defaultdict(list)
        task_samples = defaultdict(int)
        nc = train_set.num_classes
        acc_inter = defaultdict(
            lambda: np.zeros(nc, dtype=np.float64)
        )
        acc_true = defaultdict(
            lambda: np.zeros(nc, dtype=np.float64)
        )
        acc_pred = defaultdict(
            lambda: np.zeros(nc, dtype=np.float64)
        )
        with torch.no_grad():
            for images, masks, task_ids in val_loader:
                images = images.to(device)
                masks = masks.to(device)
                logits = model(images)

                for tid in set(task_ids):
                    tid_mask = [
                        i for i, t in enumerate(task_ids) if t == tid
                    ]
                    tid_logits = logits[tid_mask]
                    tid_masks = masks[tid_mask]

                    dice_val = compute_dice_official(
                        tid_logits, tid_masks
                    )
                    task_dice[tid].append(dice_val)
                    task_samples[tid] += len(tid_mask)

                    _inter, _tt, _tp = accumulate_class_stats(
                        tid_logits, tid_masks
                    )
                    acc_inter[tid] += _inter
                    acc_true[tid] += _tt
                    acc_pred[tid] += _tp

        # Build the per-task report.
        rows = []
        for tid in sorted(task_dice.keys()):
            rows.append(
                {
                    "Task ID": tid,
                    "Task Name": "segmentation",
                    "Samples": task_samples[tid],
                    "Dice": float(np.mean(task_dice[tid])),
                }
            )
        report = pd.DataFrame(rows)
        mean_dice = report["Dice"].mean()

        print(f"\n--- Epoch {epoch} Segmentation Validation Report ---")
        print(report.to_string(index=False))
        print(
            f"Mean Dice (batch-averaged, used for model selection and "
            f"historical comparison): {mean_dice:.4f}"
        )

        # Loss decomposition shows the real contribution of Dice and Focal
        # rather than relying on the 0.1 coefficient alone.
        frac = train_focal_w / max(train_loss, 1e-8)
        print(
            f"[Train loss] total={train_loss:.4f} | dice={train_dice:.4f} "
            f"|| focal(raw, unweighted)={train_focal_raw:.4f} "
            f"x focal_weight={args.focal_weight} -> weighted={train_focal_w:.4f} "
            f"({frac * 100:.1f}% of total loss)"
        )

        # Strict global per-task foreground Dice and per-class Dice.
        per_class_rows = []
        print(
            "[Per-class global Dice on val] (FP means predicted but absent "
            "in GT)"
        )
        for tid in sorted(task_dice.keys()):
            inter, tt, tp = (
                acc_inter[tid], acc_true[tid], acc_pred[tid]
            )
            fg_global = (
                2.0 * inter[1:].sum() + 1e-6
            ) / (
                tt[1:].sum() + tp[1:].sum() + 1e-6
            )
            cells = []
            for c in range(1, nc):
                if tt[c] + tp[c] <= 0:
                    # Neither GT nor predictions contain this class.
                    continue
                d = (2.0 * inter[c] + 1e-6) / (
                    tt[c] + tp[c] + 1e-6
                )
                if tt[c] <= 0:
                    cells.append(f"c{c}:FP")
                    note, dice_cell = "absent_in_gt", np.nan
                else:
                    cells.append(f"c{c}={d:.3f}")
                    note, dice_cell = "", float(d)
                per_class_rows.append(
                    {
                        "Task ID": tid,
                        "Samples": task_samples[tid],
                        "class": c,
                        "gt_pixels": int(tt[c]),
                        "pred_pixels": int(tp[c]),
                        "dice": dice_cell,
                        "fg_global_dice": float(fg_global),
                        "note": note,
                    }
                )
            print(
                f"  {tid}: fg_global={fg_global:.4f} | "
                + " ".join(cells)
            )

        # Per-epoch loss log (training components plus per-task Dice).
        log_row = {
            "epoch": epoch,
            "train_total": train_loss,
            "train_dice": train_dice,
            "train_focal_raw": train_focal_raw,
            "train_focal_weighted": train_focal_w,
            "focal_frac": frac,
            "val_mean_dice": mean_dice,
        }
        for r in rows:
            log_row[r["Task ID"]] = r["Dice"]
        loss_log_rows.append(log_row)
        pd.DataFrame(loss_log_rows).to_csv(
            out_dir / "loss_log.csv", index=False
        )

        # Persist the checkpoint and CSVs only when a new best Dice is reached.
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
                        "geo_aug": args.geo_aug,
                        "img_size": args.img_size,
                    },
                },
                out_dir / "best_seg_model.pth",
            )
            report.to_csv(
                out_dir / "validation_seg_best.csv", index=False
            )
            pd.DataFrame(best_per_class_rows).to_csv(
                out_dir / "validation_seg_per_class_best.csv",
                index=False,
            )
            print(f"Saved best seg model (mean dice={best_dice:.4f})")

        scheduler.step()

    print(f"Training done. Best mean Dice: {best_dice:.4f}")


if __name__ == "__main__":
    main()

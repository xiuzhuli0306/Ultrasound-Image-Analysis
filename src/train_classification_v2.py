"""Classification v2: GAP+GMP pooling and/or higher input resolution.

Implements the two teacher-suggested, single-variable changes on top of the
original ConvNeXt-Tiny classifier (kept identical otherwise: original weak
augmentation, plain CrossEntropy, full fine-tuning, same LR schedule):

  Direction 1 -- concatenate Global Average Pooling and Global Max Pooling.
    GAP keeps global statistics; GMP emphasises the strongest local responses,
    which the pure GAP baseline averages away (suspected for CLS_03/CLS_05).
    The feature dimension becomes 768 (GAP) + 768 (GMP) = 1536, so every head
    becomes nn.Linear(1536, n_cls).

  Direction 2 -- raise the input resolution from 256 to 320 (the original image
    is 256x256; up-sampling adds no new information, but it changes the effective
    sampling grid of the feature extractor and may help fine-grained detail).
    Predictions are still produced on the 256 grid at test time.

Each direction is a controlled single-variable run (the rest of the recipe is
unchanged). They can also be combined (gapgmp + 320).

Examples
--------
    # Direction 1: GAP+GMP at 256 (only pooling changes).
    python train_classification_v2.py \
        --output-dir outputs/convnext_cls_gapgmp256_s42 \
        --pooling gapgmp --input-size 256 --seed 42

    # Direction 2: GAP at 320 (only resolution changes).
    python train_classification_v2.py \
        --output-dir outputs/convnext_cls_gap320_s42 \
        --pooling gap --input-size 320 --seed 42

    # Combined.
    python train_classification_v2.py \
        --output-dir outputs/convnext_cls_gapgmp320_s42 \
        --pooling gapgmp --input-size 320 --seed 42
"""
from __future__ import annotations

import argparse
from collections import defaultdict
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import DataLoader
from torchvision.models import convnext_tiny, ConvNeXt_Tiny_Weights
from tqdm import tqdm
import albumentations as A
from albumentations.pytorch import ToTensorV2
from sklearn.metrics import f1_score

from utils import set_seed
from train_classification_balanced import ClsOnlyDataset

MEAN = (0.485, 0.456, 0.406)
STD = (0.229, 0.224, 0.225)


def cls_transforms_v2(training: bool, input_size: int):
    """Build the original weak augmentation, with an explicit Resize.

    The augmentation set matches the original training script exactly
    (horizontal flip + brightness/contrast + noise + blur); no strong geometric
    or intensity augmentation is added. Resize guarantees the network receives
    the requested square input (256 reproduces the original resolution).
    """
    items = []
    if training:
        items += [
            A.HorizontalFlip(p=0.5),
            A.RandomBrightnessContrast(p=0.5),
            A.GaussNoise(p=0.2),
            A.GaussianBlur(blur_limit=(3, 5), p=0.1),
        ]
    items += [
        A.Resize(input_size, input_size),
        A.Normalize(MEAN, STD),
        ToTensorV2(),
    ]
    return A.Compose(items)


class MultiHeadClsModelV2(nn.Module):
    """ConvNeXt-Tiny with per-task heads and selectable GAP / GAP+GMP pooling.

    The classifier is Identity so both pooling branches are taken from the
    final feature map (768 channels). Parameter-less dropout (disabled by
    default) keeps the checkpoint keys backward compatible with the baseline.
    """

    def __init__(self, task_id_to_num_classes: dict,
                 pooling: str = "gapgmp", dropout: float = 0.0):
        super().__init__()
        if pooling not in ("gap", "gapgmp"):
            raise ValueError(f"Unknown pooling: {pooling}")
        self.pooling = pooling
        self.backbone = convnext_tiny(weights=ConvNeXt_Tiny_Weights.DEFAULT)
        self.backbone.classifier = nn.Identity()
        self.head_dropout = nn.Dropout(dropout)
        feat_dim = 1536 if pooling == "gapgmp" else 768
        self.feat_dim = feat_dim
        self.heads = nn.ModuleDict()
        for tid, n_cls in task_id_to_num_classes.items():
            self.heads[tid] = nn.Linear(feat_dim, n_cls)

    def extract_features(self, images):
        """Return the pooled feature vector (GAP or GAP concatenated with GMP)."""
        x = self.backbone.features(images)
        gap = self.backbone.avgpool(x).flatten(1)
        if self.pooling == "gapgmp":
            gmp = F.adaptive_max_pool2d(x, output_size=1).flatten(1)
            return torch.cat([gap, gmp], dim=1)
        return gap

    def forward(self, images, task_id):
        """Return per-task logits after the pooling head."""
        feat = self.extract_features(images)
        feat = self.head_dropout(feat)
        return self.heads[task_id](feat)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--dataset-root", default="data")
    parser.add_argument("--output-dir", default="outputs")
    parser.add_argument("--epochs", type=int, default=50)
    parser.add_argument("--batch-size", type=int, default=32)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument(
        "--pooling", choices=["gap", "gapgmp"], default="gapgmp",
        help="gap: baseline average pooling; gapgmp: concatenate GAP and GMP (1536-D).",
    )
    parser.add_argument(
        "--input-size", type=int, default=256,
        help="Square input resolution (256 baseline, 320 higher resolution).",
    )
    parser.add_argument("--backbone-lr", type=float, default=1e-4)
    parser.add_argument("--head-lr", type=float, default=1e-3)
    parser.add_argument("--weight-decay", type=float, default=0.0)
    parser.add_argument("--dropout", type=float, default=0.0)
    parser.add_argument("--label-smoothing", type=float, default=0.0)
    args = parser.parse_args()

    set_seed(args.seed)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    root = Path(args.dataset_root)
    out_dir = Path(args.output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    train_set = ClsOnlyDataset(
        root / "train.npz",
        transform=cls_transforms_v2(True, args.input_size),
    )
    val_set = ClsOnlyDataset(
        root / "val.npz",
        transform=cls_transforms_v2(False, args.input_size),
    )
    train_loader = DataLoader(
        train_set, batch_size=args.batch_size, shuffle=True,
        num_workers=4, pin_memory=True,
    )
    val_loader = DataLoader(
        val_set, batch_size=args.batch_size, shuffle=False,
        num_workers=4, pin_memory=True,
    )

    model = MultiHeadClsModelV2(
        train_set.task_id_to_num_classes,
        pooling=args.pooling, dropout=args.dropout,
    ).to(device)

    optimizer = torch.optim.AdamW(
        [
            {"params": model.backbone.parameters(), "lr": args.backbone_lr},
            {"params": list(model.heads.parameters()), "lr": args.head_lr},
        ],
        weight_decay=args.weight_decay,
    )
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(
        optimizer, T_max=args.epochs, eta_min=1e-6
    )
    criterion = nn.CrossEntropyLoss(label_smoothing=args.label_smoothing)

    print(
        f"[Config] pooling={args.pooling} feat_dim={model.feat_dim} "
        f"input_size={args.input_size} backbone_lr={args.backbone_lr} "
        f"head_lr={args.head_lr} wd={args.weight_decay} dropout={args.dropout} "
        f"seed={args.seed}"
    )

    best_f1 = 0.0
    for epoch in range(1, args.epochs + 1):
        model.train()
        train_loss = 0.0
        n_samples = 0
        for images, labels, task_ids in tqdm(
            train_loader,
            desc=f"Cls-v2 Epoch {epoch}/{args.epochs} [Train]",
        ):
            images = images.to(device)
            labels = labels.to(device)
            optimizer.zero_grad()
            batch_loss = 0.0
            for tid in set(task_ids):
                tid_mask = [i for i, t in enumerate(task_ids) if t == tid]
                tid_imgs = images[tid_mask]
                tid_labels = labels[tid_mask]
                tid_logits = model(tid_imgs, tid)
                loss = criterion(tid_logits, tid_labels)
                loss.backward()
                batch_loss += loss.item() * len(tid_mask)
            optimizer.step()
            train_loss += batch_loss
            n_samples += len(images)
        train_loss /= n_samples

        model.eval()
        task_preds = defaultdict(list)
        task_gts = defaultdict(list)
        with torch.no_grad():
            for images, labels, task_ids in val_loader:
                images = images.to(device)
                for tid in set(task_ids):
                    tid_mask = [i for i, t in enumerate(task_ids) if t == tid]
                    tid_imgs = images[tid_mask]
                    # Flip TTA: average softmax probabilities of the image and its
                    # horizontal flip before argmax.
                    logits1 = model(tid_imgs, tid)
                    logits2 = model(torch.flip(tid_imgs, dims=[3]), tid)
                    avg_probs = (
                        torch.softmax(logits1, dim=1)
                        + torch.softmax(logits2, dim=1)
                    ) / 2
                    preds = avg_probs.argmax(dim=1).cpu().numpy()
                    for p, g in zip(preds, labels[tid_mask].numpy()):
                        task_preds[tid].append(p)
                        task_gts[tid].append(g)

        rows = []
        for tid in sorted(task_preds.keys()):
            preds = np.array(task_preds[tid])
            gts = np.array(task_gts[tid])
            acc = (preds == gts).mean()
            f1 = f1_score(
                gts, preds, average="macro",
                labels=list(range(train_set.task_id_to_num_classes[tid])),
            )
            rows.append({
                "Task ID": tid,
                "Task Name": "classification",
                "Samples": len(gts),
                "Accuracy": float(acc),
                "F1-Score": float(f1),
            })
        report = pd.DataFrame(rows)
        mean_f1 = report["F1-Score"].mean()

        print(f"\n--- Epoch {epoch} Classification Validation Report ---")
        print(report.to_string(index=False))
        print(f"Mean Macro F1 across all cls tasks: {mean_f1:.4f} "
              f"(train loss={train_loss:.4f})")

        if mean_f1 > best_f1:
            best_f1 = mean_f1
            torch.save({
                "model_state_dict": model.state_dict(),
                "task_id_to_num_classes": train_set.task_id_to_num_classes,
                "best_f1": best_f1,
                "encoder_name": "convnext_tiny",
                "pooling": args.pooling,
                "input_size": args.input_size,
                "feat_dim": model.feat_dim,
                "seed": args.seed,
            }, out_dir / "best_cls_convnext_model.pth")
            report.to_csv(
                out_dir / "validation_cls_convnext_best.csv", index=False
            )
            print(f"Saved best cls ConvNeXt model (mean F1={best_f1:.4f})")

        scheduler.step()

    print(f"Training done. Best mean Macro F1: {best_f1:.4f}")


if __name__ == "__main__":
    main()

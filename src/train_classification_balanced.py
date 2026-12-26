"""Classification training with class-balanced sampling for macro F1.

Independent variant of train_classification.py (ConvNeXt-Tiny + per-task heads).
It does NOT modify the original training script or the existing 64.20 checkpoint.

Target diagnosis:
  * CLS_03 (8 classes, imbalance 21, rarest class 3 samples) and CLS_05
    (8 classes, imbalance 15.5, rarest class 2 samples) dominate the error.
  * Plain CE lets the model ignore rare classes, which kills macro F1.

Main changes over the original:
  1. WeightedRandomSampler with intra-task inverse-frequency weights, so every
     class within a task is sampled at an (approximately) equal rate.
     - sampler=balanced: w = n_task / n_(task,class) (full intra-task balance).
     - sampler=sqrt:     w = sqrt(n_task / n_(task,class)) (milder, less
       over-fitting risk when a class has only 2-3 samples).
     - sampler=none:     plain shuffle (the original behaviour).
  2. Label-smoothing CE (default 0.05) to reduce over-confidence on tiny classes.
  3. Light geometric augmentation (shift/scale/rotate + gamma) on top of the
     original brightness/noise/blur/flip, giving over-sampled rare samples
     different views every epoch.
  4. Optional backbone warm-up (freeze backbone for the first epochs so the
     heads stabilise before full fine-tuning), plus weight decay.

Validation keeps the same flip TTA and selects the checkpoint by mean macro F1.
The saved checkpoint is loaded by test_inference.py (--cls-weights).

Usage:
    python train_classification_balanced.py --output-dir outputs/convnext_cls_balanced_s42 --seed 42
    python train_classification_balanced.py --output-dir outputs/convnext_cls_sqrt_s42 --sampler sqrt
"""
from __future__ import annotations

import argparse
from collections import Counter, defaultdict
from pathlib import Path

import cv2
import numpy as np
import pandas as pd
import torch
import torch.nn as nn
from torch.utils.data import Dataset, DataLoader, WeightedRandomSampler
from torchvision.models import convnext_tiny, ConvNeXt_Tiny_Weights
from tqdm import tqdm
import albumentations as A
from albumentations.pytorch import ToTensorV2
from sklearn.metrics import f1_score

from dataset import read_task_configurations, _load_arrays
from utils import set_seed

MEAN = (0.485, 0.456, 0.406)
STD = (0.229, 0.224, 0.225)


class ClsOnlyDataset(Dataset):
    """Dataset returning (image, label, task_id) for classification tasks only."""

    def __init__(self, npz_path: Path, transform=None):
        arrays = _load_arrays(npz_path, require_gt=True)
        task_configs = read_task_configurations(npz_path)
        cls_task_ids = set()
        self.task_id_to_num_classes = {}
        for c in task_configs:
            if c["task_name"] == "classification":
                cls_task_ids.add(c["task_id"])
                self.task_id_to_num_classes[c["task_id"]] = c["num_classes"]
        index_to_task_id = [c["task_id"] for c in task_configs]
        task_indices = arrays["task_indices"]
        cls_mask = np.array(
            [index_to_task_id[int(idx)] in cls_task_ids for idx in task_indices]
        )

        self.images = arrays["images"][cls_mask]
        cls_targets = arrays["classification_targets"]
        self.label_indices = arrays["label_indices"][cls_mask]
        sample_task_ids_list = [
            index_to_task_id[int(idx)] for idx in task_indices
        ]
        self.sample_task_ids = list(np.array(sample_task_ids_list)[cls_mask])
        # Materialise integer labels once so the sampler can weight by class.
        self.labels = [
            int(cls_targets[int(self.label_indices[i])])
            for i in range(len(self.images))
        ]
        self.transform = transform

    def __len__(self):
        return len(self.images)

    def __getitem__(self, idx):
        image = self.images[idx]
        task_id = self.sample_task_ids[idx]
        label = self.labels[idx]
        if self.transform is not None:
            transformed = self.transform(image=image)
            image = transformed["image"]
        return image, label, task_id


class MultiHeadClsModel(nn.Module):
    """ConvNeXt-Tiny feature extractor with one independent linear head per task."""

    def __init__(self, task_id_to_num_classes: dict):
        super().__init__()
        self.backbone = convnext_tiny(weights=ConvNeXt_Tiny_Weights.DEFAULT)
        self.backbone.classifier = nn.Identity()
        self.heads = nn.ModuleDict()
        for tid, n_cls in task_id_to_num_classes.items():
            self.heads[tid] = nn.Linear(768, n_cls)

    def forward(self, images, task_id):
        """Return per-task logits; global average pooling fixes the feature to 768-D."""
        x = self.backbone.features(images)
        x = self.backbone.avgpool(x)
        feat = torch.flatten(x, 1)
        return self.heads[task_id](feat)


def cls_transforms(training: bool, extra_aug: bool = True):
    """Build train / val transforms.

    extra_aug=False reproduces the original training augmentations exactly
    (brightness/contrast, noise, blur, horizontal flip). extra_aug=True adds the
    light geometric transform and gamma used by the (disproven) sampling runs.
    """
    items = []
    if training:
        items += [
            A.HorizontalFlip(p=0.5),
        ]
        if extra_aug:
            items += [
                A.ShiftScaleRotate(
                    shift_limit=0.05,
                    scale_limit=(-0.1, 0.15),
                    rotate_limit=10,
                    border_mode=cv2.BORDER_CONSTANT,
                    p=0.5,
                ),
                A.RandomGamma(gamma_limit=(85, 115), p=0.3),
            ]
        items += [
            A.RandomBrightnessContrast(p=0.5),
            A.GaussNoise(p=0.2),
            A.GaussianBlur(blur_limit=(3, 5), p=0.1),
        ]
    items += [A.Normalize(MEAN, STD), ToTensorV2()]
    return A.Compose(items)


class FocalLoss(nn.Module):
    """Multi-class focal loss.

    Down-weights already-correct (easy) examples so training focuses on the
    hard classes that collapse into the dominant classes, WITHOUT changing the
    class priors or repeating rare samples (which class-balanced sampling did and
    which empirically hurt CLS_03/CLS_05).
    """

    def __init__(self, gamma: float = 1.5, label_smoothing: float = 0.0):
        super().__init__()
        self.gamma = gamma
        self.ce = nn.CrossEntropyLoss(
            reduction="none", label_smoothing=label_smoothing
        )

    def forward(self, logits, target):
        ce = self.ce(logits, target)
        pt = torch.exp(-ce)
        return ((1.0 - pt) ** self.gamma * ce).mean()


def build_sampler(task_ids, labels, mode: str):
    """Return a WeightedRandomSampler or None.

    Intra-task balance and inter-task scale are kept separate:
      * per-sample class factor r_c and class-total factor s_c:
          balanced: r=1/n_c,      s=1         (every class equal within task)
          sqrt:     r=1/sqrt(n_c), s=sqrt(n_c) (milder within-task balance)
      * task normalisation g_t = n_task / sum_c s_c, so the total weight of a
        task equals n_task: inter-task sampling stays proportional to task size
        and never starves small tasks. Final per-sample weight = g_t * r_c.

    Class-balanced sampling is the single balancing lever; class-balanced CE is
    NOT stacked on top (to avoid double compensation).
    """
    if mode == "none":
        return None
    pair_count = Counter((t, l) for t, l in zip(task_ids, labels))
    task_count = Counter(task_ids)
    task_classes = defaultdict(list)
    for (t, c) in pair_count:
        task_classes[t].append(c)

    s_factor, r_factor = {}, {}
    for (t, c), n_c in pair_count.items():
        if mode == "balanced":
            s_factor[(t, c)] = 1.0
            r_factor[(t, c)] = 1.0 / max(1, n_c)
        else:  # sqrt
            s_factor[(t, c)] = float(n_c) ** 0.5
            r_factor[(t, c)] = 1.0 / max(1.0, float(n_c) ** 0.5)

    g_t = {
        t: task_count[t] / sum(s_factor[(t, c)] for c in classes)
        for t, classes in task_classes.items()
    }
    weights = [g_t[t] * r_factor[(t, l)] for t, l in zip(task_ids, labels)]
    weights_tensor = torch.as_tensor(weights, dtype=torch.double)
    return WeightedRandomSampler(
        weights_tensor, num_samples=len(weights_tensor), replacement=True
    )


def set_backbone_trainable(model, flag: bool):
    """Freeze / unfreeze the ConvNeXt backbone (heads always trainable)."""
    for p in model.backbone.parameters():
        p.requires_grad = flag


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--dataset-root", default="data")
    parser.add_argument("--output-dir", default="outputs")
    parser.add_argument("--epochs", type=int, default=50)
    parser.add_argument("--batch-size", type=int, default=32)
    parser.add_argument("--lr", type=float, default=1e-4)
    parser.add_argument("--weight-decay", type=float, default=1e-4)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument(
        "--sampler",
        choices=["none", "balanced", "sqrt"],
        default="balanced",
        help="Class-balanced sampling mode (balanced/sqrt) or plain shuffle (none).",
    )
    parser.add_argument(
        "--loss",
        choices=["ce", "focal"],
        default="ce",
        help="ce: plain CrossEntropy; focal: focal loss (keeps natural priors).",
    )
    parser.add_argument(
        "--focal-gamma", type=float, default=1.5,
        help="Focusing gamma for focal loss (1.0-1.5 mild, 2.0 aggressive).",
    )
    parser.add_argument(
        "--label-smoothing", type=float, default=0.05,
        help="Label smoothing for CrossEntropyLoss (0 disables it).",
    )
    parser.add_argument(
        "--unfreeze-epoch", type=int, default=5,
        help="Backbone is frozen until this epoch (0 means train all from start).",
    )
    parser.add_argument("--no-geo-aug", action="store_true",
                        help="Use only the original augmentations (disable geometric + gamma).")
    args = parser.parse_args()

    set_seed(args.seed)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    root = Path(args.dataset_root)
    out_dir = Path(args.output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    train_set = ClsOnlyDataset(
        root / "train.npz",
        transform=cls_transforms(True, extra_aug=not args.no_geo_aug),
    )
    val_set = ClsOnlyDataset(root / "val.npz", transform=cls_transforms(False))

    sampler = build_sampler(train_set.sample_task_ids, train_set.labels, args.sampler)
    train_loader = DataLoader(
        train_set,
        batch_size=args.batch_size,
        shuffle=(sampler is None),
        sampler=sampler,
        num_workers=4,
        pin_memory=True,
    )
    val_loader = DataLoader(
        val_set, batch_size=args.batch_size, shuffle=False,
        num_workers=4, pin_memory=True,
    )

    model = MultiHeadClsModel(train_set.task_id_to_num_classes).to(device)

    # Warm-up: freeze the backbone for the first epochs so the heads settle.
    if args.unfreeze_epoch > 0:
        set_backbone_trainable(model, False)

    optimizer = torch.optim.AdamW(
        [
            {"params": model.backbone.parameters(), "lr": args.lr},
            {"params": list(model.heads.parameters()), "lr": args.lr * 10},
        ],
        weight_decay=args.weight_decay,
    )
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(
        optimizer, T_max=args.epochs, eta_min=1e-6
    )
    if args.loss == "focal":
        criterion = FocalLoss(
            gamma=args.focal_gamma, label_smoothing=args.label_smoothing
        )
    else:
        criterion = nn.CrossEntropyLoss(label_smoothing=args.label_smoothing)

    print(f"[Config] loss={args.loss}"
          + (f"(gamma={args.focal_gamma})" if args.loss == "focal" else "")
          + f" sampler={args.sampler} label_smoothing={args.label_smoothing} "
          f"extra_aug={not args.no_geo_aug} unfreeze_epoch={args.unfreeze_epoch} "
          f"wd={args.weight_decay} seed={args.seed}")

    best_f1 = 0.0
    for epoch in range(1, args.epochs + 1):
        # Unfreeze the backbone at the scheduled epoch (heads stay trainable).
        if args.unfreeze_epoch > 0 and epoch == args.unfreeze_epoch:
            set_backbone_trainable(model, True)
            print(f"[Epoch {epoch}] Backbone unfrozen, full fine-tuning begins.")

        model.train()
        train_loss = 0.0
        n_samples = 0
        for images, labels, task_ids in tqdm(
            train_loader,
            desc=f"Cls-balanced Epoch {epoch}/{args.epochs} [Train]",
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
                        torch.softmax(logits1, dim=1) + torch.softmax(logits2, dim=1)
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
            f1 = f1_score(gts, preds, average="macro",
                          labels=list(range(train_set.task_id_to_num_classes[tid])))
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
                "sampler": args.sampler,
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

"""Domain-adversarial harmonization for the shifted classification tasks.

Training-side experiment motivated by the error taxonomy of
verify_cls_diagnose_family.py: 28 validation samples are "all fail" (no model
predicts the ground truth), concentrated on CLS_03 and CLS_05, where a domain
classifier previously reached drift AUC 0.69 / 0.76. Inference-side weighting
cannot fix representation-level failures, so this script adapts the features to
the unlabeled test distribution.

Mechanism (DANN, Ganin et al. 2016):
  * source domain: labeled train.npz classification images, per-task
    CrossEntropy through the same ConvNeXt-Tiny GAP/256 architecture as the
    production model;
  * target domain: unlabeled test.npz classification images (no labels are
    read); a binary domain head classifies source versus target;
  * a gradient reversal layer between the pooled features and the domain head
    makes features maximally indistinguishable across domains while they stay
    discriminative for the source classification loss.

The run starts from the production checkpoint by default (conservative
fine-tuning, short schedule) and saves a checkpoint with the same keys and
GAP/256 layout as the existing classification models, so it can be used as the
production/override source of test_inference.py without touching any other
file.

Note:
    This is transductive adaptation that reads test inputs (never test labels).
    Confirm with the TA whether unlabeled test images may be used for
    adaptation. If not, point --target-file to val.npz as a rule-safe target.

Usage:
    python train_cls_harmonize.py \
        --output-dir outputs/convnext_cls_harmonize --seed 42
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
from dataset import TestNPZDataset, collate_test
from train_classification_balanced import ClsOnlyDataset
from train_classification_v2 import cls_transforms_v2

MEAN = (0.485, 0.456, 0.406)
STD = (0.229, 0.224, 0.225)
SIZE = 256


class GradientReversalFunction(torch.autograd.Function):
    """Identity mapping in forward, scaled sign-flipped gradient in backward."""

    @staticmethod
    def forward(ctx, x, lambda_weight):
        """Store the reversal weight and return the input unchanged.

        Args:
            x: Input tensor.
            lambda_weight: Scale applied to the negated backward gradient.

        Returns:
            The same tensor x.
        """
        ctx.lambda_weight = float(lambda_weight)
        return x.view_as(x)

    @staticmethod
    def backward(ctx, grad_output):
        """Negate and scale the upstream gradient.

        Args:
            grad_output: Gradient received from the downstream layer.

        Returns:
            Tuple of (transformed gradient, None for the weight argument).
        """
        return grad_output.neg() * ctx.lambda_weight, None


def gradient_reversal(x, lambda_weight=1.0):
    """Apply a gradient reversal layer with weight lambda.

    Args:
        x: Input tensor.
        lambda_weight: Scale applied to the sign-flipped backward gradient.

    Returns:
        Tensor with identity forward and reversed scaled gradient.
    """
    return GradientReversalFunction.apply(x, lambda_weight)


class DomainHead(nn.Module):
    """Binary source/target classifier on top of pooled features."""

    def __init__(self, feat_dim: int):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(feat_dim, 256),
            nn.ReLU(inplace=True),
            nn.Dropout(0.2),
            nn.Linear(256, 2),
        )

    def forward(self, feat, grl_lambda):
        """Return domain logits after the gradient reversal layer.

        Args:
            feat: Pooled feature vector.
            grl_lambda: Reversal weight; pass 0.0 for an unbiased probe.

        Returns:
            Two-class domain logits.
        """
        return self.net(gradient_reversal(feat, grl_lambda))


class HarmonizedClsModel(nn.Module):
    """ConvNeXt-Tiny per-task classifier with an adversarial domain head."""

    def __init__(self, task_id_to_num_classes: dict):
        super().__init__()
        self.backbone = convnext_tiny(
            weights=ConvNeXt_Tiny_Weights.DEFAULT
        )
        self.backbone.classifier = nn.Identity()
        self.heads = nn.ModuleDict()
        for tid, n_cls in task_id_to_num_classes.items():
            self.heads[tid] = nn.Linear(768, n_cls)
        self.domain_head = DomainHead(768)

    def extract_features(self, images):
        """Return the 768-D global average pooled feature.

        Args:
            images: Input image batch.

        Returns:
            Feature matrix [batch, 768].
        """
        x = self.backbone.features(images)
        return self.backbone.avgpool(x).flatten(1)

    def forward(self, images, task_id):
        """Return per-task classification logits.

        Args:
            images: Input image batch.
            task_id: Task identifier selecting the prediction head.

        Returns:
            Classification logits for the selected task.
        """
        feat = self.extract_features(images)
        return self.heads[task_id](feat)

    def domain_logits(self, images, grl_lambda):
        """Return source/target domain logits for an image batch.

        Args:
            images: Input image batch.
            grl_lambda: Gradient reversal weight.

        Returns:
            Two-class domain logits.
        """
        feat = self.extract_features(images)
        return self.domain_head(feat, grl_lambda)


def target_transform():
    """Build the unlabeled target transform (resize and normalize only).

    Returns:
        Albumentations composition without stochastic augmentation.
    """
    return A.Compose([
        A.Resize(SIZE, SIZE),
        A.Normalize(MEAN, STD),
        ToTensorV2(),
    ])


def target_file_has_gt(target_file):
    """Check whether the target npz stores ground-truth arrays.

    Args:
        target_file: Path to the candidate target npz.

    Returns:
        True if the file contains label arrays (e.g. val.npz), False for
        the GT-free public test file.
    """
    with np.load(target_file) as npz:
        keys = set(npz.files)
    return bool(keys & {"classification_targets", "label_indices"})


def infinite_batches(loader):
    """Yield loader batches forever, restarting after every exhaustion.

    Args:
        loader: Any DataLoader.

    Yields:
        Batches produced by the loader in an endless cycle.
    """
    while True:
        for batch in loader:
            yield batch


def next_target_batch(target_stream, device):
    """Draw the next target batch containing only classification images.

    Two batch layouts are supported: dict batches from TestNPZDataset (mixed
    task domains, filtered by task name) and tuple batches from ClsOnlyDataset
    (classification samples by construction).

    Args:
        target_stream: Output of infinite_batches on the target loader.
        device: Device the image tensor is moved to.

    Returns:
        Target image tensor with classification samples only.
    """
    while True:
        batch = next(target_stream)
        if isinstance(batch, dict):
            indices = [
                i for i, name in enumerate(batch["task_name"])
                if name == "classification"
            ]
            if not indices:
                continue
            return batch["image"][indices].to(device)
        images, _, _ = batch
        return images.to(device)


def current_lambda(epoch: int, epochs: int, ramp_fraction: float,
                   lambda_max: float):
    """Compute the gradient reversal weight with a linear warm-up.

    Args:
        epoch: One-based epoch number.
        epochs: Total number of epochs.
        ramp_fraction: Fraction of training over which lambda ramps up.
        lambda_max: Final reversal weight.

    Returns:
        Reversal weight for this epoch.
    """
    progress = epoch / max(1.0, epochs * ramp_fraction)
    return float(lambda_max * min(1.0, progress))


def domain_probe_accuracy(model, val_loader, target_stream, device,
                         max_samples=200):
    """Measure domain separability without reversal (lambda = 0).

    Args:
        model: Harmonized classification model.
        val_loader: Validation loader, treated as the source-side probe.
        target_stream: Endless target batch iterator.
        device: Device the tensors are moved to.
        max_samples: Cap on samples per domain.

    Returns:
        Domain head accuracy; 0.5 means the domains are no longer separable.
    """
    model.eval()
    correct, total = 0, 0
    with torch.no_grad():
        for images, _, _ in val_loader:
            logits = model.domain_logits(images.to(device), 0.0)
            correct += int((logits.argmax(dim=1) == 0).sum())
            total += len(images)
            if total >= max_samples:
                break
        target_seen = 0
        while target_seen < max_samples:
            target_imgs = next_target_batch(target_stream, device)
            logits = model.domain_logits(target_imgs, 0.0)
            correct += int((logits.argmax(dim=1) == 1).sum())
            total += len(target_imgs)
            target_seen += len(target_imgs)
    return float(correct / max(1, total))


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--dataset-root", default="data")
    parser.add_argument("--target-file", default="data/test.npz",
                        help="Unlabeled target domain file (test.npz, or "
                             "val.npz as a rule-safe alternative).")
    parser.add_argument("--output-dir", default="outputs/convnext_cls_harmonize")
    parser.add_argument("--init-from",
                        default="outputs/external/best_cls_convnext_model.pth",
                        help="Production checkpoint to adapt; pass an empty "
                             "string for ImageNet initialization.")
    parser.add_argument("--epochs", type=int, default=15)
    parser.add_argument("--batch-size", type=int, default=32)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--backbone-lr", type=float, default=5e-5)
    parser.add_argument("--head-lr", type=float, default=5e-4)
    parser.add_argument("--domain-lr", type=float, default=1e-3)
    parser.add_argument("--weight-decay", type=float, default=1e-4)
    parser.add_argument("--lambda-max", type=float, default=0.5)
    parser.add_argument("--ramp-fraction", type=float, default=0.6)
    args = parser.parse_args()

    set_seed(args.seed)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    root = Path(args.dataset_root)
    out_dir = Path(args.output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    train_set = ClsOnlyDataset(
        root / "train.npz",
        transform=cls_transforms_v2(True, SIZE),
    )
    val_set = ClsOnlyDataset(
        root / "val.npz",
        transform=cls_transforms_v2(False, SIZE),
    )
    # GT-free public test files use TestNPZDataset; labeled files (e.g.
    # val.npz) use ClsOnlyDataset, which returns (image, label, task_id)
    # tuple batches and never enters TestNPZDataset's GT guard.
    if target_file_has_gt(args.target_file):
        target_set = ClsOnlyDataset(
            Path(args.target_file), transform=target_transform()
        )
        target_loader = DataLoader(
            target_set, batch_size=args.batch_size, shuffle=False,
            num_workers=4, pin_memory=True,
        )
    else:
        target_set = TestNPZDataset(
            args.target_file, target_transform()
        )
        target_loader = DataLoader(
            target_set, batch_size=args.batch_size, shuffle=False,
            num_workers=4, collate_fn=collate_test,
        )
    train_loader = DataLoader(
        train_set, batch_size=args.batch_size, shuffle=True,
        num_workers=4, pin_memory=True,
    )
    val_loader = DataLoader(
        val_set, batch_size=args.batch_size, shuffle=False,
        num_workers=4, pin_memory=True,
    )
    target_stream = infinite_batches(target_loader)

    model = HarmonizedClsModel(train_set.task_id_to_num_classes).to(device)
    if args.init_from:
        init_ckpt = torch.load(args.init_from, map_location="cpu")
        missing, unexpected = model.load_state_dict(
            init_ckpt["model_state_dict"], strict=False
        )
        print(
            f"Initialized from production checkpoint: {args.init_from}; "
            f"missing={len(missing)} unexpected={len(unexpected)} "
            f"(domain head keys are expected as missing)."
        )

    optimizer = torch.optim.AdamW([
        {"params": model.backbone.parameters(), "lr": args.backbone_lr},
        {"params": list(model.heads.parameters()), "lr": args.head_lr},
        {"params": model.domain_head.parameters(), "lr": args.domain_lr},
    ], weight_decay=args.weight_decay)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(
        optimizer, T_max=args.epochs, eta_min=1e-6
    )
    cls_criterion = nn.CrossEntropyLoss()
    domain_criterion = nn.CrossEntropyLoss()

    print(
        f"[Config] epochs={args.epochs} batch_size={args.batch_size} "
        f"backbone_lr={args.backbone_lr} head_lr={args.head_lr} "
        f"domain_lr={args.domain_lr} lambda_max={args.lambda_max} "
        f"target={args.target_file} seed={args.seed}"
    )

    best_f1 = 0.0
    for epoch in range(1, args.epochs + 1):
        grl_lambda = current_lambda(
            epoch, args.epochs, args.ramp_fraction, args.lambda_max
        )
        model.train()
        train_loss, domain_loss_sum, n_samples = 0.0, 0.0, 0
        for images, labels, task_ids in tqdm(
            train_loader,
            desc=f"Harmonize Epoch {epoch}/{args.epochs} [Train]",
        ):
            images = images.to(device)
            labels = labels.to(device)
            target_imgs = next_target_batch(target_stream, device)
            optimizer.zero_grad()

            batch_cls_loss = 0.0
            for tid in set(task_ids):
                tid_mask = [
                    i for i, value in enumerate(task_ids) if value == tid
                ]
                tid_logits = model(images[tid_mask], tid)
                loss = cls_criterion(tid_logits, labels[tid_mask])
                loss.backward()
                batch_cls_loss += loss.item() * len(tid_mask)

            source_domain_logits = model.domain_logits(images, grl_lambda)
            target_domain_logits = model.domain_logits(
                target_imgs, grl_lambda
            )
            domain_logits_all = torch.cat(
                [source_domain_logits, target_domain_logits], dim=0
            )
            domain_labels = torch.cat([
                torch.zeros(len(images), dtype=torch.long, device=device),
                torch.ones(len(target_imgs), dtype=torch.long, device=device),
            ])
            batch_domain_loss = domain_criterion(
                domain_logits_all, domain_labels
            )
            (grl_lambda * batch_domain_loss).backward()
            optimizer.step()

            train_loss += batch_cls_loss
            domain_loss_sum += batch_domain_loss.item() * (
                len(images) + len(target_imgs)
            )
            n_samples += len(images)
        train_loss /= n_samples
        domain_loss_mean = domain_loss_sum / (
            n_samples + min(n_samples, len(target_set))
        )

        model.eval()
        task_preds = defaultdict(list)
        task_gts = defaultdict(list)
        with torch.no_grad():
            for images, labels, task_ids in val_loader:
                images = images.to(device)
                for tid in set(task_ids):
                    tid_mask = [
                        i for i, value in enumerate(task_ids)
                        if value == tid
                    ]
                    tid_imgs = images[tid_mask]
                    # Flip TTA: average softmax probabilities of the image and
                    # its horizontal flip before argmax.
                    logits1 = model(tid_imgs, tid)
                    logits2 = model(torch.flip(tid_imgs, dims=[3]), tid)
                    avg_probs = (
                        torch.softmax(logits1, dim=1)
                        + torch.softmax(logits2, dim=1)
                    ) / 2
                    preds = avg_probs.argmax(dim=1).cpu().numpy()
                    for pred, gt in zip(
                        preds, labels[tid_mask].numpy()
                    ):
                        task_preds[tid].append(pred)
                        task_gts[tid].append(gt)

        rows = []
        for tid in sorted(task_preds.keys()):
            preds = np.array(task_preds[tid])
            gts = np.array(task_gts[tid])
            f1 = f1_score(
                gts, preds, average="macro",
                labels=list(range(train_set.task_id_to_num_classes[tid])),
                zero_division=0,
            )
            rows.append({
                "Task ID": tid,
                "Task Name": "classification",
                "Samples": len(gts),
                "Accuracy": float((preds == gts).mean()),
                "F1-Score": float(f1),
            })
        report = pd.DataFrame(rows)
        mean_f1 = float(report["F1-Score"].mean())
        probe_accuracy = domain_probe_accuracy(
            model, val_loader, target_stream, device
        )

        print(f"\n--- Epoch {epoch} Harmonization Validation Report ---")
        print(report.to_string(index=False))
        print(
            f"Mean Macro F1: {mean_f1:.4f} (cls loss={train_loss:.4f}, "
            f"domain loss={domain_loss_mean:.4f}, grl lambda={grl_lambda:.3f})"
        )
        print(
            f"Domain probe accuracy: {probe_accuracy:.4f} "
            f"(0.5 = harmonized, 1.0 = fully separable)."
        )

        if mean_f1 > best_f1:
            best_f1 = mean_f1
            torch.save({
                "model_state_dict": model.state_dict(),
                "task_id_to_num_classes": train_set.task_id_to_num_classes,
                "best_f1": best_f1,
                "encoder_name": "convnext_tiny",
                "pooling": "gap",
                "input_size": SIZE,
                "feat_dim": 768,
                "seed": args.seed,
                "harmonization": "domain_adversarial",
                "target_file": args.target_file,
                "lambda_max": args.lambda_max,
            }, out_dir / "best_cls_convnext_model.pth")
            report.to_csv(
                out_dir / "validation_cls_convnext_best.csv", index=False
            )
            print(f"Saved best harmonized model (mean F1={best_f1:.4f})")

        scheduler.step()

    print(f"Training done. Best mean Macro F1: {best_f1:.4f}")


if __name__ == "__main__":
    main()

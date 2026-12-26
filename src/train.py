"""Train the compact ResNet-50 baseline on train.npz and val.npz."""

from __future__ import annotations

import argparse
from collections import defaultdict
from pathlib import Path

import albumentations as A
import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import torch.nn.functional as F
from albumentations.pytorch import ToTensorV2
from torch.utils.data import DataLoader
from tqdm import tqdm

from dataset import MultiTaskNPZDataset, MultiTaskUniformSampler, collate_labeled, read_task_configurations
from model_factory import MultiTaskModelFactory
from utils import DetectionLoss, DiceLoss, parameter_counts, set_seed, validation_report, wandb_metrics


MEAN = (0.485, 0.456, 0.406)
STD = (0.229, 0.224, 0.225)


class DetectionLossWithGIoU(nn.Module):
    """Detection loss that extends the teacher's L1 objective with a GIoU term."""

    def __init__(self, box_weight: float = 8.0, giou_weight: float = 2.0):
        super().__init__()
        self.box_weight = box_weight
        self.giou_weight = giou_weight

    def forward(self, predictions: torch.Tensor, targets: torch.Tensor) -> torch.Tensor:
        # Objectness loss: identical to the teacher's original implementation.
        object_loss = F.binary_cross_entropy_with_logits(
            predictions[:, 4], torch.ones_like(predictions[:, 4])
        )

        # L1 loss: keep the teacher's original logic and compute it directly on
        # the raw logits.
        l1_loss = F.l1_loss(predictions[:, :4], targets)

        # GIoU term: apply sigmoid to the predicted boxes first so they live in
        # the 0-1 normalized space, which matches the decode_detection
        # post-processing used at inference.
        pred_box_sigmoid = torch.sigmoid(predictions[:, :4])
        target_box = targets

        # Intersection of the predicted and target boxes.
        ix1 = torch.max(pred_box_sigmoid[:, 0], target_box[:, 0])
        iy1 = torch.max(pred_box_sigmoid[:, 1], target_box[:, 1])
        ix2 = torch.min(pred_box_sigmoid[:, 2], target_box[:, 2])
        iy2 = torch.min(pred_box_sigmoid[:, 3], target_box[:, 3])
        inter = (ix2 - ix1).clamp(min=0) * (iy2 - iy1).clamp(min=0)

        # Box areas and their union.
        pred_area = (pred_box_sigmoid[:, 2] - pred_box_sigmoid[:, 0]) * (pred_box_sigmoid[:, 3] - pred_box_sigmoid[:, 1])
        target_area = (target_box[:, 2] - target_box[:, 0]) * (target_box[:, 3] - target_box[:, 1])
        union = pred_area + target_area - inter
        iou = inter / (union + 1e-7)

        # Smallest enclosing box that contains both boxes.
        cx1 = torch.min(pred_box_sigmoid[:, 0], target_box[:, 0])
        cy1 = torch.min(pred_box_sigmoid[:, 1], target_box[:, 1])
        cx2 = torch.max(pred_box_sigmoid[:, 2], target_box[:, 2])
        cy2 = torch.max(pred_box_sigmoid[:, 3], target_box[:, 3])
        enc_area = (cx2 - cx1) * (cy2 - cy1)

        # GIoU extends IoU with a penalty driven by the enclosing-area gap, so
        # non-overlapping boxes still receive a smooth gradient.
        giou = iou - (enc_area - union) / (enc_area + 1e-7)
        giou_loss = 1 - giou

        return object_loss + self.box_weight * l1_loss + self.giou_weight * giou_loss.mean()


def parse_args():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset-root", default="data")
    parser.add_argument("--output-dir", default="outputs")
    parser.add_argument("--epochs", type=int, default=50)
    parser.add_argument("--batch-size", type=int, default=20)
    parser.add_argument("--val-batch-size", type=int, default=16)
    parser.add_argument("--learning-rate", type=float, default=1e-4)
    parser.add_argument("--workers", type=int, default=4)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--device", default="auto")
    parser.add_argument("--pretrained", action=argparse.BooleanOptionalAction, default=True)
    parser.add_argument("--wandb", action="store_true", help="Enable Weights & Biases logging")
    parser.add_argument("--wandb-project", default="multitask-ultrasound")
    parser.add_argument("--wandb-run-name", default="baseline-sample")
    return parser.parse_args()


def transforms(training: bool):
    items = []
    if training:
        # Pixel-level augmentation only; it never changes label positions, so it
        # is safe for all four tasks.
        items += [
            A.RandomBrightnessContrast(brightness_limit=0.2, contrast_limit=0.2, p=0.5),  # Probability raised from 0.2 to 0.5
            A.GaussNoise(std_range=(0.01, 0.05), p=0.2),  # Probability raised from 0.1 to 0.2
            A.GaussianBlur(blur_limit=(3, 5), p=0.1),  # Light blur; safe for all tasks
        ]
    items += [A.Normalize(MEAN, STD), ToTensorV2()]
    return A.Compose(items)


def main():
    args = parse_args()
    set_seed(args.seed)
    device = torch.device("cuda" if args.device == "auto" and torch.cuda.is_available() else ("cpu" if args.device == "auto" else args.device))
    root, output_dir = Path(args.dataset_root), Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    task_configs = read_task_configurations(root / "train.npz")
    if task_configs != read_task_configurations(root / "val.npz"):
        raise ValueError("train.npz and val.npz use different task catalogs")

    train_set = MultiTaskNPZDataset(root / "train.npz", transforms=transforms(True))
    val_set = MultiTaskNPZDataset(root / "val.npz", transforms=transforms(False))
    train_loader = DataLoader(
        train_set,
        batch_sampler=MultiTaskUniformSampler(train_set, args.batch_size),
        num_workers=args.workers,
        pin_memory=device.type == "cuda",
        persistent_workers=args.workers > 0,
        collate_fn=collate_labeled,
    )
    val_loader = DataLoader(
        val_set,
        batch_size=args.val_batch_size,
        shuffle=False,
        num_workers=args.workers,
        pin_memory=device.type == "cuda",
        persistent_workers=args.workers > 0,
        collate_fn=collate_labeled,
    )

    model = MultiTaskModelFactory("resnet50", args.pretrained, task_configs).to(device)
    total, trainable = parameter_counts(model)
    print("\nRun configuration")
    print(f"  device:          {device}")
    print(f"  dataset:         {root}")
    print(f"  train / val:     {len(train_set)} / {len(val_set)}")
    print(f"  tasks:           {len(task_configs)}")
    print(f"  epochs:          {args.epochs}")
    print(f"  batch size:      {args.batch_size}")
    print(f"  learning rate:   {args.learning_rate:g}")
    print(f"  parameters:      {total:,}")
    print(f"  trainable:       {trainable:,} ({100.0 * trainable / total:.2f}%)\n")

    wandb_run = None
    if args.wandb:
        try:
            import wandb
        except ImportError as error:
            raise ImportError("Install wandb or omit --wandb") from error
        wandb_run = wandb.init(
            project=args.wandb_project,
            name=args.wandb_run_name,
            config={**vars(args), "parameters": total, "trainable_parameters": trainable, "tasks": len(task_configs)},
        )

    # One loss per task type; the keys match the names in the task catalog.
    losses = {
        "classification": nn.CrossEntropyLoss(),
        "segmentation": DiceLoss(),
        "detection": DetectionLossWithGIoU(),
        "Regression": nn.MSELoss(),
    }
    task_types = {item["task_id"]: item["task_name"] for item in task_configs}

    # The encoder uses the base learning rate while the heads learn ten times faster.
    optimizer = torch.optim.AdamW([
        {"params": model.encoder.parameters(), "lr": args.learning_rate},
        {"params": model.heads.parameters(), "lr": args.learning_rate * 10.0},
    ])
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=args.epochs, eta_min=1e-6)
    history, best_score = [], -float("inf")

    for epoch in range(1, args.epochs + 1):
        model.train()
        train_losses = defaultdict(list)
        progress = tqdm(train_loader, desc=f"Epoch {epoch}/{args.epochs} [Train]")
        for batch in progress:
            images = batch["image"].to(device, non_blocking=True)
            labels = torch.stack(batch["label"]).to(device, non_blocking=True)
            task_id = batch["task_id"][0]

            output = model(images, task_id)
            loss = losses[task_types[task_id]](output, labels)
            if not torch.isfinite(loss):
                raise FloatingPointError(f"Non-finite loss for {task_id}")

            optimizer.zero_grad(set_to_none=True)
            loss.backward()
            optimizer.step()

            train_losses[task_id].append(float(loss))
            progress.set_postfix(task=task_id, loss=f"{float(loss):.4f}")

        # Validation and per-epoch reporting.
        report, score = validation_report(model, val_loader, device, task_configs)
        report.to_csv(output_dir / f"validation_epoch_{epoch:03d}.csv", index=False)

        mean_loss = float(np.mean([value for values in train_losses.values() for value in values]))
        history.append({"epoch": epoch, "train_loss": mean_loss, "val_selection_score": score, "learning_rate": optimizer.param_groups[0]["lr"]})
        pd.DataFrame(history).to_csv(output_dir / "training_history.csv", index=False)

        print(f"\n--- Epoch {epoch} Validation Report ---")
        print(report.to_string(index=False))
        print(f"Validation selection score: {score:.6f}")

        if wandb_run is not None:
            wandb_run.log(wandb_metrics(epoch, optimizer.param_groups[0]["lr"], train_losses, report, score, task_configs))

        # Persist the checkpoint only when the selection score improves.
        if score > best_score:
            best_score = score
            torch.save(
                {
                    "model_state_dict": model.state_dict(),
                    "task_configurations": task_configs,
                    "encoder_name": "resnet50",
                    "encoder_weights": bool(args.pretrained),
                    "model_input_size": 256,
                    "epoch": epoch,
                    "val_score": score,
                },
                output_dir / "best_model.pth",
            )
            print(f"Saved best model (score={score:.6f})")

        scheduler.step()

    if wandb_run is not None:
        wandb_run.finish()
    print(f"Training complete. Best validation score: {best_score:.6f}")


if __name__ == "__main__":
    main()

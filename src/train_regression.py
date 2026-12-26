"""Train a regression-only model.

The model is built on ResNet18 and fully reuses the instructor's data loading
and metric conventions so that the reported MAE stays comparable to the
shared baseline.
"""
from __future__ import annotations

import argparse
from collections import defaultdict
from pathlib import Path

import albumentations as A
import numpy as np
import pandas as pd
import torch
import torch.nn as nn
from albumentations.pytorch import ToTensorV2
from torch.utils.data import DataLoader, Dataset
from torchvision.models import resnet18, ResNet18_Weights
from torchvision.models import resnet50, ResNet50_Weights
from tqdm import tqdm

# Reuse the instructor's modules directly so that the data loading pipeline
# (array parsing and task configuration) matches the official convention.
from dataset import read_task_configurations, _load_arrays
from utils import set_seed

# ImageNet statistics, consistent with the pre-trained encoder.
MEAN = (0.485, 0.456, 0.406)
STD = (0.229, 0.224, 0.225)


class RegOnlyDataset(Dataset):
    """Dataset that loads only the samples belonging to regression tasks."""

    def __init__(self, npz_path: Path, transform=None):
        """Build the regression-only sample index.

        Args:
            npz_path: Path to the source .npz file (train or val).
            transform: Albumentations transform applied to each image.
        """
        arrays = _load_arrays(npz_path, require_gt=True)
        task_configs = read_task_configurations(npz_path)

        # Collect the regression task ids and the number of landmarks per
        # task. The "num_classes" field stores the landmark count here.
        reg_task_ids = set()
        self.task_id_to_num_points = {}
        for c in task_configs:
            if c["task_name"] == "Regression":
                reg_task_ids.add(c["task_id"])
                self.task_id_to_num_points[c["task_id"]] = c["num_classes"]

        index_to_task_id = [c["task_id"] for c in task_configs]
        task_indices = arrays["task_indices"]
        reg_mask = np.array(
            [index_to_task_id[int(idx)] in reg_task_ids for idx in task_indices]
        )

        # Keep only the rows that belong to regression tasks.
        self.images = arrays["images"][reg_mask]
        self.reg_targets = arrays["regression_targets"]
        self.reg_num_points = arrays["regression_num_points"]
        self.label_indices = arrays["label_indices"][reg_mask]

        sample_task_ids_list = [
            index_to_task_id[int(idx)] for idx in task_indices
        ]
        self.sample_task_ids = list(np.array(sample_task_ids_list)[reg_mask])
        self.transform = transform

        # Output width is fixed to the largest landmark count in the data.
        self.max_points = max(self.task_id_to_num_points.values())

    def __len__(self):
        """Return the number of regression samples."""
        return len(self.images)

    def __getitem__(self, idx):
        """Return one image and its padded landmark coordinates.

        Args:
            idx: Sample index.

        Returns:
            Tuple (image, coords, task_id, point_count). Coordinates are
            normalized to 0-1 and padded with zeros up to max_points.
        """
        image = self.images[idx]
        task_id = self.sample_task_ids[idx]
        label_idx = int(self.label_indices[idx])
        point_count = int(self.reg_num_points[label_idx])

        # Coordinates are normalized to 0-1, matching the framework's output
        # convention. The vector is padded so every batch item has the same
        # length; padding entries are ignored during metric computation.
        coords = np.zeros(self.max_points * 2, dtype=np.float32)
        raw_coords = (
            self.reg_targets[label_idx, :point_count]
            .reshape(-1)
            .astype(np.float32)
        )
        coords[: point_count * 2] = raw_coords

        if self.transform is not None:
            transformed = self.transform(image=image)
            image = transformed["image"]

        return image, torch.as_tensor(coords, dtype=torch.float32), task_id, point_count


def compute_mae_official(pred, gt, point_counts):
    """Compute pixel-space MAE under the instructor's convention.

    Only the real landmarks of each task are counted; padded coordinates are
    skipped.

    Args:
        pred: Raw model logits in 0-1 space before sigmoid.
        gt: Ground-truth coordinates normalized to 0-1.
        point_counts: Number of valid landmarks per sample.

    Returns:
        Mean absolute error measured in pixels.
    """
    # Convert normalized outputs back to pixel coordinates on the 256 grid.
    pred = torch.sigmoid(pred) * 255.0
    gt = gt * 255.0

    total_abs_error = 0.0
    total_points = 0
    for i, pc in enumerate(point_counts):
        n_pts = int(pc)
        total_abs_error += (
            (pred[i, : n_pts * 2] - gt[i, : n_pts * 2]).abs().sum().item()
        )
        # Each landmark contributes two coordinates (x and y).
        total_points += n_pts * 2

    return total_abs_error / total_points if total_points > 0 else 0.0


def reg_transforms(training: bool):
    """Build the image transforms.

    Args:
        training: Include light training-time augmentations.

    Returns:
        An albumentations Compose transform.
    """
    items = []
    if training:
        items += [
            A.RandomBrightnessContrast(p=0.5),
            A.GaussNoise(p=0.2),
            A.GaussianBlur(blur_limit=(3, 5), p=0.1),
        ]
    items += [A.Normalize(MEAN, STD), ToTensorV2()]
    return A.Compose(items)


def main():
    """Run the regression-only training and validation loop."""
    parser = argparse.ArgumentParser()
    parser.add_argument("--dataset-root", default="data")
    parser.add_argument("--output-dir", default="outputs")
    parser.add_argument("--epochs", type=int, default=50)
    parser.add_argument("--batch-size", type=int, default=16)
    parser.add_argument("--lr", type=float, default=1e-4)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    set_seed(args.seed)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    root = Path(args.dataset_root)
    out_dir = Path(args.output_dir)
    out_dir.mkdir(exist_ok=True)

    # Load the train and val sets with their respective transforms.
    train_set = RegOnlyDataset(
        root / "train.npz", transform=reg_transforms(True)
    )
    val_set = RegOnlyDataset(
        root / "val.npz", transform=reg_transforms(False)
    )
    train_loader = DataLoader(
        train_set, batch_size=args.batch_size, shuffle=True,
        num_workers=4, pin_memory=True,
    )
    val_loader = DataLoader(
        val_set, batch_size=args.batch_size, shuffle=False,
        num_workers=4, pin_memory=True,
    )

    # Replace the classifier head with a coordinate head whose width matches
    # the padded landmark vector.
    model = resnet18(weights=ResNet18_Weights.DEFAULT)
    model.fc = nn.Linear(model.fc.in_features, train_set.max_points * 2)
    model = model.to(device)

    # Match the segmentation scripts: the backbone uses the base learning rate
    # while the new head learns at a 10x learning rate.
    optimizer = torch.optim.AdamW([
        {
            "params": [
                p for n, p in model.named_parameters()
                if not n.startswith("fc")
            ],
            "lr": args.lr,
        },
        {"params": model.fc.parameters(), "lr": args.lr * 10},
    ])
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(
        optimizer, T_max=args.epochs, eta_min=1e-6
    )
    criterion = nn.MSELoss()

    best_mae = float("inf")
    for epoch in range(1, args.epochs + 1):
        # Training.
        model.train()
        train_loss = 0.0
        for images, coords, _, _ in tqdm(
            train_loader,
            desc=f"Regression Epoch {epoch}/{args.epochs} [Train]",
        ):
            images = images.to(device)
            coords = coords.to(device)

            # Sigmoid bounds the regression output to 0-1 before the MSE.
            pred = torch.sigmoid(model(images))
            loss = criterion(pred, coords)

            optimizer.zero_grad()
            loss.backward()
            optimizer.step()

            train_loss += loss.item() * len(images)
        train_loss /= len(train_set)

        # Validation: split the batch by task id and report MAE per task.
        model.eval()
        task_mae = defaultdict(list)
        task_samples = defaultdict(int)
        with torch.no_grad():
            for images, coords, task_ids, point_counts in val_loader:
                images = images.to(device)
                coords = coords.to(device)
                logits = model(images)

                # Evaluate each task id separately so the per-task MAE can be
                # weighted by its sample count.
                for tid in set(task_ids):
                    tid_mask = [
                        i for i, t in enumerate(task_ids) if t == tid
                    ]
                    tid_logits = logits[tid_mask]
                    tid_coords = coords[tid_mask]
                    tid_pc = [point_counts[i] for i in tid_mask]

                    mae_val = compute_mae_official(
                        tid_logits, tid_coords, tid_pc
                    )
                    # Weight the batch-level MAE by the number of samples.
                    task_mae[tid].append(mae_val * len(tid_mask))
                    task_samples[tid] += len(tid_mask)

        # Build a report in the same format as the instructor's scripts.
        rows = []
        for tid in sorted(task_mae.keys()):
            rows.append({
                "Task ID": tid,
                "Task Name": "Regression",
                "Samples": task_samples[tid],
                "MAE (pixels)": float(
                    np.sum(task_mae[tid]) / task_samples[tid]
                ),
            })
        report = pd.DataFrame(rows)
        # Lower is better: average MAE across all regression tasks.
        mean_mae = report["MAE (pixels)"].mean()

        print(f"\n--- Epoch {epoch} Regression Validation Report ---")
        print(report.to_string(index=False))
        print(f"Mean MAE across all reg tasks: {mean_mae:.2f} px")

        # Persist the checkpoint and CSV only when a new best score is reached.
        if mean_mae < best_mae:
            best_mae = mean_mae
            torch.save(
                {
                    "model_state_dict": model.state_dict(),
                    "max_points": train_set.max_points,
                    "best_mae": best_mae,
                    "encoder_name": "resnet18_reg",
                },
                out_dir / "best_reg_model.pth",
            )
            report.to_csv(out_dir / "validation_reg_best.csv", index=False)
            print(f"Saved best reg model (mean MAE={best_mae:.2f} px)")

        scheduler.step()

    print(f"Training done. Best mean MAE: {best_mae:.2f} pixels")


if __name__ == "__main__":
    main()

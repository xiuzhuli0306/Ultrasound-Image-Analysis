"""Heatmap-based keypoint regression, v2: task-aware horizontal flip.

This is an independent variant of train_regression_heatmap.py. It does not
modify the original script or any existing checkpoint.

Why v2
------
The v1 run exposed a keypoint-identity failure on REG_03: its two points are
defined by left/right position (point 0 always on the left, point 1 on the
right) and look locally similar. A global HorizontalFlip augmentation moved
point 0 to the right half of the images, destroying the only cue the model
could use to tell the two points apart; the model then swapped them on about
half the validation samples (REG_03 MAE 21.91 vs 11.42 without flip).

v2 therefore:
  1. handles horizontal flip manually, PER TASK, and disables it for tasks
     listed in --no-flip-tasks (default REG_03);
  2. applies flip TTA per task as well, disabled via --no-tta-tasks;
  3. keeps a mild affine augmentation (it does not change left/right ordering).

The official evaluation protocol is unchanged: soft-argmax coordinates are
in 0-1, multiplied by 256, and only real keypoints are scored.

Example
-------
    python train_regression_heatmap_v2.py \
        --output-dir outputs/reg_heatmap_v2_r50_s42 --encoder resnet50 --seed 42
"""
from __future__ import annotations

import argparse
from collections import defaultdict
from pathlib import Path

import cv2
import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import DataLoader
from tqdm import tqdm
import albumentations as A
from albumentations.pytorch import ToTensorV2
import segmentation_models_pytorch as smp

from train_regression import RegOnlyDataset, MEAN, STD
from utils import set_seed


def build_reg_aug_v2(training: bool, mean, std):
    """Build keypoint-aware augmentation WITHOUT horizontal flip.

    Flip is handled manually per task in the dataset, so it is not part of this
    Compose. A mild Affine transform is synchronized with keypoints and does not
    change left/right ordering.

    Args:
        training: Whether to include training-time augmentation.
        mean: Per-channel normalization mean.
        std: Per-channel normalization std.

    Returns:
        An albumentations Compose with keypoint support.
    """
    keypoint_params = A.KeypointParams(
        format="xy", label_fields=["kp_labels"], remove_invisible=False
    )
    items = []
    if training:
        items += [
            A.Affine(
                translate_percent=0.05,
                scale=(0.9, 1.1),
                rotate=(-15, 15),
                mode=cv2.BORDER_CONSTANT,
                p=0.6,
            ),
            A.RandomBrightnessContrast(p=0.5),
            A.GaussNoise(p=0.2),
            A.GaussianBlur(blur_limit=(3, 5), p=0.1),
        ]
    else:
        # Identity geometric transform so the Compose registers a keypoint
        # processor; it does not move the keypoints.
        items += [A.Affine(
            scale=1.0, translate_percent=0.0, rotate=0.0, p=1.0
        )]
    items += [A.Normalize(mean, std), ToTensorV2()]
    return A.Compose(items, keypoint_params=keypoint_params)


class RegHeatmapDatasetV2(RegOnlyDataset):
    """Regression dataset with task-aware horizontal flip and heatmap targets.

    Args:
        npz_path: Path to the train/val .npz file.
        training: Whether to use training-time augmentation and flip.
        hm_size: Heatmap grid side length.
        sigma: Gaussian standard deviation in heatmap-grid pixels.
        no_flip_tasks: Set of task ids that must never be horizontally flipped.
        flip_p: Probability of horizontal flip for the remaining tasks.
    """

    def __init__(self, npz_path: Path, training: bool, hm_size: int,
                 sigma: float, no_flip_tasks, flip_p: float):
        super().__init__(npz_path, transform=None)
        self.hm_size = int(hm_size)
        self.sigma = float(sigma)
        self.training = bool(training)
        self.no_flip_tasks = set(no_flip_tasks)
        self.flip_p = float(flip_p)
        self.aug = build_reg_aug_v2(training, MEAN, STD)

    def __getitem__(self, idx):
        """Return (image, heatmap, point_mask, coords_01, task_id, point_count)."""
        image = self.images[idx]
        height, width = image.shape[:2]
        task_id = self.sample_task_ids[idx]
        label_idx = int(self.label_indices[idx])
        point_count = int(self.reg_num_points[label_idx])
        raw = self.reg_targets[label_idx, :point_count].reshape(-1, 2).astype(np.float32)

        # Manual horizontal flip, skipped for tasks whose point identity is
        # defined by left/right position.
        do_flip = (
            self.training
            and task_id not in self.no_flip_tasks
            and np.random.rand() < self.flip_p
        )
        if do_flip:
            image = np.ascontiguousarray(image[:, ::-1, :])
            flipped = raw.copy()
            flipped[:, 0] = 1.0 - raw[:, 0]
            raw = flipped

        keypoints = [
            (float(raw[k, 0] * width), float(raw[k, 1] * height))
            for k in range(point_count)
        ]
        kp_labels = list(range(point_count))
        augmented = self.aug(
            image=image, keypoints=keypoints, kp_labels=kp_labels
        )

        image_t = augmented["image"]
        keypoints_t = augmented["keypoints"]
        labels_t = augmented["kp_labels"]
        kp_by_label = {
            int(labels_t[i]): keypoints_t[i] for i in range(len(keypoints_t))
        }

        coords_01 = np.zeros((self.max_points, 2), dtype=np.float32)
        for k in range(point_count):
            if k in kp_by_label:
                x, y = kp_by_label[k]
            else:
                x, y = raw[k, 0] * width, raw[k, 1] * height
            coords_01[k, 0] = float(np.clip(x, 0, width - 1)) / width
            coords_01[k, 1] = float(np.clip(y, 0, height - 1)) / height

        heatmap, point_mask = render_heatmaps(
            coords_01, point_count, self.max_points, self.hm_size, self.sigma
        )
        return (
            image_t,
            torch.as_tensor(heatmap, dtype=torch.float32),
            torch.as_tensor(point_mask, dtype=torch.float32),
            torch.as_tensor(coords_01, dtype=torch.float32),
            task_id,
            point_count,
        )


def render_heatmaps(coords_01, point_count, max_points, hm_size, sigma):
    """Render one Gaussian heatmap per real keypoint.

    Args:
        coords_01: K x 2 array in 0-1 (x, y).
        point_count: Number of real keypoints for this sample.
        max_points: Number of heatmap channels.
        hm_size: Heatmap grid side length.
        sigma: Gaussian standard deviation in heatmap-grid pixels.

    Returns:
        Tuple (heatmap max_points x hm x hm, point_mask max_points).
    """
    heatmap = np.zeros((max_points, hm_size, hm_size), dtype=np.float32)
    point_mask = np.zeros(max_points, dtype=np.float32)
    grid_y, grid_x = np.mgrid[0:hm_size, 0:hm_size].astype(np.float32)
    for k in range(point_count):
        center_x = coords_01[k, 0] * (hm_size - 1)
        center_y = coords_01[k, 1] * (hm_size - 1)
        dist2 = (grid_x - center_x) ** 2 + (grid_y - center_y) ** 2
        heatmap[k] = np.exp(-dist2 / (2.0 * sigma * sigma))
        point_mask[k] = 1.0
    return heatmap, point_mask


def soft_argmax(heatmap, beta):
    """Differentiable integral regression from heatmaps to 0-1 coordinates.

    Args:
        heatmap: N x K x H x W heatmap logits.
        beta: Softmax temperature; larger values sharpen the distribution.

    Returns:
        N x K x 2 tensor in 0-1 (x, y) order.
    """
    n, k, h, w = heatmap.shape
    flat = heatmap.reshape(n, k, -1)
    prob = F.softmax(flat * beta, dim=-1).reshape(n, k, h, w)
    xs = torch.linspace(0, 1, w, device=heatmap.device, dtype=heatmap.dtype)
    ys = torch.linspace(0, 1, h, device=heatmap.device, dtype=heatmap.dtype)
    expected_x = (prob.sum(dim=2) * xs).sum(dim=-1)
    expected_y = (prob.sum(dim=3) * ys).sum(dim=-1)
    return torch.stack([expected_x, expected_y], dim=-1)


def predict_keypoints_v2(model, images, task_ids, num_points, hm_size, beta,
                         no_tta_tasks, force_no_tta=False):
    """Return soft-argmax coordinates in 0-1, with per-task flip TTA.

    Args:
        model: Heatmap regression network.
        images: N x 3 x H x W input tensor.
        task_ids: Task id per sample.
        num_points: Number of keypoint channels (max points across tasks).
        hm_size: Heatmap grid side length.
        beta: Softmax temperature.
        no_tta_tasks: Set of task ids for which flip TTA is disabled.
        force_no_tta: If True, disable TTA for every task.

    Returns:
        N x K x 2 tensor in 0-1 (x, y).
    """
    pred = torch.zeros(
        images.shape[0], num_points, 2,
        device=images.device, dtype=images.dtype,
    )
    for tid in set(task_ids):
        indices = [i for i, t in enumerate(task_ids) if t == tid]
        idx = torch.as_tensor(indices, device=images.device)
        imgs = images[idx]
        use_tta = not force_no_tta and tid not in no_tta_tasks
        heatmap1 = model(imgs)
        if use_tta:
            heatmap2 = torch.flip(model(torch.flip(imgs, dims=[3])), dims=[3])
            heatmap = (heatmap1 + heatmap2) / 2.0
        else:
            heatmap = heatmap1
        heatmap = F.interpolate(
            heatmap, size=(hm_size, hm_size), mode="bilinear", align_corners=False
        )
        pred[idx] = soft_argmax(heatmap, beta)
    return pred


def coords_error(pred_01, gt_01, point_counts):
    """Accumulate pixel absolute error and coordinate count for real points.

    Args:
        pred_01: N x K x 2 predicted coordinates in 0-1.
        gt_01: N x K x 2 ground-truth coordinates in 0-1.
        point_counts: Number of real keypoints per sample.

    Returns:
        Tuple (total absolute error in pixels, total coordinate count).
    """
    pred = pred_01 * 255.0
    gt = gt_01 * 255.0
    total_error = 0.0
    total_coords = 0
    for i, pc in enumerate(point_counts):
        n_pts = int(pc)
        total_error += float((pred[i, :n_pts] - gt[i, :n_pts]).abs().sum().item())
        total_coords += n_pts * 2
    return total_error, total_coords


@torch.no_grad()
def evaluate(model, val_loader, device, num_points, hm_size, beta,
             no_tta_tasks, force_no_tta=False):
    """Compute per-task and task-mean MAE with the official protocol.

    Args:
        model: Heatmap regression network.
        val_loader: Validation loader.
        device: Compute device.
        num_points: Number of keypoint channels (max points across tasks).
        hm_size: Heatmap grid side length.
        beta: Softmax temperature.
        no_tta_tasks: Set of task ids for which flip TTA is disabled.
        force_no_tta: If True, disable TTA for every task.

    Returns:
        Tuple (per-task report DataFrame, task-mean MAE).
    """
    model.eval()
    task_error = defaultdict(float)
    task_coords = defaultdict(int)
    task_samples = defaultdict(int)
    for images, _, _, coords_gt, task_ids, point_counts in val_loader:
        images = images.to(device)
        coords_gt = coords_gt.to(device)
        pred = predict_keypoints_v2(
            model, images, task_ids, num_points, hm_size, beta,
            no_tta_tasks, force_no_tta,
        )
        for tid in set(task_ids):
            indices = [i for i, t in enumerate(task_ids) if t == tid]
            idx = torch.as_tensor(indices, device=device)
            pc = [point_counts[i] for i in indices]
            error, n_coords = coords_error(pred[idx], coords_gt[idx], pc)
            task_error[tid] += error
            task_coords[tid] += n_coords
            task_samples[tid] += len(indices)

    rows = []
    for tid in sorted(task_error):
        rows.append({
            "Task ID": tid,
            "Task Name": "Regression",
            "Samples": task_samples[tid],
            "MAE (pixels)": task_error[tid] / task_coords[tid],
        })
    report = pd.DataFrame(rows)
    return report, float(report["MAE (pixels)"].mean())


def build_model(decoder_name, encoder, max_points):
    """Build an smp heatmap segmentation model.

    Args:
        decoder_name: 'fpn' or 'unet'.
        encoder: Encoder name (e.g. 'resnet50', 'efficientnet-b4').
        max_points: Number of output heatmap channels.

    Returns:
        An smp model.
    """
    if decoder_name == "fpn":
        return smp.FPN(
            encoder_name=encoder, encoder_weights="imagenet",
            in_channels=3, classes=max_points,
        )
    if decoder_name == "unet":
        return smp.Unet(
            encoder_name=encoder, encoder_weights="imagenet",
            in_channels=3, classes=max_points,
        )
    raise ValueError(f"Unknown decoder: {decoder_name}")


def parse_task_list(raw):
    """Parse a comma-separated task id list; empty string gives an empty set."""
    return set(t.strip() for t in raw.split(",") if t.strip())


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--dataset-root", default="data")
    parser.add_argument("--output-dir", default="outputs")
    parser.add_argument("--encoder", default="resnet50")
    parser.add_argument("--decoder", choices=["fpn", "unet"], default="fpn")
    parser.add_argument("--epochs", type=int, default=100)
    parser.add_argument("--batch-size", type=int, default=16)
    parser.add_argument("--encoder-lr", type=float, default=1e-4)
    parser.add_argument("--freeze-epochs", type=int, default=0)
    parser.add_argument("--hm-size", type=int, default=64)
    parser.add_argument("--sigma", type=float, default=2.0)
    parser.add_argument("--beta", type=float, default=50.0)
    parser.add_argument("--w-coord", type=float, default=1.0)
    parser.add_argument("--w-hm", type=float, default=1.0)
    parser.add_argument("--flip-p", type=float, default=0.5)
    parser.add_argument("--no-flip-tasks", default="REG_03",
                        help="Comma-separated task ids that never flip during training.")
    parser.add_argument("--no-tta-tasks", default="REG_03",
                        help="Comma-separated task ids that never use flip TTA.")
    parser.add_argument("--no-tta", action="store_true",
                        help="Disable flip TTA for every task.")
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    set_seed(args.seed)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    root = Path(args.dataset_root)
    out_dir = Path(args.output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    no_flip_tasks = parse_task_list(args.no_flip_tasks)
    no_tta_tasks = parse_task_list(args.no_tta_tasks)

    train_set = RegHeatmapDatasetV2(
        root / "train.npz", training=True, hm_size=args.hm_size,
        sigma=args.sigma, no_flip_tasks=no_flip_tasks, flip_p=args.flip_p,
    )
    val_set = RegHeatmapDatasetV2(
        root / "val.npz", training=False, hm_size=args.hm_size,
        sigma=args.sigma, no_flip_tasks=no_flip_tasks, flip_p=args.flip_p,
    )
    train_loader = DataLoader(
        train_set, batch_size=args.batch_size, shuffle=True,
        num_workers=4, pin_memory=True,
    )
    val_loader = DataLoader(
        val_set, batch_size=args.batch_size, shuffle=False,
        num_workers=4, pin_memory=True,
    )

    model = build_model(args.decoder, args.encoder, train_set.max_points).to(device)
    decoder_lr = args.encoder_lr * 10.0
    optimizer = torch.optim.AdamW([
        {"params": model.encoder.parameters(), "lr": args.encoder_lr},
        {"params": list(model.decoder.parameters())
                  + list(model.segmentation_head.parameters()), "lr": decoder_lr},
    ])
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(
        optimizer, T_max=args.epochs, eta_min=1e-6
    )

    print(
        f"[Config] encoder={args.encoder} decoder={args.decoder} seed={args.seed} "
        f"epochs={args.epochs} encoder_lr={args.encoder_lr} decoder_lr={decoder_lr} "
        f"hm_size={args.hm_size} sigma={args.sigma} beta={args.beta} "
        f"no_flip_tasks={sorted(no_flip_tasks)} "
        f"no_tta_tasks={sorted(no_tta_tasks)} global_no_tta={args.no_tta}"
    )

    best_mae = float("inf")
    for epoch in range(1, args.epochs + 1):
        model.train()
        encoder_trainable = epoch > args.freeze_epochs
        for param in model.encoder.parameters():
            param.requires_grad = encoder_trainable

        train_loss = 0.0
        n_samples = 0
        for images, heatmap_gt, point_mask, coords_gt, _, _ in tqdm(
            train_loader, desc=f"Heatmap v2 Epoch {epoch}/{args.epochs} [Train]"
        ):
            images = images.to(device)
            heatmap_gt = heatmap_gt.to(device)
            point_mask = point_mask.to(device)
            coords_gt = coords_gt.to(device)

            pred_full = model(images)
            pred_hm = F.interpolate(
                pred_full, size=(args.hm_size, args.hm_size),
                mode="bilinear", align_corners=False,
            )
            pred_coords = soft_argmax(pred_hm, args.beta)

            hm_mask = point_mask[:, :, None, None]
            heatmap_loss = ((pred_hm - heatmap_gt) ** 2 * hm_mask).sum() / (
                hm_mask.sum() * args.hm_size * args.hm_size
            ).clamp_min(1.0)

            coord_mask = point_mask[:, :, None]
            coord_loss = ((pred_coords - coords_gt).abs() * coord_mask).sum() / (
                coord_mask.sum() * 2
            ).clamp_min(1.0)

            loss = args.w_coord * coord_loss + args.w_hm * heatmap_loss
            optimizer.zero_grad()
            loss.backward()
            optimizer.step()

            train_loss += loss.item() * len(images)
            n_samples += len(images)
        train_loss /= n_samples

        report, mean_mae = evaluate(
            model, val_loader, device, val_set.max_points,
            args.hm_size, args.beta,
            no_tta_tasks, force_no_tta=args.no_tta,
        )
        print(f"\n--- Epoch {epoch} Regression Validation Report ---")
        print(report.to_string(index=False))
        print(f"Mean MAE: {mean_mae:.2f} px (train loss={train_loss:.4f})")

        if mean_mae < best_mae:
            best_mae = mean_mae
            torch.save({
                "model_state_dict": model.state_dict(),
                "max_points": train_set.max_points,
                "best_mae": best_mae,
                "encoder_name": f"{args.encoder}_heatmap",
                "arch": "reg_heatmap_v2",
                "decoder": args.decoder,
                "hm_size": args.hm_size,
                "sigma": args.sigma,
                "beta": args.beta,
                "no_flip_tasks": sorted(no_flip_tasks),
                "no_tta_tasks": sorted(no_tta_tasks),
                "task_id_to_num_points": train_set.task_id_to_num_points,
            }, out_dir / "best_reg_heatmap_model.pth")
            report.to_csv(out_dir / "validation_reg_heatmap_best.csv", index=False)
            print(f"Saved best heatmap v2 model (mean MAE={best_mae:.2f} px)")

        scheduler.step()

    print(f"Training done. Best mean MAE: {best_mae:.2f} pixels")
    print("Top-3 leaderboard target: MAE <= 3.92.")


if __name__ == "__main__":
    main()

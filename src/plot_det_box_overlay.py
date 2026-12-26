"""Overlay predicted detection boxes on the raw validation images.

For every detection task the worst scoring samples are selected and the
ground-truth box is drawn in green while the predicted box is drawn in red.
The script saves one combined grid and one image per task. Model loading and
the optional horizontal-flip TTA are self-contained, so the script only
depends on the model and dataset modules that ship in the final code pack.

Usage:
    python plot_det_box_overlay.py \
        --weights outputs/resnet50_det_centernet_s42/best_det_model.pth
    python plot_det_box_overlay.py --weights <w> --no-tta --per-task 3
"""
from __future__ import annotations

import argparse
from collections import defaultdict
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.patches as patches
import matplotlib.pyplot as plt
import numpy as np
import torch
from torch.utils.data import DataLoader

from train_detection_fpn import DetFPNDataset, DetFPNNet, box_iou_np

IMG = 256


def load_det_model(weights: str, device: torch.device):
    """Load a detection checkpoint and build the matching network.

    Args:
        weights: Path to the detection checkpoint.
        device: Device on which the model is placed.

    Returns:
        A tuple of the model, its type label, and the normalization name.
    """
    checkpoint = torch.load(weights, map_location="cpu")
    encoder_name = str(checkpoint.get("encoder_name", ""))
    if "centernet" in encoder_name:
        from train_detection_centernet import DetCenterNetNet

        model = DetCenterNetNet.from_checkpoint(checkpoint).to(device)
        model_type = "FPN-CenterNet"
    elif "fpn" in encoder_name:
        model = DetFPNNet.from_checkpoint(checkpoint).to(device)
        model_type = "FPN(per-task)"
    else:
        from model_factory import MultiTaskModelFactory

        model = MultiTaskModelFactory.from_checkpoint(checkpoint).to(device)
        model_type = "GAP"
    model.load_state_dict(checkpoint["model_state_dict"], strict=False)
    model.eval()
    norm = str(checkpoint.get("norm", "imagenet"))
    return model, model_type, norm


def predict_boxes(model, images: torch.Tensor, task_ids, use_flip: bool):
    """Run task-grouped inference and return boxes in the original order.

    Args:
        model: Detection network.
        images: Normalized input batch [B, 3, H, W].
        task_ids: Task identifier for every sample.
        use_flip: Whether to average predictions with a horizontal-flip view.

    Returns:
        Tensor [B, 4] of normalized xyxy boxes.
    """
    total = images.shape[0]
    ordered = [None] * total
    for task_id in sorted(set(task_ids)):
        mask = [i for i, tid in enumerate(task_ids) if tid == task_id]
        sub = images[mask]
        first = model(sub, task_id)[:, :4]
        if use_flip:
            flipped = model(torch.flip(sub, dims=[3]), task_id)[:, :4]
            flipped_back = torch.stack(
                [
                    1.0 - flipped[:, 2],
                    flipped[:, 1],
                    1.0 - flipped[:, 0],
                    flipped[:, 3],
                ],
                dim=1,
            )
            boxes = (first + flipped_back) / 2.0
        else:
            boxes = first
        for local_index, batch_index in enumerate(mask):
            ordered[batch_index] = boxes[local_index].clamp(0.0, 1.0)
    return torch.stack(ordered)


def draw_sample(ax, image: np.ndarray, gt: np.ndarray, pred: np.ndarray,
                iou: float, task_id: str, show_legend: bool) -> None:
    """Draw one image with its ground-truth and predicted boxes.

    Args:
        ax: Matplotlib axes to draw on.
        image: Raw uint8 image.
        gt: Ground-truth normalized box.
        pred: Predicted normalized box.
        iou: IoU between the two boxes.
        task_id: Task identifier used in the subtitle.
        show_legend: Whether to add the legend on this axes.
    """
    ax.imshow(image)
    for box, color, label in (
        (gt, "lime", "GT"),
        (pred, "red", "Pred"),
    ):
        x1, y1, x2, y2 = box * IMG
        rect = patches.Rectangle(
            (x1, y1),
            max(0.0, x2 - x1),
            max(0.0, y2 - y1),
            linewidth=2,
            edgecolor=color,
            facecolor="none",
        )
        ax.add_patch(rect)
        ax.scatter([(x1 + x2) / 2], [(y1 + y2) / 2], c=color, s=18)
    ax.set_title(f"{task_id}  IoU={iou:.2f}", fontsize=10)
    ax.set_xticks([])
    ax.set_yticks([])
    if show_legend:
        ax.legend(
            handles=[
                patches.Patch(edgecolor="lime", facecolor="none", label="GT"),
                patches.Patch(edgecolor="red", facecolor="none", label="Pred"),
            ],
            loc="upper right",
            fontsize=8,
        )


def main() -> None:
    """Parse arguments, run inference, and save the overlay figures."""
    parser = argparse.ArgumentParser()
    parser.add_argument("--dataset-root", default="data")
    parser.add_argument("--weights", required=True)
    parser.add_argument("--batch-size", type=int, default=16)
    parser.add_argument("--per-task", type=int, default=4)
    parser.add_argument(
        "--mode",
        choices=["worst", "all"],
        default="worst",
        help="Select the worst samples or every sample for a task.",
    )
    parser.add_argument(
        "--no-tta",
        action="store_true",
        help="Disable horizontal-flip TTA and use the single-view prediction.",
    )
    parser.add_argument(
        "--out",
        default="outputs/figures/det_box_overlay.png",
        help="Combined output image path.",
    )
    args = parser.parse_args()

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    use_flip = not args.no_tta
    model, model_type, norm = load_det_model(args.weights, device)
    val_set = DetFPNDataset(
        Path(args.dataset_root) / "val.npz", training=False, norm=norm
    )
    val_loader = DataLoader(
        val_set,
        batch_size=args.batch_size,
        shuffle=False,
        num_workers=4,
        pin_memory=True,
    )
    print(
        f"Model type: {model_type} | weights: {args.weights} | "
        f"flip TTA: {use_flip} | norm: {norm}"
    )

    records = defaultdict(list)
    global_index = 0
    with torch.no_grad():
        for images, bboxes, task_ids in val_loader:
            boxes = predict_boxes(model, images.to(device), task_ids, use_flip).cpu()
            for local_index, task_id in enumerate(task_ids):
                gt = bboxes[local_index].numpy()
                pred = boxes[local_index].numpy()
                records[task_id].append(
                    {
                        "row": global_index,
                        "gt": gt,
                        "pred": pred,
                        "iou": box_iou_np(gt, pred),
                    }
                )
                global_index += 1

    task_ids = sorted(records.keys())
    selected = {}
    for task_id in task_ids:
        task_records = sorted(records[task_id], key=lambda item: item["iou"])
        if args.mode == "worst":
            task_records = task_records[: args.per_task]
        selected[task_id] = task_records

    out_path = Path(args.out)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    per_task_dir = out_path.parent / out_path.stem
    per_task_dir.mkdir(parents=True, exist_ok=True)

    columns = max(len(items) for items in selected.values())
    fig, axes = plt.subplots(
        len(task_ids), columns, figsize=(4 * columns, 4 * len(task_ids)),
        squeeze=False,
    )
    for row_index, task_id in enumerate(task_ids):
        task_fig, task_ax = plt.subplots(1, len(selected[task_id]),
                                         figsize=(4 * len(selected[task_id]), 4),
                                         squeeze=False)
        for column_index, record in enumerate(selected[task_id]):
            image = val_set.images[record["row"]]
            kwargs = dict(
                image=image,
                gt=record["gt"],
                pred=record["pred"],
                iou=record["iou"],
                task_id=task_id,
                show_legend=(row_index == 0 and column_index == 0),
            )
            draw_sample(axes[row_index][column_index], **kwargs)
            draw_sample(task_ax[0][column_index], **kwargs)
        for empty_column in range(len(selected[task_id]), columns):
            axes[row_index][empty_column].axis("off")

        task_fig.tight_layout()
        task_file = per_task_dir / f"{task_id}.png"
        task_fig.savefig(task_file, dpi=120, bbox_inches="tight")
        plt.close(task_fig)
        print(f"Saved per-task overlay to {task_file}")

    fig.suptitle("Detection boxes: GT (green) vs Pred (red)", fontsize=13)
    fig.tight_layout(rect=[0, 0, 1, 0.97])
    fig.savefig(out_path, dpi=120, bbox_inches="tight")
    print(f"Saved combined overlay to {out_path}")


if __name__ == "__main__":
    main()

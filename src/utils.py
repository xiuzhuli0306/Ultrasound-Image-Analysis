"""
Training losses, validation metrics, logging helpers and reproducibility.
"""

from __future__ import annotations

import random
from collections import defaultdict

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import torch.nn.functional as F
from sklearn.metrics import accuracy_score, f1_score
from tqdm import tqdm

from model_factory import decode_detection


def set_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def parameter_counts(model: nn.Module) -> tuple[int, int]:
    total = sum(parameter.numel() for parameter in model.parameters())
    trainable = sum(parameter.numel() for parameter in model.parameters() if parameter.requires_grad)
    return total, trainable


class DetectionLoss(nn.Module):
    """
    One-box detection loss for the official and lightweight baselines.
    """

    def __init__(self, box_weight: float = 8.0):
        super().__init__()
        self.box_weight = box_weight

    def forward(self, predictions: torch.Tensor, targets: torch.Tensor) -> torch.Tensor:
        box_loss = F.l1_loss(predictions[:, :4], targets)
        object_loss = F.binary_cross_entropy_with_logits(
            predictions[:, 4], torch.ones_like(predictions[:, 4])
        )
        return object_loss + self.box_weight * box_loss


class DiceLoss(nn.Module):
    """
    Multiclass soft Dice loss, excluding background from the average.
    """

    def forward(self, logits: torch.Tensor, targets: torch.Tensor) -> torch.Tensor:
        classes = logits.shape[1]
        probabilities = torch.softmax(logits, dim=1)
        one_hot = F.one_hot(targets.long(), classes).permute(0, 3, 1, 2).float()
        intersection = (probabilities[:, 1:] * one_hot[:, 1:]).sum((0, 2, 3))
        denominator = probabilities[:, 1:].sum((0, 2, 3)) + one_hot[:, 1:].sum((0, 2, 3))
        return 1.0 - ((2.0 * intersection + 1e-6) / (denominator + 1e-6)).mean()


def box_iou(true_box: np.ndarray, pred_box: np.ndarray) -> float:
    top_left = np.maximum(true_box[:2], pred_box[:2])
    bottom_right = np.minimum(true_box[2:], pred_box[2:])
    intersection = np.prod(np.maximum(bottom_right - top_left, 0.0))
    true_area = np.prod(np.maximum(true_box[2:] - true_box[:2], 0.0))
    pred_area = np.prod(np.maximum(pred_box[2:] - pred_box[:2], 0.0))
    union = true_area + pred_area - intersection
    return 0.0 if union <= 1e-12 else float(intersection / union)


def validation_report(model, loader, device, task_configs) -> tuple[pd.DataFrame, float]:
    """
    Return the champion-style report and checkpoint selection score.
    """
    model.eval()
    task_meta = {item["task_id"]: item for item in task_configs}
    values = defaultdict(lambda: defaultdict(list))

    with torch.no_grad():
        for batch in tqdm(loader, desc="Validation"):
            images = batch["image"].to(device, non_blocking=True)
            for task_id in sorted(set(batch["task_id"])):
                indices = [i for i, value in enumerate(batch["task_id"]) if value == task_id]
                labels = torch.stack([batch["label"][i] for i in indices]).to(device)
                outputs = model(images[indices], task_id)
                task_name = task_meta[task_id]["task_name"]
                values[task_id]["samples"].append(len(indices))

                if task_name == "classification":
                    true = labels.cpu().numpy()
                    predicted = outputs.argmax(1).cpu().numpy()
                    values[task_id]["accuracy"].append(accuracy_score(true, predicted))
                    values[task_id]["f1"].append(f1_score(true, predicted, average="macro", zero_division=0))
                elif task_name == "segmentation":
                    predictions = outputs.argmax(1)
                    class_count = outputs.shape[1]
                    true_oh = F.one_hot(labels.long(), class_count)[..., 1:]
                    pred_oh = F.one_hot(predictions.long(), class_count)[..., 1:]
                    denominator = true_oh.sum() + pred_oh.sum()
                    dice = (2 * (true_oh * pred_oh).sum() + 1e-6) / (denominator + 1e-6)
                    values[task_id]["dice"].append(float(dice))
                elif task_name == "Regression":
                    values[task_id]["mae"].append(float(torch.abs(outputs - labels).mean()))
                elif task_name == "detection":
                    boxes, _ = decode_detection(outputs)
                    for true, pred in zip(labels.cpu().numpy(), boxes.cpu().numpy()):
                        values[task_id]["iou"].append(box_iou(true, pred))

    rows = []
    for task_id in sorted(task_meta):
        item = values[task_id]
        sample_count = int(sum(item["samples"]))
        if sample_count == 0:
            raise RuntimeError(f"Validation contains no samples for {task_id}")
        task_name = task_meta[task_id]["task_name"]
        row = {"Task ID": task_id, "Task Name": task_name, "Samples": sample_count}
        if task_name == "classification":
            row["Accuracy"] = float(np.mean(item["accuracy"]))
            row["F1-Score"] = float(np.mean(item["f1"]))
        elif task_name == "segmentation":
            row["Dice"] = float(np.mean(item["dice"]))
        elif task_name == "Regression":
            row["MAE (pixels)"] = float(np.mean(item["mae"])) * 256.0
        else:
            row["IoU"] = float(np.mean(item["iou"]))
        rows.append(row)
    frame = pd.DataFrame(rows)
    # Preserve the champion recipe: regression MAE is reported but does not
    # enter checkpoint selection because it has the opposite direction.
    selection_columns = [name for name in ("Accuracy", "F1-Score", "Dice", "IoU") if name in frame]
    selection_score = float(frame[selection_columns].mean().mean())
    return frame, selection_score


def wandb_metrics(epoch, learning_rate, train_losses, report, selection_score, task_configs):
    task_types = {item["task_id"]: item["task_name"] for item in task_configs}
    result = {"epoch": epoch, "learning_rate": learning_rate, "val/selection_score": selection_score}
    all_losses = []
    for task_id, losses in train_losses.items():
        mean_loss = float(np.mean(losses))
        result[f"train/task_loss/{task_id}"] = mean_loss
        all_losses.extend(losses)
    result["train/loss"] = float(np.mean(all_losses))
    for _, row in report.iterrows():
        task_id = row["Task ID"]
        for key, value in row.items():
            if key not in {"Task ID", "Task Name", "Samples"} and pd.notna(value):
                result[f"val/{task_types[task_id]}/{task_id}/{key}"] = float(value)
    return result

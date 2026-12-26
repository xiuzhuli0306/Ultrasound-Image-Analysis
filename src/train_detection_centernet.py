"""Detection option 1: Center Heatmap + Size Regression (CenterNet-style),
standalone training script.

Implemented following Detection option 1 in the instructor's "Modification
Directions.pdf", and coexists with the existing option 2 (Spatial Soft-Argmax)
without affecting it:
  - Keep ResNet50 + FPN; the encoder is unchanged;
  - DET_01 (large objects with fixed positions) keeps the existing GAP/GMP
    global head;
  - DET_02/03 (medium/small and tiny objects with scattered positions) switch
    to the CenterNet spatial head:
        FPN -> Spatial Conv Head -> Center Heatmap (1ch) + Offset (2ch)
                                    + W/H (2ch)
    * Center: place a 2D Gaussian on the grid point of the GT center on the
      feature map and use the CenterNet penalty-reduced focal loss for dense
      spatial supervision (whereas soft-argmax only gives one expected scalar,
      the Gaussian heatmap has an explicit target at every spatial location,
      with sharper peaks and less tendency toward multi-modality);
    * Sub-pixel: the offset branch regresses the continuous intra-grid offset
      of the center (0-1), removing the stride8 quantization error;
    * Size: the W/H branch directly regresses the normalized width and height
      (sigmoid) of the object at each spatial location, sampled at the center
      position -> the size is tied to the object location, replacing the
      previous GAP global size regression and directly targeting the high
      mAP50 / low mAP75 issue (accurate centers, coarse sizes);
    * Width/height Smooth L1 plus an auxiliary CIoU (computed from predicted
      boxes sampled at the GT center grid, keeping the whole path
      differentiable).

The output format is fully compatible with the instructor's
decode_detection: [B, 5], first four columns sigmoid boxes (xyxy, 0-1), fifth
column the objectness logit (converted back from the heatmap peak probability).
Therefore verify_det.py / test_inference.py / the mAP convention all remain
unchanged; only the model loader needs to recognize "centernet" in encoder_name
and build this model.

Usage:
    python train_detection_centernet.py \
        --output-dir outputs/resnet50_det_centernet_s42 --seed 42 --epochs 300
"""
from __future__ import annotations

import argparse
import math
from collections import defaultdict
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import DataLoader
from torchvision.models import resnet50, ResNet50_Weights
from tqdm import tqdm

from dataset import read_task_configurations
from utils import set_seed
from train_detection_fpn import (
    DetFPNDataset,
    load_backbone_weights,
    DetectionLossCIoU,
    box_iou_np,
    detection_maps,
)

# --------------------------------------------------------------------------- #
# Gaussian heatmap targets (CenterNet utilities)
# --------------------------------------------------------------------------- #
def gaussian2d(shape: tuple[int, int], sigma: float = 1.0) -> np.ndarray:
    """Return a 2D Gaussian kernel with the given (height, width) shape."""
    m, n = (shape[0] - 1) / 2.0, (shape[1] - 1) / 2.0
    y, x = np.ogrid[-m:m + 1, -n:n + 1]
    h = np.exp(-(x * x + y * y) / (2.0 * sigma * sigma))
    h[h < np.finfo(h.dtype).eps * h.max()] = 0
    return h


def gaussian_radius(det_size: tuple[float, float], min_overlap: float = 0.7) -> float:
    """CenterNet Gaussian radius so that a box of det_size keeps min_overlap IoU."""
    height, width = det_size
    a1 = 1.0
    b1 = height + width
    c1 = width * height * (1.0 - min_overlap) / (1.0 + min_overlap)
    a2 = 4.0
    b2 = 2.0 * (height + width)
    c2 = (1.0 - min_overlap) * width * height
    a3 = 4.0 * min_overlap
    b3 = -2.0 * min_overlap * (height + width)
    c3 = (min_overlap - 1.0) * width * height
    # Reference: MMDetection / CornerNet gaussian_radius. r1/r2 take the minus
    # root (positive b), r3 has a negative b and takes the plus root.
    sq1 = np.sqrt(max(0.0, b1 * b1 - 4.0 * a1 * c1))
    sq2 = np.sqrt(max(0.0, b2 * b2 - 4.0 * a2 * c2))
    sq3 = np.sqrt(max(0.0, b3 * b3 - 4.0 * a3 * c3))
    r1 = (b1 - sq1) / (2.0 * a1)
    r2 = (b2 - sq2) / (2.0 * a2)
    r3 = (b3 + sq3) / (2.0 * a3)
    return max(0.0, min(r1, r2, r3))


def draw_gaussian(heatmap: np.ndarray, center: tuple[int, int], radius: int) -> np.ndarray:
    """Draw a Gaussian blob (peak value 1) on a single-channel heatmap in place."""
    diameter = 2 * radius + 1
    sigma = diameter / 6.0
    g = gaussian2d((diameter, diameter), sigma)
    x, y = int(center[0]), int(center[1])
    height, width = heatmap.shape
    left, right = min(x, radius), min(width - x, radius + 1)
    top, bottom = min(y, radius), min(height - y, radius + 1)
    if right <= 0 or bottom <= 0 or top < 0 or left < 0:
        return heatmap
    masked = heatmap[y - top:y + bottom, x - left:x + right]
    masked_g = g[radius - top:radius + bottom, radius - left:radius + right]
    if masked.shape == masked_g.shape:
        np.maximum(masked, masked_g, out=masked)
    return heatmap


def build_centernet_targets(bboxes: torch.Tensor, f_h: int, f_w: int,
                            min_overlap: float = 0.7) -> dict:
    """Build heatmap / offset / size targets for a batch of single-object boxes.

    Args:
        bboxes: [B,4] normalized xyxy ground-truth boxes.
        f_h, f_w: feature map height and width.
        min_overlap: IoU threshold used to size the Gaussian radius.

    Returns:
        Dict with heatmap [B,1,H,W], offset [B,2,H,W], size [B,2,H,W], center mask
        [B,1,H,W] and integer center indices [B,2] ordered as (iy, ix).
    """
    b = int(bboxes.shape[0])
    heatmap = np.zeros((b, 1, f_h, f_w), dtype=np.float32)
    offset = np.zeros((b, 2, f_h, f_w), dtype=np.float32)
    size = np.zeros((b, 2, f_h, f_w), dtype=np.float32)
    center_mask = np.zeros((b, 1, f_h, f_w), dtype=np.float32)
    centers = np.zeros((b, 2), dtype=np.int64)

    for i in range(b):
        x1, y1, x2, y2 = [float(v) for v in bboxes[i]]
        x1, y1, x2, y2 = max(0.0, x1), max(0.0, y1), min(1.0, x2), min(1.0, y2)
        cx, cy = (x1 + x2) / 2.0, (y1 + y2) / 2.0
        ww, hh = max(1e-4, x2 - x1), max(1e-4, y2 - y1)
        cx_f, cy_f = cx * f_w, cy * f_h
        ix = int(np.clip(np.floor(cx_f), 0, f_w - 1))
        iy = int(np.clip(np.floor(cy_f), 0, f_h - 1))
        centers[i] = (iy, ix)

        offset[i, 0, iy, ix] = np.clip(cx_f - ix, 0.0, 1.0)
        offset[i, 1, iy, ix] = np.clip(cy_f - iy, 0.0, 1.0)
        size[i, 0, iy, ix] = np.clip(ww, 0.0, 1.0)
        size[i, 1, iy, ix] = np.clip(hh, 0.0, 1.0)
        center_mask[i, 0, iy, ix] = 1.0

        w_cells, h_cells = max(1e-3, ww * f_w), max(1e-3, hh * f_h)
        radius = max(1, int(gaussian_radius((h_cells, w_cells), min_overlap)))
        draw_gaussian(heatmap[i, 0], (ix, iy), radius)

    return {
        "heatmap": torch.from_numpy(heatmap),
        "offset": torch.from_numpy(offset),
        "size": torch.from_numpy(size),
        "mask": torch.from_numpy(center_mask),
        "centers": torch.from_numpy(centers),
    }


# --------------------------------------------------------------------------- #
# CenterNet spatial head
# --------------------------------------------------------------------------- #
def _conv_block(channels: int, out_channels: int) -> nn.Sequential:
    """A 3x3 conv block with GroupNorm + ReLU, followed by a 1x1 predictor."""
    return nn.Sequential(
        nn.Conv2d(channels, channels, 3, padding=1),
        nn.GroupNorm(32, channels),
        nn.ReLU(inplace=True),
        nn.Conv2d(channels, out_channels, 1),
    )


class CenterNetHead(nn.Module):
    """Center heatmap + sub-pixel offset + per-location size regression head."""

    def __init__(self, channels: int):
        super().__init__()
        self.heatmap = _conv_block(channels, 1)
        self.offset = _conv_block(channels, 2)
        self.size = _conv_block(channels, 2)
        # CenterNet trick: bias the heatmap predictor so the initial sigmoid peak
        # is ~0.1, avoiding a flood of background focal loss at the very start.
        nn.init.constant_(self.heatmap[-1].bias, -2.19)

    def forward(self, feat: torch.Tensor):
        """Return raw (heatmap logits, offset logits, size logits), all spatial maps."""
        return self.heatmap(feat), self.offset(feat), self.size(feat)


# --------------------------------------------------------------------------- #
# Network: shared ResNet50+FPN, GAP head for DET_01, CenterNet heads for DET_02/03
# --------------------------------------------------------------------------- #
class DetCenterNetNet(nn.Module):
    def __init__(self, det_task_ids: list[str], centernet_task_ids: list[str],
                 fpn_channels: int = 256, backbone: str = "imagenet",
                 head_dropout: float = 0.2, radimagenet_path: str | None = None,
                 use_p2: bool = False):
        super().__init__()
        self.det_task_ids = list(det_task_ids)
        self.centernet_task_ids = list(centernet_task_ids)
        self.centernet_set = set(self.centernet_task_ids)
        C = fpn_channels
        self.fpn_channels = C
        self.backbone_source = backbone
        self.use_p2 = use_p2

        backbone50 = resnet50(weights=None)
        if backbone == "imagenet":
            backbone50 = resnet50(weights=ResNet50_Weights.DEFAULT)
        else:
            load_backbone_weights(backbone50, backbone, radimagenet_path)
        self.stem = nn.Sequential(
            backbone50.conv1, backbone50.bn1, backbone50.relu, backbone50.maxpool
        )
        self.layer1 = backbone50.layer1
        self.layer2 = backbone50.layer2  # C3
        self.layer3 = backbone50.layer3  # C4
        self.layer4 = backbone50.layer4  # C5

        self.lat3 = nn.Conv2d(512, C, 1)
        self.lat4 = nn.Conv2d(1024, C, 1)
        self.lat5 = nn.Conv2d(2048, C, 1)
        self.smooth3 = nn.Conv2d(C, C, 3, padding=1)
        self.smooth4 = nn.Conv2d(C, C, 3, padding=1)
        self.smooth5 = nn.Conv2d(C, C, 3, padding=1)
        if use_p2:
            self.lat2 = nn.Conv2d(256, C, 1)
            self.smooth2 = nn.Conv2d(C, C, 3, padding=1)

        self.shared_conv = nn.Sequential(
            nn.Conv2d(C, C, 3, padding=1),
            nn.GroupNorm(32, C),
            nn.ReLU(inplace=True),
            nn.Conv2d(C, C, 3, padding=1),
            nn.GroupNorm(32, C),
            nn.ReLU(inplace=True),
        )
        self.gap = nn.AdaptiveAvgPool2d(1)
        self.gmp = nn.AdaptiveMaxPool2d(1)
        self.head_dropout = nn.Dropout(head_dropout)

        # GAP/GMP head for fixed-position tasks (DET_01).
        self.gap_task_ids = [t for t in self.det_task_ids if t not in self.centernet_set]
        self.gap_heads = nn.ModuleDict({
            tid: nn.Sequential(
                nn.Linear(C * 2, 256),
                nn.ReLU(inplace=True),
                nn.Linear(256, 5),
            )
            for tid in self.gap_task_ids
        })
        # CenterNet spatial heads for scattered / small targets (DET_02/03).
        self.centernet_heads = nn.ModuleDict({
            tid: CenterNetHead(C) for tid in self.centernet_task_ids
        })

    def _fpn(self, x: torch.Tensor):
        x = self.stem(x)
        c2 = self.layer1(x)
        c3 = self.layer2(c2)
        c4 = self.layer3(c3)
        c5 = self.layer4(c4)
        p5 = self.smooth5(self.lat5(c5))
        p4 = self.smooth4(
            self.lat4(c4) + F.interpolate(p5, size=c4.shape[-2:], mode="nearest")
        )
        p3 = self.smooth3(
            self.lat3(c3) + F.interpolate(p4, size=c3.shape[-2:], mode="nearest")
        )
        p2 = None
        if self.use_p2:
            p2 = self.smooth2(
                self.lat2(c2) + F.interpolate(p3, size=c2.shape[-2:], mode="nearest")
            )
        return p2, p3, p4, p5

    def extract_feature(self, images: torch.Tensor) -> torch.Tensor:
        """Run the backbone + FPN and return the shared localization feature."""
        p2, p3, _, _ = self._fpn(images)
        return self.shared_conv(p2 if self.use_p2 else p3)

    @staticmethod
    def _decode_centernet(hm_logits: torch.Tensor, off_logits: torch.Tensor,
                          wh_logits: torch.Tensor) -> torch.Tensor:
        """Decode raw head maps into [B,5] boxes (sigmoid xyxy + objectness logit)."""
        batch, _, f_h, f_w = hm_logits.shape
        hm_prob = torch.sigmoid(hm_logits)[:, 0].view(batch, -1)        # B, H*W
        peak, idx = hm_prob.max(dim=1)
        iy = idx // f_w
        ix = idx % f_w
        ar = torch.arange(batch, device=hm_logits.device)

        off_prob = torch.sigmoid(off_logits)
        wh_prob = torch.sigmoid(wh_logits)
        off_x = off_prob[ar, 0, iy, ix]
        off_y = off_prob[ar, 1, iy, ix]
        ww = wh_prob[ar, 0, iy, ix]
        hh = wh_prob[ar, 1, iy, ix]

        cx = (ix.to(off_x.dtype) + off_x) / float(f_w)
        cy = (iy.to(off_y.dtype) + off_y) / float(f_h)
        x1 = (cx - ww / 2.0).clamp(0.0, 1.0)
        y1 = (cy - hh / 2.0).clamp(0.0, 1.0)
        x2 = (cx + ww / 2.0).clamp(0.0, 1.0)
        y2 = (cy + hh / 2.0).clamp(0.0, 1.0)
        peak = peak.clamp(1e-6, 1.0 - 1e-6)
        obj_logit = torch.log(peak / (1.0 - peak))
        return torch.stack([x1, y1, x2, y2, obj_logit], dim=1)

    def _gap_box(self, feat: torch.Tensor, task_id: str) -> torch.Tensor:
        """GAP/GMP global head output as [B,5] (sigmoid xyxy + objectness logit)."""
        gap = self.gap(feat).flatten(1)
        gmp = self.gmp(feat).flatten(1)
        pooled = self.head_dropout(torch.cat([gap, gmp], dim=1))
        raw = self.gap_heads[task_id](pooled)
        return torch.cat([torch.sigmoid(raw[:, :4]), raw[:, 4:]], dim=1)

    def forward(self, images: torch.Tensor, task_id: str) -> torch.Tensor:
        """Return [B,5] prediction for a task; compatible with decode_detection."""
        feat = self.extract_feature(images)
        if task_id in self.centernet_set:
            hm_logits, off_logits, wh_logits = self.centernet_heads[task_id](feat)
            return self._decode_centernet(hm_logits, off_logits, wh_logits)
        return self._gap_box(feat, task_id)

    @classmethod
    def from_checkpoint(cls, checkpoint: dict):
        tcs = checkpoint["task_configurations"]
        det_ids = [c["task_id"] for c in tcs if c["task_name"] == "detection"]
        return cls(
            det_ids,
            centernet_task_ids=list(checkpoint.get("centernet_task_ids", [])),
            fpn_channels=int(checkpoint.get("fpn_channels", 256)),
            backbone="none",
            head_dropout=float(checkpoint.get("head_dropout", 0.2)),
            use_p2=bool(checkpoint.get("use_p2", False)),
        )


# --------------------------------------------------------------------------- #
# Loss: CenterNet focal heatmap + offset L1 + size L1 + CIoU auxiliary
# --------------------------------------------------------------------------- #
class CenterNetLoss(nn.Module):
    def __init__(self, hm_weight: float = 1.0, off_weight: float = 1.0,
                 size_weight: float = 2.0, iou_weight: float = 2.0,
                 kind: str = "ciou", min_overlap: float = 0.7):
        super().__init__()
        self.hm_weight = hm_weight
        self.off_weight = off_weight
        self.size_weight = size_weight
        self.iou_weight = iou_weight
        self.kind = kind
        self.min_overlap = min_overlap

    @staticmethod
    def _heatmap_focal(hm_logits: torch.Tensor, hm_gt: torch.Tensor,
                       alpha: float = 2.0, beta: float = 4.0) -> torch.Tensor:
        """CenterNet penalty-reduced focal loss for a sigmoid heatmap."""
        pred = torch.sigmoid(hm_logits).clamp(1e-6, 1.0 - 1e-6)
        pos = hm_gt.eq(1.0)
        neg = ~pos
        pos_loss = -(((1.0 - pred) ** alpha) * torch.log(pred))[pos].sum()
        neg_loss = -((pred ** alpha) * ((1.0 - hm_gt) ** beta)
                     * torch.log(1.0 - pred))[neg].sum()
        num_pos = pos.sum().clamp(min=1.0)
        return (pos_loss + neg_loss) / num_pos

    @staticmethod
    def _masked_l1(pred: torch.Tensor, target: torch.Tensor,
                   mask: torch.Tensor) -> torch.Tensor:
        """Average L1 over the center locations indicated by mask."""
        denom = mask.sum().clamp(min=1.0)
        return (mask * torch.abs(pred - target)).sum() / denom

    def _ciou_box(self, boxes_pred: torch.Tensor, targets: torch.Tensor) -> torch.Tensor:
        """CIoU (or GIoU) loss between normalized xyxy boxes (per-sample mean)."""
        px1, py1, px2, py2 = boxes_pred[:, 0], boxes_pred[:, 1], boxes_pred[:, 2], boxes_pred[:, 3]
        tx1, ty1, tx2, ty2 = targets[:, 0], targets[:, 1], targets[:, 2], targets[:, 3]
        pw = (px2 - px1).clamp(min=1e-6)
        ph = (py2 - py1).clamp(min=1e-6)
        tw = (tx2 - tx1).clamp(min=1e-6)
        th = (ty2 - ty1).clamp(min=1e-6)
        pred_area = pw * ph
        target_area = tw * th
        ix1, iy1 = torch.max(px1, tx1), torch.max(py1, ty1)
        ix2, iy2 = torch.min(px2, tx2), torch.min(py2, ty2)
        inter = (ix2 - ix1).clamp(min=0) * (iy2 - iy1).clamp(min=0)
        union = pred_area + target_area - inter
        iou = inter / (union + 1e-7)

        cx1, cy1 = torch.min(px1, tx1), torch.min(py1, ty1)
        cx2, cy2 = torch.max(px2, tx2), torch.max(py2, ty2)
        enc_area = (cx2 - cx1) * (cy2 - cy1)
        if self.kind == "giou":
            metric = iou - (enc_area - union) / (enc_area + 1e-7)
        else:
            diag_sq = (cx2 - cx1) ** 2 + (cy2 - cy1) ** 2
            pcx, pcy = (px1 + px2) / 2.0, (py1 + py2) / 2.0
            tcx, tcy = (tx1 + tx2) / 2.0, (ty1 + ty2) / 2.0
            center_sq = (pcx - tcx) ** 2 + (pcy - tcy) ** 2
            v = (4.0 / (math.pi ** 2)) * (torch.atan(tw / th) - torch.atan(pw / ph)) ** 2
            alpha = v / (1.0 - iou + v + 1e-7)
            metric = iou - center_sq / (diag_sq + 1e-7) - alpha * v
        return 1.0 - metric.mean()

    def forward(self, hm_logits, off_logits, wh_logits, targets, f_h, f_w):
        """Compute the total CenterNet loss for one task's mini-batch."""
        tgt = build_centernet_targets(targets.detach(), f_h, f_w, self.min_overlap)
        tgt = {k: (v.to(hm_logits.device) if torch.is_tensor(v) else v)
               for k, v in tgt.items()}
        hm_gt = tgt["heatmap"]
        off_gt = tgt["offset"]
        wh_gt = tgt["size"]
        mask = tgt["mask"]
        centers = tgt["centers"]                      # [B,2] (iy, ix)

        hm_loss = self._heatmap_focal(hm_logits, hm_gt)
        off_prob = torch.sigmoid(off_logits)
        wh_prob = torch.sigmoid(wh_logits)
        off_loss = self._maskedl1(off_prob, off_gt, mask)
        wh_loss = self._masked_l1(wh_prob, wh_gt, mask)

        # Differentiable box assembled at the GT center grid (teacher forcing).
        ar = torch.arange(hm_logits.shape[0], device=hm_logits.device)
        iy, ix = centers[:, 0], centers[:, 1]
        off_x = off_prob[ar, 0, iy, ix]
        off_y = off_prob[ar, 1, iy, ix]
        ww = wh_prob[ar, 0, iy, ix]
        hh = wh_prob[ar, 1, iy, ix]
        cx = (ix.to(off_x.dtype) + off_x) / float(f_w)
        cy = (iy.to(off_y.dtype) + off_y) / float(f_h)
        x1 = (cx - ww / 2.0).clamp(0.0, 1.0)
        y1 = (cy - hh / 2.0).clamp(0.0, 1.0)
        x2 = (cx + ww / 2.0).clamp(0.0, 1.0)
        y2 = (cy + hh / 2.0).clamp(0.0, 1.0)
        boxes_pred = torch.stack([x1, y1, x2, y2], dim=1)
        iou_loss = self._ciou_box(boxes_pred, targets)

        total = (self.hm_weight * hm_loss
                 + self.off_weight * off_loss
                 + self.size_weight * wh_loss
                 + self.iou_weight * iou_loss)
        return total, {
            "hm": float(hm_loss.item()),
            "off": float(off_loss.item()),
            "wh": float(wh_loss.item()),
            "iou": float(iou_loss.item()),
        }


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--dataset-root", default="data")
    parser.add_argument("--output-dir", default="outputs/resnet50_det_centernet")
    parser.add_argument("--epochs", type=int, default=100)
    parser.add_argument("--batch-size", type=int, default=16)
    parser.add_argument("--lr", type=float, default=1e-4)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--fpn-channels", type=int, default=256)
    parser.add_argument("--head-dropout", type=float, default=0.2)
    parser.add_argument("--use-p2", action="store_true",
                        help="Localize on P2/stride4 (64x64) instead of P3/stride8 (32x32).")
    parser.add_argument("--backbone", choices=["imagenet", "radimagenet", "none"],
                        default="imagenet")
    parser.add_argument("--radimagenet-path", default="pretrained/RadImageNet_ResNet50.pt")
    parser.add_argument("--loss", choices=["ciou", "giou"], default="ciou")
    parser.add_argument("--hm-weight", type=float, default=1.0)
    parser.add_argument("--off-weight", type=float, default=1.0)
    parser.add_argument("--size-weight", type=float, default=2.0)
    parser.add_argument("--iou-weight", type=float, default=2.0)
    parser.add_argument("--hm-min-overlap", type=float, default=0.7,
                        help="Gaussian radius IoU threshold; lower (e.g. 0.5) "
                             "widens the heatmap blob for tiny targets.")
    parser.add_argument("--unfreeze-epoch", type=int, default=10)
    args = parser.parse_args()

    set_seed(args.seed)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    out_dir = Path(args.output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    root = Path(args.dataset_root)
    det_norm = "radimagenet" if args.backbone == "radimagenet" else "imagenet"
    train_set = DetFPNDataset(root / "train.npz", training=True, norm=det_norm)
    val_set = DetFPNDataset(root / "val.npz", training=False, norm=det_norm)
    print(f"Detection samples: train={len(train_set)}, val={len(val_set)}")
    train_loader = DataLoader(train_set, batch_size=args.batch_size, shuffle=True,
                              num_workers=4, pin_memory=True)
    val_loader = DataLoader(val_set, batch_size=args.batch_size, shuffle=False,
                            num_workers=4, pin_memory=True)

    task_configs = read_task_configurations(root / "train.npz")
    det_task_ids = [c["task_id"] for c in task_configs if c["task_name"] == "detection"]
    # Same head assignment rule as the spatial variant: fixed-position tasks stay
    # on the GAP head, scattered small targets use the CenterNet head.
    centernet_task_ids = sorted(train_set.spatial_task_ids)
    print(f"Detection tasks: {det_task_ids}")
    print(f"CenterNet head (heatmap+offset+size): {centernet_task_ids}; "
          f"GAP head: {sorted(set(det_task_ids) - set(centernet_task_ids))}")
    print(f"Backbone: {args.backbone} (norm={det_norm}); "
          f"localization level: {'P2/stride4(64x64)' if args.use_p2 else 'P3/stride8(32x32)'}")

    model = DetCenterNetNet(
        det_task_ids, centernet_task_ids, fpn_channels=args.fpn_channels,
        backbone=args.backbone, head_dropout=args.head_dropout,
        radimagenet_path=args.radimagenet_path, use_p2=args.use_p2,
    ).to(device)

    encoder_prefixes = ("stem.", "layer1.", "layer2.", "layer3.", "layer4.")
    encoder_params, new_params = [], []
    for name, p in model.named_parameters():
        (encoder_params if name.startswith(encoder_prefixes) else new_params).append(p)
    for p in encoder_params:
        p.requires_grad = False

    optimizer = torch.optim.AdamW([
        {"params": encoder_params, "lr": args.lr},
        {"params": new_params, "lr": args.lr * 10},
    ])
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(
        optimizer, T_max=args.epochs, eta_min=1e-6
    )
    gap_criterion = DetectionLossCIoU(box_weight=8.0, iou_weight=4.0, kind=args.loss)
    centernet_criterion = CenterNetLoss(
        hm_weight=args.hm_weight, off_weight=args.off_weight,
        size_weight=args.size_weight, iou_weight=args.iou_weight, kind=args.loss,
        min_overlap=args.hm_min_overlap,
    )

    best_map = -1.0
    for epoch in range(1, args.epochs + 1):
        if epoch == args.unfreeze_epoch:
            for p in encoder_params:
                p.requires_grad = True
            print("Unfroze encoder for fine-tuning")

        model.train()
        train_loss, n_samples = 0.0, 0
        part_sums = {"hm": 0.0, "off": 0.0, "wh": 0.0, "iou": 0.0, "n": 0}
        for images, bboxes, task_ids in tqdm(
            train_loader, desc=f"Det-CenterNet Epoch {epoch}/{args.epochs} [Train]"
        ):
            images = images.to(device)
            bboxes = bboxes.to(device)
            optimizer.zero_grad()
            batch_loss = 0.0
            for tid in set(task_ids):
                mask = [i for i, t in enumerate(task_ids) if t == tid]
                sub_images = images[mask]
                sub_boxes = bboxes[mask]
                if tid in model.centernet_set:
                    feat = model.extract_feature(sub_images)
                    hm_logits, off_logits, wh_logits = model.centernet_heads[tid](feat)
                    f_h, f_w = hm_logits.shape[-2:]
                    loss, parts = centernet_criterion(
                        hm_logits, off_logits, wh_logits, sub_boxes, f_h, f_w
                    )
                    for k in ("hm", "off", "wh", "iou"):
                        part_sums[k] += parts[k] * len(mask)
                    part_sums["n"] += len(mask)
                else:
                    box = model(sub_images, tid)
                    loss = gap_criterion(box, sub_boxes)
                loss.backward()
                batch_loss += loss.item() * len(mask)
            optimizer.step()
            train_loss += batch_loss
            n_samples += len(images)
        train_loss /= n_samples
        if part_sums["n"] > 0:
            pn = part_sums["n"]
            print(f"  [CenterNet] hm={part_sums['hm']/pn:.4f} off={part_sums['off']/pn:.4f} "
                  f"wh={part_sums['wh']/pn:.4f} iou={part_sums['iou']/pn:.4f}")

        model.eval()
        task_iou = defaultdict(list)
        all_iou = []
        task_samples = defaultdict(int)
        with torch.no_grad():
            for images, bboxes, task_ids in val_loader:
                images = images.to(device)
                for tid in set(task_ids):
                    mask = [i for i, t in enumerate(task_ids) if t == tid]
                    output = model(images[mask], tid).cpu()
                    boxes = output[:, :4]
                    for j, mi in enumerate(mask):
                        pred = boxes[j].clamp(0, 1).numpy()
                        gt = bboxes[mi].numpy()
                        iou = box_iou_np(gt, pred)
                        task_iou[tid].append(iou)
                        all_iou.append(iou)
                        task_samples[tid] += 1

        rows = []
        for tid in sorted(task_iou.keys()):
            vals = np.asarray(task_iou[tid])
            m50, m75, m5095 = detection_maps(vals)
            rows.append({
                "Task ID": tid, "Samples": task_samples[tid],
                "IoU": float(vals.mean()),
                "mAP50": m50, "mAP75": m75, "mAP50_95": m5095,
            })
        report = pd.DataFrame(rows)
        g50, g75, g5095 = detection_maps(np.asarray(all_iou))
        task_mean_map = float(report["mAP50_95"].mean())

        print(f"\n--- Epoch {epoch} Detection-CenterNet Validation ---")
        print(report.to_string(index=False))
        print(f"[Global] mAP50={g50:.4f}  mAP75={g75:.4f}  mAP50:95={g5095:.4f}  "
              f"(mean IoU={np.mean(all_iou):.4f})")
        print(f"[Task mean] mAP50:95={task_mean_map:.4f}  Train loss={train_loss:.4f}")

        if task_mean_map > best_map:
            best_map = task_mean_map
            torch.save({
                "model_state_dict": model.state_dict(),
                "task_configurations": task_configs,
                "encoder_name": "resnet50_fpn_centernet",
                "backbone": args.backbone,
                "norm": det_norm,
                "use_p2": args.use_p2,
                "fpn_channels": args.fpn_channels,
                "head_dropout": args.head_dropout,
                "centernet_task_ids": centernet_task_ids,
                "best_task_mean_map5095": best_map,
                "model_input_size": 256,
            }, out_dir / "best_det_model.pth")
            report.to_csv(out_dir / "validation_det_best.csv", index=False)
            print(f"Saved best det model (task-mean mAP50:95={best_map:.4f})")

        scheduler.step()

    print(f"Training done. Best task-mean mAP50:95={best_map:.4f}")


if __name__ == "__main__":
    main()

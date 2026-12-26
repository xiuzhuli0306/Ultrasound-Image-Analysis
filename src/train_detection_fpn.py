"""Standalone detection training: ResNet50 + FPN + per-task independent spatial
localization heads, L1 + CIoU.

EDA diagnostics (det_eda.py) reveal very large object-scale differences across
the three detection tasks:
  DET_01 large objects (area ~0.11, fixed positions), DET_02 medium/small
  objects (area ~0.033, scattered positions), DET_03 tiny objects (area ~0.009,
  only 1/12 of DET_01).
Train-versus-validation diagnostics (verify_det.py --split train) show:
  train DET_02/03 mAP50 already reach 0.81/0.74, but validation only 0.12/0.11
  -> severe overfitting, not underfitting (the architecture is capable; it is
  the generalization that fails).
Key fixes in this version:
1. **Geometric augmentation (image and bbox transformed in strict sync)**:
   horizontal flip + translation/scale/small-angle rotation, diversifying the
   position, scale and angle of small objects so the model cannot memorize their
   fixed training-set positions;
2. Dropout before the localization head inputs to suppress overfitting;
3. FPN fuses C3/C4/C5; localization is on P3 (stride 8), preserving spatial
   structure (GAP + GMP dual pooling);
4. Independent localization MLP per task, each learning its own size/position
   prior;
5. CIoU loss (overlap + center distance + aspect ratio); the encoder is frozen
   for the first several epochs;
6. Validation reports mAP50/mAP75/mAP50:95; the model is selected by task-mean
   mAP50:95.

The output format is compatible with the instructor's decode_detection: [B, 5],
first four columns sigmoid boxes (xyxy, 0-1), fifth column the objectness logit.

Usage:
    python train_detection_fpn.py \
        --output-dir outputs/resnet50_det_fpn_aug --epochs 300
"""
from __future__ import annotations

import argparse
import math
from collections import defaultdict
from pathlib import Path

import albumentations as A
import cv2
import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import torch.nn.functional as F
from albumentations.pytorch import ToTensorV2
from torch.utils.data import DataLoader, Dataset
from torchvision.models import resnet50, ResNet50_Weights
from tqdm import tqdm

from dataset import _load_arrays, read_task_configurations
from utils import set_seed

MEAN = (0.485, 0.456, 0.406)
STD = (0.229, 0.224, 0.225)
# Official RadImageNet preprocessing: (x - 127.5) / 127.5 -> [-1, 1], equivalent
# to mean = std = 0.5.
RAD_MEAN = (0.5, 0.5, 0.5)
RAD_STD = (0.5, 0.5, 0.5)


def norm_params(name: str):
    """Return (mean, std). RadImageNet uses [-1, 1]; all other backbones use
    standard ImageNet normalization."""
    if name == "radimagenet":
        return RAD_MEAN, RAD_STD
    return MEAN, STD


# --------------------------------------------------------------------------- #
# Data: geometric augmentation (image and bbox transformed in sync)
# --------------------------------------------------------------------------- #
class DetFPNDataset(Dataset):
    """Loads detection samples only. Applies translation/scale/rotation geometric
    augmentation during training and transforms the bbox in sync."""

    def __init__(self, npz_path: Path, training: bool, norm: str = "imagenet"):
        arrays = _load_arrays(npz_path, require_gt=True)
        self.norm = norm
        task_configs = read_task_configurations(npz_path)
        det_task_ids = {c["task_id"] for c in task_configs if c["task_name"] == "detection"}
        index_to_task_id = [c["task_id"] for c in task_configs]
        task_indices = arrays["task_indices"]
        det_mask = np.array(
            [index_to_task_id[int(idx)] in det_task_ids for idx in task_indices]
        )
        self.images = arrays["images"][det_mask]
        self.det_targets = arrays["detection_targets"]
        self.label_indices = arrays["label_indices"][det_mask]
        sample_task_ids = [index_to_task_id[int(idx)] for idx in task_indices]
        self.sample_task_ids = list(np.array(sample_task_ids)[det_mask])
        self.training = training

        mean, std = norm_params(norm)
        normalize = [A.Normalize(mean, std), ToTensorV2()]
        self.pixel_transform = A.Compose(normalize)
        if training:
            # Task-specific geometric augmentation: first compute the standard
            # deviation of the GT center y per task.
            # Large objects with fixed positions (small cy_std, e.g. DET_01) use
            # flip only, without translation/rotation, to protect their position
            # prior (the previous version applied uniform translation and dropped
            # DET_01 from 0.725 to 0.617);
            # medium/small objects with scattered positions (DET_02/03) use strong
            # translation/scale/rotation, with a higher upper scale limit to cover
            # larger validation objects (DET_02 val area is about 1.4x the train
            # area).
            bbox_params = A.BboxParams(
                format="pascal_voc", label_fields=["labels"], min_visibility=0.25,
            )
            pixel_aug = [
                A.RandomBrightnessContrast(p=0.5),
                A.GaussNoise(std_range=(0.01, 0.05), p=0.2),
                A.GaussianBlur(blur_limit=(3, 5), p=0.1),
            ]

            def make_transform(geo_params):
                ops = [A.HorizontalFlip(p=0.5)]
                if geo_params is not None:
                    ops.append(A.ShiftScaleRotate(**geo_params))
                return A.Compose(ops + pixel_aug + normalize, bbox_params=bbox_params)

            strong_geo = dict(
                shift_limit=0.12,
                scale_limit=(-0.20, 0.35),
                rotate_limit=10,
                border_mode=cv2.BORDER_CONSTANT,
                p=0.7,
            )
            self.transforms = {}
            self.fixed_task_ids = set()
            self.spatial_task_ids = set()
            for tid in det_task_ids:
                cy_list = []
                for i, stid in enumerate(self.sample_task_ids):
                    if stid == tid:
                        b = self.det_targets[int(self.label_indices[i])]
                        cy_list.append((float(b[1]) + float(b[3])) / 2.0)
                cy_std = float(np.std(cy_list)) if cy_list else 0.0
                fixed = cy_std < 0.05
                self.transforms[tid] = make_transform(None if fixed else strong_geo)
                # Fixed-position tasks keep the GAP head; scattered-position tasks
                # (small objects) use the spatial soft-argmax head.
                if fixed:
                    self.fixed_task_ids.add(tid)
                else:
                    self.spatial_task_ids.add(tid)
                print(f"  [det augment] {tid}: cy_std={cy_std:.3f} -> "
                      f"{'flip-only (fixed position)' if fixed else 'strong-geo (scattered position)'}")
        else:
            self.transforms = {}
            self.fixed_task_ids = set()
            self.spatial_task_ids = set()

    def __len__(self):
        return len(self.images)

    def __getitem__(self, idx):
        image = self.images[idx]
        task_id = self.sample_task_ids[idx]
        bbox = self.det_targets[int(self.label_indices[idx])].astype(np.float32)
        bbox = np.clip(bbox, 0.0, 1.0)
        h, w = image.shape[:2]

        if self.training:
            bbox_px = (bbox * np.array([w, h, w, h], dtype=np.float32)).tolist()
            tr = self.transforms[task_id](image=image, bboxes=[bbox_px], labels=[0])
            new_boxes = tr["bboxes"]
            if new_boxes:
                nb = np.asarray(new_boxes[0], dtype=np.float32)
                nb = np.clip(nb / np.array([w, h, w, h], dtype=np.float32), 0.0, 1.0)
                if nb[2] > nb[0] and nb[3] > nb[1]:
                    image = tr["image"]
                    bbox = nb
                else:
                    image = self.pixel_transform(image=image)["image"]
            else:
                # Geometric augmentation pushed the object out of the frame
                # (rare); fall back to pixel-only augmentation.
                image = self.pixel_transform(image=image)["image"]
        else:
            image = self.pixel_transform(image=image)["image"]

        return image, torch.as_tensor(bbox, dtype=torch.float32), task_id


# --------------------------------------------------------------------------- #
# Model: shared ResNet50 + FPN + convolutional trunk, per-task independent
# localization heads
# --------------------------------------------------------------------------- #
def load_backbone_weights(backbone: nn.Module, source: str, path: str | None = None):
    """Load pretrained weights into a standard torchvision ResNet50 backbone.

    source=imagenet is handled by torchvision; radimagenet reads a local
    .pt/.pth and loads only conv1/bn1/layer1-4 (the fc classification head and
    module./model. prefixes are dropped automatically).
    RadImageNet is a medical-image pretraining across anatomy and modalities
    (CT/MRI/ultrasound), closer to ultrasound speckle texture and soft tissue
    than ImageNet; covering 11 anatomical regions, it is not tied to a single
    organ and fits multi-region data.
    """
    if source in ("imagenet", "none"):
        return
    if source != "radimagenet":
        raise ValueError(f"Unknown backbone source: {source}")
    if not path:
        raise ValueError("--radimagenet-path must not be empty")
    ck = torch.load(path, map_location="cpu")
    if isinstance(ck, dict):
        for key in ("state_dict", "model", "model_state_dict"):
            if key in ck and isinstance(ck[key], dict):
                ck = ck[key]
                break
    sd = {}
    for k, v in ck.items():
        nk = k
        for pre in ("module.", "model."):
            if nk.startswith(pre):
                nk = nk[len(pre):]
        sd[nk] = v
    # Drop the classification head; keep only the convolutional backbone.
    sd = {k: v for k, v in sd.items()
          if not (k.startswith("fc.") or k.startswith("classifier.") or k.startswith("heads."))}
    model_keys = set(backbone.state_dict().keys())
    matched = {k: v for k, v in sd.items() if k in model_keys}
    backbone.load_state_dict(matched, strict=False)
    print(f"[backbone] RadImageNet: matched {len(matched)} backbone weights, "
          f"unmatched (random init) {len(model_keys - set(sd))}, ignored extra {len(sd) - len(matched)}")
    if len(matched) < 200:
        print("[backbone][warning] Too few matched backbone parameters; the weight "
              "format may be incorrect (architecture/naming mismatch). Make sure "
              "the downloaded weights are ResNet50 weights!")


class SpatialLocHead(nn.Module):
    """Spatial soft-argmax localization head (for small objects with scattered
    positions, DET_02/03).

    Center: convolve a single-channel logit map on the P3 spatial feature map,
    apply a temperature-scaled softmax to obtain a location probability
    distribution, and take the expectation over a normalized coordinate grid to
    produce a differentiable continuous center (cx, cy). Compared with GAP/GMP
    global pooling, it retains the spatial information of where the object is in
    the image, giving more accurate localization for small objects.
    Size/confidence: apply global average pooling to the feature map and regress
    (w, h) and the objectness logit (size is a global property, so pooling is
    appropriate).
    The final output matches the GAP head format [B, 5]: first four columns
    0-1 xyxy, fifth column the obj logit.
    """

    def __init__(self, channels: int, temperature: float = 0.1,
                 head_dropout: float = 0.2):
        super().__init__()
        self.temperature = temperature
        self.heatmap = nn.Sequential(
            nn.Conv2d(channels, channels, 3, padding=1),
            nn.GroupNorm(32, channels),
            nn.ReLU(inplace=True),
            nn.Conv2d(channels, 1, 1),
        )
        self.gap = nn.AdaptiveAvgPool2d(1)
        self.dropout = nn.Dropout(head_dropout)
        self.size_obj = nn.Sequential(
            nn.Linear(channels, 128),
            nn.ReLU(inplace=True),
            nn.Linear(128, 3),  # sigmoid(w), sigmoid(h), objectness logit
        )

    def forward(self, feat):
        b, _c, h, w = feat.shape
        hm_logits = self.heatmap(feat).view(b, -1)                 # B, H*W
        prob = torch.softmax(hm_logits / self.temperature, dim=1)
        ys = torch.linspace(0.5 / h, 1.0 - 0.5 / h, h, device=feat.device, dtype=feat.dtype)
        xs = torch.linspace(0.5 / w, 1.0 - 0.5 / w, w, device=feat.device, dtype=feat.dtype)
        grid_y, grid_x = torch.meshgrid(ys, xs, indexing="ij")
        grid_x = grid_x.reshape(-1)
        grid_y = grid_y.reshape(-1)
        cx = (prob * grid_x.unsqueeze(0)).sum(dim=1)
        cy = (prob * grid_y.unsqueeze(0)).sum(dim=1)

        pooled = self.dropout(self.gap(feat).flatten(1))
        size_obj = self.size_obj(pooled)
        ww = torch.sigmoid(size_obj[:, 0])
        hh = torch.sigmoid(size_obj[:, 1])
        obj_logit = size_obj[:, 2]

        x1 = (cx - ww / 2.0).clamp(0.0, 1.0)
        y1 = (cy - hh / 2.0).clamp(0.0, 1.0)
        x2 = (cx + ww / 2.0).clamp(0.0, 1.0)
        y2 = (cy + hh / 2.0).clamp(0.0, 1.0)
        box = torch.stack([x1, y1, x2, y2, obj_logit], dim=1)
        center = torch.stack([cx, cy], dim=1)
        size = torch.stack([ww, hh], dim=1)
        heatmap = prob.view(b, h, w)
        return box, center, size, heatmap


class DetFPNNet(nn.Module):
    def __init__(self, det_task_ids: list[str], fpn_channels: int = 256,
                 backbone: str = "imagenet", head_dropout: float = 0.2,
                 radimagenet_path: str | None = None, use_p2: bool = False,
                 spatial_task_ids: list[str] | None = None,
                 sa_temperature: float = 0.1):
        super().__init__()
        self.det_task_ids = list(det_task_ids)
        C = fpn_channels
        self.fpn_channels = C
        self.backbone_source = backbone
        self.use_p2 = use_p2
        self.spatial_task_ids = list(spatial_task_ids) if spatial_task_ids else []
        self.spatial_set = set(self.spatial_task_ids)

        backbone50 = resnet50(weights=None)
        if backbone == "imagenet":
            backbone50 = resnet50(weights=ResNet50_Weights.DEFAULT)
        else:
            load_backbone_weights(backbone50, backbone, radimagenet_path)
        backbone = backbone50
        self.stem = nn.Sequential(
            backbone.conv1, backbone.bn1, backbone.relu, backbone.maxpool
        )
        self.layer1 = backbone.layer1
        self.layer2 = backbone.layer2  # C3: 32x32 x512
        self.layer3 = backbone.layer3  # C4: 16x16 x1024
        self.layer4 = backbone.layer4  # C5: 8x8 x2048

        self.lat3 = nn.Conv2d(512, C, 1)
        self.lat4 = nn.Conv2d(1024, C, 1)
        self.lat5 = nn.Conv2d(2048, C, 1)
        self.smooth3 = nn.Conv2d(C, C, 3, padding=1)
        self.smooth4 = nn.Conv2d(C, C, 3, padding=1)
        self.smooth5 = nn.Conv2d(C, C, 3, padding=1)
        if use_p2:
            # Defined only in P2 mode so the state_dict of legacy P3 weights stays
            # strictly identical and remains loadable.
            self.lat2 = nn.Conv2d(256, C, 1)    # C2: layer1, stride4, 64x64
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

        # GAP/GMP localization heads: fixed-position tasks (large objects, e.g.
        # DET_01).
        self.task_heads = nn.ModuleDict({
            tid: nn.Sequential(
                nn.Linear(C * 2, 256),
                nn.ReLU(inplace=True),
                nn.Linear(256, 5),
            )
            for tid in self.det_task_ids if tid not in self.spatial_set
        })
        # Spatial soft-argmax localization heads: small objects with scattered
        # positions (e.g. DET_02/03).
        self.spatial_heads = nn.ModuleDict({
            tid: SpatialLocHead(C, temperature=sa_temperature,
                                head_dropout=head_dropout)
            for tid in self.spatial_task_ids
        })

    def _fpn(self, x):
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

    @staticmethod
    def _format(raw: torch.Tensor) -> torch.Tensor:
        return torch.cat([torch.sigmoid(raw[:, :4]), raw[:, 4:]], dim=1)

    def forward_loc(self, images: torch.Tensor, task_id: str):
        """Return (box [B, 5], center [B, 2] | None, size [B, 2] | None,
        heatmap | None).

        Spatial tasks use the soft-argmax head (with center/size/heatmap for the
        spatial loss); fixed tasks use the original GAP/GMP head, with the last
        three items as None.
        """
        p2, p3, _, _ = self._fpn(images)
        # With use_p2, localize on stride4 (64x64) features, where a small object
        # spans 6.7 cells; otherwise stride8 (32x32).
        h = self.shared_conv(p2 if self.use_p2 else p3)
        if task_id in self.spatial_set:
            return self.spatial_heads[task_id](h)
        gap = self.gap(h).flatten(1)
        gmp = self.gmp(h).flatten(1)
        feat = self.head_dropout(torch.cat([gap, gmp], dim=1))
        raw = self.task_heads[task_id](feat)
        return self._format(raw), None, None, None

    def forward(self, images: torch.Tensor, task_id: str):
        box, _, _, _ = self.forward_loc(images, task_id)
        return box

    @classmethod
    def from_checkpoint(cls, checkpoint: dict):
        tcs = checkpoint["task_configurations"]
        det_ids = [c["task_id"] for c in tcs if c["task_name"] == "detection"]
        return cls(
            det_ids,
            fpn_channels=int(checkpoint.get("fpn_channels", 256)),
            backbone="none",
            head_dropout=float(checkpoint.get("head_dropout", 0.2)),
            use_p2=bool(checkpoint.get("use_p2", False)),
            spatial_task_ids=list(checkpoint.get("spatial_task_ids", [])),
            sa_temperature=float(checkpoint.get("sa_temperature", 0.1)),
        )


# --------------------------------------------------------------------------- #
# Losses: object BCE + L1 + CIoU
# --------------------------------------------------------------------------- #
class DetectionLossCIoU(nn.Module):
    def __init__(self, box_weight: float = 8.0, iou_weight: float = 4.0,
                 kind: str = "ciou"):
        super().__init__()
        self.box_weight = box_weight
        self.iou_weight = iou_weight
        self.kind = kind

    def forward(self, pred: torch.Tensor, targets: torch.Tensor) -> torch.Tensor:
        object_loss = F.binary_cross_entropy_with_logits(
            pred[:, 4], torch.ones_like(pred[:, 4])
        )
        pb = pred[:, :4]
        l1_loss = F.l1_loss(pb, targets)

        px1, py1, px2, py2 = pb[:, 0], pb[:, 1], pb[:, 2], pb[:, 3]
        tx1, ty1, tx2, ty2 = targets[:, 0], targets[:, 1], targets[:, 2], targets[:, 3]
        pw = (px2 - px1).clamp(min=1e-6)
        ph = (py2 - py1).clamp(min=1e-6)
        tw = (tx2 - tx1).clamp(min=1e-6)
        th = (ty2 - ty1).clamp(min=1e-6)

        pred_area = pw * ph
        target_area = tw * th
        ix1 = torch.max(px1, tx1)
        iy1 = torch.max(py1, ty1)
        ix2 = torch.min(px2, tx2)
        iy2 = torch.min(py2, ty2)
        inter = (ix2 - ix1).clamp(min=0) * (iy2 - iy1).clamp(min=0)
        union = pred_area + target_area - inter
        iou = inter / (union + 1e-7)

        cx1 = torch.min(px1, tx1)
        cy1 = torch.min(py1, ty1)
        cx2 = torch.max(px2, tx2)
        cy2 = torch.max(py2, ty2)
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

        iou_loss = 1.0 - metric.mean()
        return object_loss + self.box_weight * l1_loss + self.iou_weight * iou_loss


class SpatialDetLoss(nn.Module):
    """Loss for the spatial soft-argmax head: object BCE + center SmoothL1 + size
    SmoothL1 + CIoU.

    The center and size are supervised directly (both the expected soft-argmax
    coordinates and the sigmoid sizes are differentiable), and CIoU on the
    reconstructed boxes constrains the overall shape and overlap (consistent with
    the instructor's "keep CIoU as an auxiliary" guidance).
    """
    def __init__(self, center_weight: float = 4.0, size_weight: float = 2.0,
                 iou_weight: float = 2.0, kind: str = "ciou"):
        super().__init__()
        self.center_weight = center_weight
        self.size_weight = size_weight
        self.iou_weight = iou_weight
        self.kind = kind

    def forward(self, box, center, size, targets):
        object_loss = F.binary_cross_entropy_with_logits(
            box[:, 4], torch.ones_like(box[:, 4])
        )
        tx1, ty1, tx2, ty2 = targets[:, 0], targets[:, 1], targets[:, 2], targets[:, 3]
        tcx, tcy = (tx1 + tx2) / 2.0, (ty1 + ty2) / 2.0
        tw = (tx2 - tx1).clamp(min=1e-6)
        th = (ty2 - ty1).clamp(min=1e-6)
        target_center = torch.stack([tcx, tcy], dim=1)
        target_size = torch.stack([tw, th], dim=1)
        center_loss = F.smooth_l1_loss(center, target_center)
        size_loss = F.smooth_l1_loss(size, target_size)

        px1, py1, px2, py2 = box[:, 0], box[:, 1], box[:, 2], box[:, 3]
        pw = (px2 - px1).clamp(min=1e-6)
        ph = (py2 - py1).clamp(min=1e-6)
        pred_area = pw * ph
        target_area = tw * th
        ix1 = torch.max(px1, tx1)
        iy1 = torch.max(py1, ty1)
        ix2 = torch.min(px2, tx2)
        iy2 = torch.min(py2, ty2)
        inter = (ix2 - ix1).clamp(min=0) * (iy2 - iy1).clamp(min=0)
        union = pred_area + target_area - inter
        iou = inter / (union + 1e-7)

        cx1 = torch.min(px1, tx1)
        cy1 = torch.min(py1, ty1)
        cx2 = torch.max(px2, tx2)
        cy2 = torch.max(py2, ty2)
        enc_area = (cx2 - cx1) * (cy2 - cy1)

        if self.kind == "giou":
            metric = iou - (enc_area - union) / (enc_area + 1e-7)
        else:
            diag_sq = (cx2 - cx1) ** 2 + (cy2 - cy1) ** 2
            pcx, pcy = (px1 + px2) / 2.0, (py1 + py2) / 2.0
            center_sq = (pcx - tcx) ** 2 + (pcy - tcy) ** 2
            v = (4.0 / (math.pi ** 2)) * (torch.atan(tw / th) - torch.atan(pw / ph)) ** 2
            alpha = v / (1.0 - iou + v + 1e-7)
            metric = iou - center_sq / (diag_sq + 1e-7) - alpha * v

        iou_loss = 1.0 - metric.mean()
        return (object_loss
                + self.center_weight * center_loss
                + self.size_weight * size_loss
                + self.iou_weight * iou_loss)


# --------------------------------------------------------------------------- #
# Metrics
# --------------------------------------------------------------------------- #
IOU_THRESHOLDS = np.arange(0.5, 1.0, 0.05)


def box_iou_np(true: np.ndarray, pred: np.ndarray) -> float:
    ix1 = max(true[0], pred[0])
    iy1 = max(true[1], pred[1])
    ix2 = min(true[2], pred[2])
    iy2 = min(true[3], pred[3])
    inter = max(0.0, ix2 - ix1) * max(0.0, iy2 - iy1)
    union = (
        (true[2] - true[0]) * (true[3] - true[1])
        + (pred[2] - pred[0]) * (pred[3] - pred[1])
        - inter
    )
    return 0.0 if union <= 1e-12 else float(inter / union)


def detection_maps(iou_values: np.ndarray):
    iou_values = np.asarray(iou_values, dtype=np.float64)
    # Thresholds 0.5, 0.55, ..., 0.95 (np.arange is float-imprecise; index by
    # position and avoid floats as dict keys).
    hits = [float(np.mean(iou_values >= t)) for t in IOU_THRESHOLDS]
    return hits[0], hits[5], float(np.mean(hits))  # mAP50, mAP75, mAP50:95


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--dataset-root", default="data")
    parser.add_argument("--output-dir", default="outputs")
    parser.add_argument("--epochs", type=int, default=100)
    parser.add_argument("--batch-size", type=int, default=16)
    parser.add_argument("--lr", type=float, default=1e-4)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--fpn-channels", type=int, default=256)
    parser.add_argument("--head-dropout", type=float, default=0.2)
    parser.add_argument("--use-p2", action="store_true",
                        help="Enable the P2/stride4 high-resolution FPN layer (64x64); "
                             "the localization head moves to P2, targeting tiny objects")
    parser.add_argument("--backbone", choices=["imagenet", "radimagenet", "none"],
                        default="imagenet",
                        help="Backbone pretraining: imagenet (default) / radimagenet "
                             "(medical images including ultrasound) / none")
    parser.add_argument("--radimagenet-path", default="pretrained/RadImageNet_ResNet50.pt",
                        help="Path to the RadImageNet ResNet50 weight file (used with "
                             "--backbone radimagenet)")
    parser.add_argument("--box-weight", type=float, default=8.0)
    parser.add_argument("--iou-weight", type=float, default=4.0)
    parser.add_argument("--loss", choices=["ciou", "giou"], default="ciou")
    parser.add_argument("--spatial", action="store_true",
                        help="Enable the Spatial Soft-Argmax localization head for "
                             "DET_02/03 (small objects with scattered positions); "
                             "DET_01 (fixed position) keeps the GAP head")
    parser.add_argument("--sa-temperature", type=float, default=0.1,
                        help="Softmax temperature for the soft-argmax heatmap; smaller "
                             "values give a sharper distribution")
    parser.add_argument("--center-weight", type=float, default=4.0,
                        help="SmoothL1 weight for the spatial head center")
    parser.add_argument("--size-weight", type=float, default=2.0,
                        help="SmoothL1 weight for the spatial head size")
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
    spatial_task_ids = sorted(train_set.spatial_task_ids) if args.spatial else []
    print(f"Detection tasks (independent head per task): {det_task_ids}")
    print(f"Backbone pretraining: {args.backbone} (input normalization: {det_norm}); "
          f"localization level: {'P2/stride4 (64x64, tiny objects)' if args.use_p2 else 'P3/stride8 (32x32)'}; "
          f"geometric augmentation: DET_01 (fixed position) flip only / DET_02/03 "
          f"(scattered positions) Flip+ShiftScaleRotate(shift 0.12, scale [-0.20,0.35], 10deg); "
          f"head_dropout={args.head_dropout}")
    if args.spatial:
        gap_tasks = sorted(set(det_task_ids) - set(spatial_task_ids))
        print(f"Spatial localization heads: {spatial_task_ids} use Spatial Soft-Argmax "
              f"(T={args.sa_temperature}); {gap_tasks} keep the GAP head")

    model = DetFPNNet(
        det_task_ids, fpn_channels=args.fpn_channels,
        backbone=args.backbone, head_dropout=args.head_dropout,
        radimagenet_path=args.radimagenet_path, use_p2=args.use_p2,
        spatial_task_ids=spatial_task_ids, sa_temperature=args.sa_temperature,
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
    criterion = DetectionLossCIoU(
        box_weight=args.box_weight, iou_weight=args.iou_weight, kind=args.loss
    )
    spatial_criterion = SpatialDetLoss(
        center_weight=args.center_weight, size_weight=args.size_weight,
        iou_weight=2.0, kind=args.loss,
    )

    best_map = -1.0
    for epoch in range(1, args.epochs + 1):
        if epoch == args.unfreeze_epoch:
            for p in encoder_params:
                p.requires_grad = True
            print("Unfroze encoder for fine-tuning")

        model.train()
        train_loss, n_samples = 0.0, 0
        for images, bboxes, task_ids in tqdm(
            train_loader, desc=f"Det-FPN Epoch {epoch}/{args.epochs} [Train]"
        ):
            images = images.to(device)
            bboxes = bboxes.to(device)
            optimizer.zero_grad()
            batch_loss = 0.0
            for tid in set(task_ids):
                mask = [i for i, t in enumerate(task_ids) if t == tid]
                output, center, size, _hm = model.forward_loc(images[mask], tid)
                if tid in model.spatial_set:
                    loss = spatial_criterion(output, center, size, bboxes[mask])
                else:
                    loss = criterion(output, bboxes[mask])
                loss.backward()
                batch_loss += loss.item() * len(mask)
            optimizer.step()
            train_loss += batch_loss
            n_samples += len(images)
        train_loss /= n_samples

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

        print(f"\n--- Epoch {epoch} Detection-FPN Validation ---")
        print(report.to_string(index=False))
        print(f"[global/sample summary] mAP50={g50:.4f}  mAP75={g75:.4f}  "
              f"mAP50:95={g5095:.4f}  (mean IoU={np.mean(all_iou):.4f})")
        print(f"[task mean] mAP50:95={task_mean_map:.4f}  (model selection criterion)  "
              f"Train loss={train_loss:.4f}")

        if task_mean_map > best_map:
            best_map = task_mean_map
            torch.save({
                "model_state_dict": model.state_dict(),
                "task_configurations": task_configs,
                "encoder_name": "resnet50_fpn_softargmax" if args.spatial else "resnet50_fpn",
                "backbone": args.backbone,
                "norm": det_norm,
                "use_p2": args.use_p2,
                "fpn_channels": args.fpn_channels,
                "head_dropout": args.head_dropout,
                "spatial_task_ids": spatial_task_ids,
                "sa_temperature": args.sa_temperature,
                "best_task_mean_map5095": best_map,
                "model_input_size": 256,
            }, out_dir / "best_det_model.pth")
            report.to_csv(out_dir / "validation_det_best.csv", index=False)
            print(f"Saved best det model (task-mean mAP50:95={best_map:.4f})")

        scheduler.step()

    print(f"Training done. Best task-mean mAP50:95={best_map:.4f}")


if __name__ == "__main__":
    main()

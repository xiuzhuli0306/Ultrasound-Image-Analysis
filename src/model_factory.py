"""A compact ResNet-18 model with four shared task-type heads."""

from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as F
from torchvision.models import ResNet18_Weights, resnet18


class GlobalHead(nn.Module):
    def __init__(self, channels: int, outputs: int):
        super().__init__()
        self.layers = nn.Sequential(nn.AdaptiveAvgPool2d(1), nn.Flatten(), nn.Linear(channels, outputs))

    def forward(self, features):
        return self.layers(features)


class SegmentationHead(nn.Module):
    def __init__(self, channels: int, classes: int):
        super().__init__()
        self.layers = nn.Sequential(nn.Conv2d(channels, 64, 3, padding=1), nn.ReLU(inplace=True), nn.Conv2d(64, classes, 1))

    def forward(self, features, output_size):
        return F.interpolate(self.layers(features), output_size, mode="bilinear", align_corners=False)


class MultiTaskModelFactory(nn.Module):
    """All sub-tasks of one type share a head; outputs are sliced per task."""

    def __init__(self, encoder_name: str, encoder_weights, task_configs):
        super().__init__()
        if encoder_name != "resnet18":
            raise ValueError("baseline_sample uses resnet18")
        self.encoder_name = encoder_name
        self.task_configs = [dict(item) for item in task_configs]
        self.task_config = {item["task_id"]: item for item in self.task_configs}
        backbone = resnet18(weights=ResNet18_Weights.DEFAULT if encoder_weights else None)
        self.encoder = nn.Sequential(*list(backbone.children())[:-2])
        maximum = lambda name: max(int(item["num_classes"]) for item in self.task_configs if item["task_name"] == name)
        self.heads = nn.ModuleDict({
            "classification": GlobalHead(512, maximum("classification")),
            "segmentation": SegmentationHead(512, maximum("segmentation")),
            "detection": GlobalHead(512, 5),
            "Regression": GlobalHead(512, maximum("Regression") * 2),
        })

    def forward(self, images: torch.Tensor, task_id: str):
        item = self.task_config[task_id]
        task_name, count = item["task_name"], int(item["num_classes"])
        features = self.encoder(images)
        if task_name == "segmentation":
            return self.heads[task_name](features, images.shape[-2:])[:, :count]
        output = self.heads[task_name](features)
        if task_name == "classification":
            return output[:, :count]
        if task_name == "Regression":
            return torch.sigmoid(output[:, : count * 2])
        return torch.cat([torch.sigmoid(output[:, :4]), output[:, 4:]], dim=1)

    @classmethod
    def from_checkpoint(cls, checkpoint):
        return cls("resnet18", None, checkpoint["task_configurations"])


def decode_detection(outputs: torch.Tensor):
    return outputs[:, :4], torch.sigmoid(outputs[:, 4])

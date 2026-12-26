"""NPZ datasets and a sampler that keeps every mini-batch task-homogeneous."""

from __future__ import annotations

import math
import random
from pathlib import Path
from typing import Iterator, Optional

import albumentations as A
import numpy as np
import torch
from torch.utils.data import Dataset, Sampler


def _legacy_task_name(task_type: str) -> str:
    """Keep compatibility with the original code's capitalized Regression name."""
    return "Regression" if task_type == "regression" else task_type


def read_task_configurations(npz_path: str | Path) -> list[dict]:
    with np.load(npz_path, allow_pickle=False) as data:
        required = {"task_ids", "task_types", "task_num_classes"}
        missing = required - set(data.files)
        if missing:
            raise ValueError(f"{npz_path} misses keys: {sorted(missing)}")
        configs = []
        for task_id, task_type, count in zip(
            data["task_ids"], data["task_types"], data["task_num_classes"]
        ):
            configs.append(
                {
                    "task_id": str(task_id),
                    "task_name": _legacy_task_name(str(task_type)),
                    "num_classes": int(count),
                }
            )
    if len({item["task_id"] for item in configs}) != len(configs):
        raise ValueError(f"Duplicate task IDs in {npz_path}")
    return configs


def _load_arrays(npz_path: Path, require_gt: bool) -> dict[str, np.ndarray]:
    with np.load(npz_path, allow_pickle=False) as data:
        arrays = {key: data[key].copy() for key in data.files}
    common = {
        "images",
        "sample_ids",
        "task_indices",
        "task_ids",
        "task_types",
        "task_num_classes",
    }
    gt = {
        "label_indices",
        "classification_targets",
        "segmentation_targets",
        "detection_targets",
        "regression_targets",
        "regression_num_points",
    }
    missing = common - set(arrays)
    if missing:
        raise ValueError(f"{npz_path} misses keys: {sorted(missing)}")
    if require_gt and (gt - set(arrays)):
        raise ValueError(f"{npz_path} has no complete ground truth")
    if not require_gt and (gt & set(arrays)):
        raise ValueError(f"Public test file unexpectedly contains GT: {sorted(gt & set(arrays))}")
    if arrays["images"].dtype != np.uint8 or arrays["images"].ndim != 4:
        raise ValueError(f"images must be uint8 [N,H,W,3] in {npz_path}")
    if len(arrays["images"]) != len(arrays["sample_ids"]):
        raise ValueError(f"Image/sample ID count mismatch in {npz_path}")
    return arrays


class MultiTaskNPZDataset(Dataset):
    """Labeled train/validation dataset."""

    def __init__(
        self,
        npz_path: str | Path,
        transforms: Optional[A.Compose] = None,
        seg_transforms: Optional[A.Compose] = None,
        other_transforms: Optional[A.Compose] = None,
    ):
        self.path = Path(npz_path)
        self.arrays = _load_arrays(self.path, require_gt=True)
        self.transforms = transforms
        self.seg_transforms = seg_transforms
        self.other_transforms = other_transforms
        self.task_configs = read_task_configurations(self.path)
        self.task_ids = [item["task_id"] for item in self.task_configs]
        self.task_names = [item["task_name"] for item in self.task_configs]
        self.sample_task_ids = [self.task_ids[int(i)] for i in self.arrays["task_indices"]]
        print(
            f"Loaded {self.path}: samples={len(self)}, tasks={len(self.task_configs)}, "
            f"image_shape={tuple(self.arrays['images'].shape[1:])}"
        )

    def __len__(self) -> int:
        return len(self.arrays["images"])

    def __getitem__(self, index: int) -> dict:
        task_index = int(self.arrays["task_indices"][index])
        task_id = self.task_ids[task_index]
        task_name = self.task_names[task_index]
        label_index = int(self.arrays["label_indices"][index])
        image = self.arrays["images"][index]

        if task_name == "classification":
            label = int(self.arrays["classification_targets"][label_index])
        elif task_name == "segmentation":
            label = self.arrays["segmentation_targets"][label_index]
        elif task_name == "detection":
            label = self.arrays["detection_targets"][label_index]
        elif task_name == "Regression":
            point_count = int(self.arrays["regression_num_points"][label_index])
            label = self.arrays["regression_targets"][label_index, :point_count].reshape(-1)
        else:
            raise ValueError(f"Unknown task type: {task_name}")

        if self.seg_transforms is not None and self.other_transforms is not None:
            transform = self.seg_transforms if task_name == "segmentation" else self.other_transforms
        else:
            transform = self.transforms
        if transform is not None:
            if task_name == "segmentation":
                transformed = transform(image=image, mask=label)
                image, label = transformed["image"], transformed["mask"]
            else:
                image = transform(image=image)["image"]

        if not isinstance(image, torch.Tensor):
            image = torch.from_numpy(np.ascontiguousarray(image.transpose(2, 0, 1))).float() / 255.0
        if task_name == "classification":
            label_tensor = torch.tensor(label, dtype=torch.long)
        elif task_name == "segmentation":
            label_tensor = label.long() if isinstance(label, torch.Tensor) else torch.as_tensor(np.asarray(label), dtype=torch.long)
        else:
            label_tensor = torch.as_tensor(np.asarray(label), dtype=torch.float32)
        return {"image": image, "label": label_tensor, "task_id": task_id}


class TestNPZDataset(Dataset):
    """Public test dataset; it refuses files containing labels."""

    def __init__(self, npz_path: str | Path, transforms: Optional[A.Compose] = None):
        self.path = Path(npz_path)
        self.arrays = _load_arrays(self.path, require_gt=False)
        self.transforms = transforms
        self.task_configs = read_task_configurations(self.path)
        self.task_ids = [item["task_id"] for item in self.task_configs]
        self.task_names = [item["task_name"] for item in self.task_configs]
        self.image_size = tuple(int(v) for v in self.arrays["image_size"])
        print(f"Loaded public test {self.path}: samples={len(self)}, tasks={len(self.task_configs)}")

    def __len__(self) -> int:
        return len(self.arrays["images"])

    def __getitem__(self, index: int) -> dict:
        task_index = int(self.arrays["task_indices"][index])
        image = self.arrays["images"][index]
        if self.transforms is not None:
            image = self.transforms(image=image)["image"]
        if not isinstance(image, torch.Tensor):
            image = torch.from_numpy(np.ascontiguousarray(image.transpose(2, 0, 1))).float() / 255.0
        return {
            "image": image,
            "sample_id": str(self.arrays["sample_ids"][index]),
            "task_id": self.task_ids[task_index],
            "task_name": self.task_names[task_index],
        }


class MultiTaskUniformSampler(Sampler[list[int]]):
    """Sample task IDs uniformly and emit a single task per mini-batch."""

    def __init__(self, dataset: MultiTaskNPZDataset, batch_size: int):
        self.batch_size = int(batch_size)
        self.indices_by_task: dict[str, list[int]] = {}
        for index, task_id in enumerate(dataset.sample_task_ids):
            self.indices_by_task.setdefault(task_id, []).append(index)
        if self.batch_size <= 0 or not self.indices_by_task:
            raise ValueError("A positive batch size and a non-empty dataset are required")
        self.task_ids = sorted(self.indices_by_task)
        self.steps_per_epoch = math.ceil(len(dataset) / self.batch_size)

    def __iter__(self) -> Iterator[list[int]]:
        pools = {task: values.copy() for task, values in self.indices_by_task.items()}
        cursors = {task: 0 for task in pools}
        for values in pools.values():
            random.shuffle(values)
        for _ in range(self.steps_per_epoch):
            task = random.choice(self.task_ids)
            batch = []
            while len(batch) < self.batch_size:
                values = pools[task]
                cursor = cursors[task]
                if cursor == len(values):
                    random.shuffle(values)
                    cursor = 0
                take = min(self.batch_size - len(batch), len(values) - cursor)
                batch.extend(values[cursor : cursor + take])
                cursors[task] = cursor + take
            yield batch

    def __len__(self) -> int:
        return self.steps_per_epoch


def collate_labeled(batch: list[dict]) -> dict:
    return {
        "image": torch.stack([item["image"] for item in batch]),
        "label": [item["label"] for item in batch],
        "task_id": [item["task_id"] for item in batch],
    }


def collate_test(batch: list[dict]) -> dict:
    return {
        "image": torch.stack([item["image"] for item in batch]),
        "sample_id": [item["sample_id"] for item in batch],
        "task_id": [item["task_id"] for item in batch],
        "task_name": [item["task_name"] for item in batch],
    }

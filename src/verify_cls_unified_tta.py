"""Unified TTA view sweep across heterogeneous classification checkpoints.

Training-free validation on the 205-image validation set. It loads any mix of
two checkpoint families under one evaluation protocol:

  * own checkpoints produced by train_classification_v2.py (GAP / GAP+GMP,
    256 / 320 inputs, plain CrossEntropy recipe);
  * an external production checkpoint produced by the teammate's training
    script (GAP, 256 input, MixUp + label smoothing + EMA recipe). Its
    architecture is identical to a GAP MultiHeadClsModelV2, so the same model
    class is used for every checkpoint.

Four TTA configurations are evaluated per model:

  V2_flip       : main training-size view + its horizontal flip.
  V3_user       : V2_flip + a blurred view (224 down-scale then re-upscale to
                  the model training size), reproducing the current
                  test_inference.py three-view logic.
  V4_native     : main + flip + native 224 + native 288 views, reproducing the
                  teammate four-view production logic.
  V6_flipscales : main + flip + native 224/288, each scale with its own flip.

Per-image probabilities are exported to an .npz for fusion analysis
(verify_cls_fusion.py), and a per-model by per-config F1 table is saved.

Usage:
    python verify_cls_unified_tta.py \
        --weights <external_prod.pth> <own_1.pth> ... <own_n.pth> \
        --out-dir outputs/verify_unified_tta

Note:
    The first --weights entry is treated as the external model (index 0); all
    remaining entries are own models.
"""
from __future__ import annotations

import argparse
import json
from collections import defaultdict
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import torch.nn.functional as F
from sklearn.metrics import f1_score
from torch.utils.data import DataLoader
from tqdm import tqdm

from train_classification_balanced import ClsOnlyDataset, cls_transforms
from train_classification_v2 import MultiHeadClsModelV2

MAX_CLASSES = 8
EXTERNAL_INDEX = 0

CONFIG_VIEWS = {
    "V2_flip": ("main", "main_flip"),
    "V3_user": ("main", "main_flip", "blurred"),
    "V4_native": ("main", "main_flip", "native224", "native288"),
    "V6_flipscales": (
        "main", "main_flip",
        "native224", "native224_flip",
        "native288", "native288_flip",
    ),
}

# Archived four-view validation result of the external production model; used
# as a reproducibility check for the V4_native configuration.
ARCHIVED_EXTERNAL_FOURVIEW = {
    "CLS_01": 0.6493506493506493,
    "CLS_02": 0.6757575757575758,
    "CLS_03": 0.3492063492063492,
    "CLS_04": 0.9401347864939172,
    "CLS_05": 0.4583333333333333,
    "CLS_06": 0.8528174936921783,
    "CLS_07": 0.3,
    "CLS_08": 0.5462962962962963,
    "CLS_09": 1.0,
}
ARCHIVED_EXTERNAL_TASK_MEAN = 0.6413218315700333


def load_model(weight_path: str, device):
    """Load one checkpoint into a MultiHeadClsModelV2.

    Args:
        weight_path: Path to the checkpoint file.
        device: Torch device the model is moved to.

    Returns:
        Tuple of (model, pooling, input_size, metadata, task_id_to_num_classes).
    """
    ckpt = torch.load(weight_path, map_location="cpu")
    tid2nc = ckpt["task_id_to_num_classes"]
    pooling = str(ckpt.get("pooling", "gap"))
    in_size = int(ckpt.get("input_size", 256))
    model = MultiHeadClsModelV2(tid2nc, pooling=pooling)
    try:
        model.load_state_dict(ckpt["model_state_dict"], strict=True)
    except RuntimeError as exc:
        missing, unexpected = model.load_state_dict(
            ckpt["model_state_dict"], strict=False
        )
        print(f"[WARN] strict load failed for {weight_path}: {exc}")
        print(
            f"[WARN] missing={len(missing)} unexpected={len(unexpected)} "
            f"missing sample={missing[:5]} unexpected sample={unexpected[:5]}"
        )
    model.to(device).eval()
    meta_keys = (
        "best_f1", "seed", "use_ema", "aug", "encoder_name",
        "img_size", "sampler", "clahe",
    )
    metadata = {key: ckpt.get(key) for key in meta_keys}
    return model, pooling, in_size, metadata, tid2nc


def build_views(base_imgs: torch.Tensor, in_size: int):
    """Build all TTA views from the 256-base batch for one model.

    Args:
        base_imgs: Preprocessed batch at the native 256 resolution.
        in_size: Training input resolution of this model.

    Returns:
        Dict of named preprocessed view tensors.
    """
    main = base_imgs
    if in_size != base_imgs.shape[-1]:
        main = F.interpolate(
            base_imgs, size=(in_size, in_size),
            mode="bilinear", align_corners=False,
        )
    blurred = F.interpolate(
        base_imgs, size=(224, 224), mode="bilinear", align_corners=False
    )
    blurred = F.interpolate(
        blurred, size=(in_size, in_size), mode="bilinear", align_corners=False
    )
    native224 = F.interpolate(
        base_imgs, size=(224, 224), mode="bilinear", align_corners=False
    )
    native288 = F.interpolate(
        base_imgs, size=(288, 288), mode="bilinear", align_corners=False
    )
    return {
        "main": main,
        "main_flip": torch.flip(main, dims=[3]),
        "blurred": blurred,
        "native224": native224,
        "native224_flip": torch.flip(native224, dims=[3]),
        "native288": native288,
        "native288_flip": torch.flip(native288, dims=[3]),
    }


def task_mean_f1(prob_2d: np.ndarray, task_ids: np.ndarray, labels: np.ndarray):
    """Compute per-task macro F1 and their unweighted mean.

    Args:
        prob_2d: Per-sample probability matrix [n_samples, MAX_CLASSES].
        task_ids: Task identifier of every sample.
        labels: Ground-truth integer label of every sample.

    Returns:
        Tuple of (task_mean_f1, per-task F1 dict).
    """
    per_task = {}
    for tid in sorted(set(task_ids)):
        mask = task_ids == tid
        pred = prob_2d[mask].argmax(axis=1)
        per_task[tid] = float(
            f1_score(labels[mask], pred, average="macro", zero_division=0)
        )
    return float(np.mean(list(per_task.values()))), per_task


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--data-root", default="data")
    parser.add_argument("--weights", nargs="+", required=True)
    parser.add_argument("--batch-size", type=int, default=32)
    parser.add_argument("--num-workers", type=int, default=4)
    parser.add_argument("--out-dir", default="outputs/verify_unified_tta")
    args = parser.parse_args()

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    val_set = ClsOnlyDataset(
        Path(args.data_root) / "val.npz", transform=cls_transforms(False)
    )
    loader = DataLoader(
        val_set, batch_size=args.batch_size, shuffle=False,
        num_workers=args.num_workers, pin_memory=True,
    )

    models, poolings, in_sizes, metas, tags = [], [], [], [], []
    reference_tid2nc = None
    for weight_path in args.weights:
        model, pooling, in_size, metadata, tid2nc = load_model(weight_path, device)
        if reference_tid2nc is None:
            reference_tid2nc = tid2nc
        elif tid2nc != reference_tid2nc:
            raise ValueError(
                f"Task/class configuration mismatch in {weight_path}: "
                f"{tid2nc} vs {reference_tid2nc}"
            )
        models.append(model)
        poolings.append(pooling)
        in_sizes.append(in_size)
        metas.append(metadata)
        tags.append(Path(weight_path).parent.name)
    n_models = len(models)
    config_names = list(CONFIG_VIEWS.keys())
    print(f"Loaded {n_models} checkpoints (first is external):")
    for tag, pooling, in_size, metadata in zip(tags, poolings, in_sizes, metas):
        print(f"  {tag}: pooling={pooling} input_size={in_size} meta={metadata}")

    n_samples = len(val_set)
    all_probs = np.zeros(
        (n_models, len(config_names), n_samples, MAX_CLASSES), dtype=np.float32
    )
    gts_array = np.zeros(n_samples, dtype=np.int64)
    task_array = np.empty(n_samples, dtype=object)

    cursor = 0
    with torch.no_grad():
        for images, labels, task_ids in tqdm(loader, desc="Unified TTA sweep"):
            images = images.to(device)
            batch_size = images.size(0)
            for m_idx, (model, in_size) in enumerate(zip(models, in_sizes)):
                views = build_views(images, in_size)
                for tid in set(task_ids):
                    row_idx = [i for i, t in enumerate(task_ids) if t == tid]
                    view_probs = {
                        view_name: torch.softmax(
                            model(view_tensor[row_idx], tid), dim=1
                        )
                        for view_name, view_tensor in views.items()
                    }
                    for c_idx, view_names in enumerate(CONFIG_VIEWS.values()):
                        stacked = torch.stack(
                            [view_probs[view_name] for view_name in view_names],
                            dim=0,
                        )
                        config_prob = stacked.mean(dim=0)
                        for local_row, global_row in enumerate(row_idx):
                            n_cls = config_prob.size(1)
                            all_probs[
                                m_idx, c_idx, cursor + global_row, :n_cls
                            ] = config_prob[local_row].cpu().numpy()
            for local_row in range(batch_size):
                gts_array[cursor + local_row] = int(labels[local_row])
                task_array[cursor + local_row] = task_ids[local_row]
            cursor += batch_size

    # Sanity check: every stored probability row must sum to one.
    row_sums = all_probs.sum(axis=3)
    if not np.allclose(row_sums, 1.0, atol=1e-4):
        print(
            f"[WARN] probability row sums outside tolerance: "
            f"min={row_sums.min():.4f} max={row_sums.max():.4f}"
        )

    # Per-model by per-config task-mean F1 table.
    summary_rows = []
    detail_store = defaultdict(dict)
    for m_idx, tag in enumerate(tags):
        entity = "external" if m_idx == EXTERNAL_INDEX else f"own_{m_idx}"
        row = {"entity": entity, "tag": tag}
        for c_idx, config_name in enumerate(config_names):
            mean_f1, per_task = task_mean_f1(
                all_probs[m_idx, c_idx], task_array, gts_array
            )
            row[config_name] = round(mean_f1, 4)
            detail_store[(m_idx, config_name)] = per_task
        summary_rows.append(row)

    # Ensembles: own models only and all models. Probabilities are averaged
    # inside each configuration before evaluation.
    for c_idx, config_name in enumerate(config_names):
        own_ensemble = all_probs[1:, c_idx].mean(axis=0)
        all_ensemble = all_probs[:, c_idx].mean(axis=0)
        own_mean, _ = task_mean_f1(own_ensemble, task_array, gts_array)
        all_mean, _ = task_mean_f1(all_ensemble, task_array, gts_array)
        summary_rows.append(
            {"entity": "own_ensemble", "tag": "own_ensemble",
             config_name: round(own_mean, 4)}
        )
        summary_rows.append(
            {"entity": "all_ensemble", "tag": "all_ensemble",
             config_name: round(all_mean, 4)}
        )

    # Re-group the appended ensemble rows so each entity occupies one row.
    table = pd.DataFrame(summary_rows)
    table = table.groupby(["entity", "tag"], as_index=False).first()
    print("\n=== Task-mean macro F1 by model and TTA configuration ===")
    print(table.to_string(index=False))
    table.to_csv(out_dir / "unified_tta_summary.csv", index=False)

    # Reproducibility check against the archived external four-view result.
    external_four = detail_store[(EXTERNAL_INDEX, "V4_native")]
    print("\n=== External model V4_native reproducibility check ===")
    for tid in sorted(external_four):
        archived = ARCHIVED_EXTERNAL_FOURVIEW[tid]
        delta = external_four[tid] - archived
        print(f"  {tid}: current={external_four[tid]:.4f} "
              f"archived={archived:.4f} delta={delta:+.4f}")
    external_mean = float(np.mean(list(external_four.values())))
    print(
        f"  task-mean: current={external_mean:.4f} "
        f"archived={ARCHIVED_EXTERNAL_TASK_MEAN:.4f} "
        f"delta={external_mean - ARCHIVED_EXTERNAL_TASK_MEAN:+.4f}"
    )

    np.savez_compressed(
        out_dir / "cls_unified_tta_probs.npz",
        probs=all_probs,
        gts=gts_array,
        task_ids=np.array(task_array),
        model_tags=np.array(tags),
        configs=np.array(config_names),
        poolings=np.array(poolings),
        in_sizes=np.array(in_sizes),
        val_index=np.arange(n_samples),
    )
    with open(out_dir / "model_metadata.json", "w", encoding="utf-8") as f:
        json.dump(metas, f, indent=2, default=str)

    print(f"\nSaved per-image probabilities -> "
          f"{out_dir / 'cls_unified_tta_probs.npz'}")
    print(f"Saved summary table -> {out_dir / 'unified_tta_summary.csv'}")
    print("Next: run verify_cls_fusion.py on the exported .npz.")


if __name__ == "__main__":
    main()

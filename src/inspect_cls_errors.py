"""Visual inspection of validation mis-classifications for the weak tasks.

The feature analysis showed Case 2: mis-classified validation samples sit
inside the WRONG class's training cluster. Before deciding whether that is
fixable (domain shift / insufficient feature learning) or reflects genuinely
ambiguous / inconsistent labels, the human eye must compare the images.

For each validation error in the target tasks this renders a row:
    [ the validation image (true a -> predicted b) ]
    [ K random training images of the TRUE class a ]
    [ K random training images of the PREDICTED class b ]

Reading guide:
  * The validation image visually matches the TRUE class -> the model is
    extractable/domain-shift issue (it should be learnable, worth more effort).
  * It visually matches the PREDICTED class -> the label boundary is ambiguous
    or the train/val labels are inconsistent; the image-only Bayes ceiling is
    low for that sample, and further model tuning is unlikely to help.
  * It matches nothing (different probe / device / view) -> domain shift;
    augmentation or robustness changes would be required.

Usage:
    python inspect_cls_errors.py
    python inspect_cls_errors.py --weights outputs/convnext_classification_only_tta/best_cls_convnext_model.pth --tasks CLS_03 CLS_05 --k 4
"""
from __future__ import annotations

import argparse
import random
from collections import defaultdict
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

from train_classification_balanced import ClsOnlyDataset
from train_classification_v2 import MultiHeadClsModelV2, cls_transforms_v2


def predict_val(model, val_set, in_size, device, batch_size: int, tta: bool):
    """Return {global val index: predicted class} using flip TTA."""
    loader = DataLoader(
        val_set, batch_size=batch_size, shuffle=False,
        num_workers=4, pin_memory=True,
    )
    predictions = {}
    cursor = 0
    model.eval()
    with torch.no_grad():
        for images, _labels, task_ids in loader:
            images = images.to(device)
            for tid in set(task_ids):
                sub = [i for i, t in enumerate(task_ids) if t == tid]
                sub_t = torch.as_tensor(sub, device=device)
                imgs = images[sub_t]
                p1 = torch.softmax(model(imgs, tid), dim=1)
                if tta:
                    p2 = torch.softmax(
                        model(torch.flip(imgs, dims=[3]), tid), dim=1
                    )
                    p = (p1 + p2) / 2.0
                else:
                    p = p1
                pred = p.argmax(dim=1).cpu().numpy()
                for j, gi in enumerate(sub):
                    predictions[cursor + gi] = int(pred[j])
            cursor += len(images)
    return predictions


def render_task(tid, val_set, train_index, predictions, k: int,
                out_dir: Path, rng: random.Random):
    """Render one PNG per task: one row per validation error."""
    val_pos = [
        i for i, t in enumerate(val_set.sample_task_ids) if t == tid
    ]
    errors = [
        i for i in val_pos if predictions[i] != int(val_set.labels[i])
    ]
    if not errors:
        print(f"{tid}: no validation errors, nothing to render.")
        return

    ncols = 1 + 2 * k
    nrows = len(errors)
    fig, axes = plt.subplots(
        nrows, ncols,
        figsize=(2.0 * ncols, 2.0 * nrows),
        squeeze=False,
    )
    for r, gi in enumerate(errors):
        true_c = int(val_set.labels[gi])
        pred_c = int(predictions[gi])
        val_img = val_set.images[gi]

        true_pool = list(train_index[(tid, true_c)])
        pred_pool = list(train_index[(tid, pred_c)])
        rng.shuffle(true_pool)
        rng.shuffle(pred_pool)
        true_picks = true_pool[:k]
        pred_picks = pred_pool[:k]

        # Column 0: the validation image.
        ax = axes[r][0]
        ax.imshow(val_img)
        ax.set_title(f"VAL idx{gi}\ntrue={true_c} -> pred={pred_c}",
                     fontsize=9, color="red")
        ax.axis("off")

        # Columns 1..k: training images of the TRUE class.
        for j in range(k):
            ax = axes[r][1 + j]
            if j < len(true_picks):
                ax.imshow(train_set_global.images[true_picks[j]])
            if j == 0:
                ax.set_title(f"train TRUE c{true_c}", fontsize=9, color="green")
            ax.axis("off")

        # Columns k+1..2k: training images of the PREDICTED class.
        for j in range(k):
            ax = axes[r][1 + k + j]
            if j < len(pred_picks):
                ax.imshow(train_set_global.images[pred_picks[j]])
            if j == 0:
                ax.set_title(f"train PRED c{pred_c}", fontsize=9, color="black")
            ax.axis("off")

    # Column-group headers on the top row.
    fig.text(0.02, 0.995, f"{tid} validation errors (n={nrows})",
             ha="left", va="top", fontsize=13, fontweight="bold")
    fig.text(0.08, 0.975, "validation image", ha="center", fontsize=10)
    fig.text(0.5 * (1 + k) / ncols, 0.975, "training images of TRUE class",
             ha="center", fontsize=10, color="green")
    fig.text((1 + k + 0.5 * k) / ncols, 0.975,
             "training images of PREDICTED class",
             ha="center", fontsize=10, color="black")
    plt.tight_layout(rect=[0, 0, 1, 0.96])
    out_path = out_dir / f"{tid}_errors.png"
    plt.savefig(out_path, dpi=120)
    plt.close()
    print(f"{tid}: {nrows} errors -> {out_path}")


# Populated in main() so render_task can access the raw training images.
train_set_global = None


def main():
    global train_set_global
    parser = argparse.ArgumentParser()
    parser.add_argument("--data-root", default="data")
    parser.add_argument(
        "--weights",
        default="outputs/convnext_classification_only_tta/best_cls_convnext_model.pth",
    )
    parser.add_argument("--tasks", nargs="+", default=["CLS_03", "CLS_05"])
    parser.add_argument("--k", type=int, default=4,
                        help="Number of training examples to show per class side.")
    parser.add_argument("--out", default="cls_error_inspection")
    parser.add_argument("--batch-size", type=int, default=32)
    parser.add_argument("--no-tta", action="store_true")
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    out_dir = Path(args.out)
    out_dir.mkdir(parents=True, exist_ok=True)
    rng = random.Random(args.seed)

    ckpt = torch.load(args.weights, map_location="cpu")
    pooling = ckpt.get("pooling", "gap")
    in_size = int(ckpt.get("input_size", 256))
    model = MultiHeadClsModelV2(
        ckpt["task_id_to_num_classes"], pooling=pooling
    ).to(device)
    model.load_state_dict(ckpt["model_state_dict"])
    model.eval()
    print(f"Loaded {args.weights} | pooling={pooling} input_size={in_size}")

    root = Path(args.data_root)
    transform = cls_transforms_v2(False, in_size)
    val_set = ClsOnlyDataset(root / "val.npz", transform=transform)
    train_set_global = ClsOnlyDataset(root / "train.npz", transform=None)

    train_index = defaultdict(list)
    for i, (t, lab) in enumerate(
        zip(train_set_global.sample_task_ids, train_set_global.labels)
    ):
        train_index[(t, int(lab))].append(i)

    predictions = predict_val(
        model, val_set, in_size, device, args.batch_size, tta=not args.no_tta
    )

    tasks = list(val_set.task_id_to_num_classes.keys()) \
        if args.tasks == ["all"] else args.tasks
    for tid in tasks:
        if tid not in val_set.task_id_to_num_classes:
            print(f"[skip] {tid} not found")
            continue
        render_task(
            tid, val_set, train_index, predictions, args.k, out_dir, rng
        )

    print(f"\nDone. Error inspection grids saved to {out_dir}/")


if __name__ == "__main__":
    main()

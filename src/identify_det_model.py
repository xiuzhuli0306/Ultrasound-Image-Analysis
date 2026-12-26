"""Identify which detection configuration reproduces a known-good submission.

The script regenerates the test-set detection predictions for several candidate
configurations (single or multi-seed, horizontal-flip or single-view,
CenterNet or FPN), rounds them with the same six-decimal rule as
compress_json.py, and compares them against a reference submission. The
candidate whose boxes and objectness scores match every reference entry is the
configuration that produced that file.

The prediction building blocks are imported from test_inference.py so the
comparison runs the exact same decoding and TTA code as the real submission.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import albumentations as A
import numpy as np
import torch
from albumentations.pytorch import ToTensorV2
from torch.utils.data import DataLoader
from tqdm import tqdm

import test_inference as ti
from dataset import TestNPZDataset, collate_test
from model_factory import decode_detection

# Candidate configurations. Edit the paths if the server layout differs. A
# candidate is skipped with a warning when one of its checkpoints is missing.
CANDIDATES = [
    {
        "name": "centernet_p2_ema_flip",
        "weights": [
            "checkpoints/detection/resnet50_det_centernet_p2/best_det_model.pth"
        ],
        "tta": "flip",
    },
    {
        "name": "centernet_s42_flip",
        "weights": ["outputs/resnet50_det_centernet_s42/best_det_model.pth"],
        "tta": "flip",
    },
    {
        "name": "centernet_s42_noflip",
        "weights": ["outputs/resnet50_det_centernet_s42/best_det_model.pth"],
        "tta": "none",
    },
    {
        "name": "centernet_ensemble3_flip",
        "weights": [
            "outputs/resnet50_det_centernet_s42/best_det_model.pth",
            "outputs/resnet50_det_centernet_s43/best_det_model.pth",
            "outputs/resnet50_det_centernet_s2026/best_det_model.pth",
        ],
        "tta": "flip",
    },
    {
        "name": "det_fpn_flip",
        "weights": ["outputs/resnet50_det_fpn/best_det_model.pth"],
        "tta": "flip",
    },
]


def load_one_det(weight_path: str, device: torch.device):
    """Load one detection checkpoint, matching the test_inference routing order."""
    ckpt = torch.load(weight_path, map_location="cpu")
    norm = str(ckpt.get("norm", "imagenet"))
    enc_name = str(ckpt.get("encoder_name", ""))
    # "centernet" must be checked before "fpn": the CenterNet encoder name
    # contains both substrings.
    if "centernet" in enc_name:
        from train_detection_centernet import DetCenterNetNet
        model = DetCenterNetNet.from_checkpoint(ckpt).to(device)
        model.load_state_dict(ckpt["model_state_dict"])
    elif "fpn" in enc_name:
        model = ti.DetFPNNet.from_checkpoint(ckpt).to(device)
        model.load_state_dict(ckpt["model_state_dict"])
    else:
        model = ti.MultiTaskModelFactory.from_checkpoint(ckpt).to(device)
        model.load_state_dict(ckpt["model_state_dict"], strict=False)
    model.eval()
    return model, norm


def predict_one(model, norm, imgs_base, task_id, tta):
    """Return averaged boxes and scores for one checkpoint, in 0-1 space."""
    imgs = (
        ti.renormalize(imgs_base, ti.MEAN, ti.STD, ti.RAD_MEAN, ti.RAD_STD)
        if norm == "radimagenet"
        else imgs_base
    )
    if tta == "flip":
        return ti.det_tta_predict(model, imgs, task_id)
    out = model(imgs, task_id)
    boxes, scores = decode_detection(out)
    return boxes.detach().cpu(), scores.detach().cpu()


def run_candidate(candidate, loader, device, width, height, box_scale):
    """Regenerate the test detection predictions for one candidate."""
    predictions = {}
    with torch.no_grad():
        for batch in tqdm(loader, desc=f"  {candidate['name']}"):
            images = batch["image"].to(device)
            for task_id in sorted(set(batch["task_id"])):
                indices = [i for i, v in enumerate(batch["task_id"]) if v == task_id]
                if batch["task_name"][indices[0]] != "detection":
                    continue
                imgs_base = images[indices]
                boxes_all, scores_all = [], []
                for weight_path in candidate["weights"]:
                    model, norm = load_one_det(weight_path, device)
                    boxes, scores = predict_one(
                        model, norm, imgs_base, task_id, candidate["tta"]
                    )
                    boxes_all.append(boxes)
                    scores_all.append(scores)
                boxes = torch.stack(boxes_all, dim=0).mean(dim=0)
                scores = torch.stack(scores_all, dim=0).mean(dim=0)
                for local_i, batch_i in enumerate(indices):
                    box = boxes[local_i].clamp(0, 1).numpy()
                    x1, y1, x2, y2 = box
                    box_px = np.asarray([
                        min(x1, x2), min(y1, y2),
                        max(x1, x2), max(y1, y2),
                    ]) * box_scale
                    image_id = batch["sample_id"][batch_i]
                    predictions[image_id] = {
                        "task_id": task_id,
                        "score": round(float(scores[local_i]), 6),
                        "bbox": [round(float(v), 6) for v in box_px.tolist()],
                    }
    return predictions


def load_reference(reference_file: str):
    """Read the reference detection entries keyed by image_id."""
    with open(reference_file, "r", encoding="utf-8") as f:
        document = json.load(f)
    reference = {}
    for entry in document["detection"]:
        obj = entry["objects"][0]
        reference[entry["image_id"]] = {
            "task_id": entry["task_id"],
            "score": round(float(obj["score"]), 6),
            "bbox": [round(float(v), 6) for v in obj["bbox"]],
        }
    return reference


def compare(candidate_name, predictions, reference):
    """Report exact and near-match counts between one candidate and reference."""
    total = len(reference)
    score_match = 0
    bbox_match = 0
    full_match = 0
    example_diffs = []
    for image_id, ref in reference.items():
        pred = predictions.get(image_id)
        if pred is None:
            if len(example_diffs) < 3:
                example_diffs.append((image_id, "missing", ref))
            continue
        if pred["task_id"] == ref["task_id"] and abs(pred["score"] - ref["score"]) < 1e-9:
            score_match += 1
        bbox_close = all(abs(a - b) < 1e-9 for a, b in zip(pred["bbox"], ref["bbox"]))
        if bbox_close:
            bbox_match += 1
        if (
            pred["task_id"] == ref["task_id"]
            and abs(pred["score"] - ref["score"]) < 1e-9
            and bbox_close
        ):
            full_match += 1
        elif len(example_diffs) < 3:
            example_diffs.append((image_id, pred, ref))
    print(
        f"  score match {score_match}/{total} | bbox match {bbox_match}/{total} "
        f"| full match {full_match}/{total}"
    )
    for image_id, pred, ref in example_diffs:
        print(f"    diff {image_id}: pred={pred} ref={ref}")
    return full_match == total


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--reference", required=True,
                        help="Known-good submission JSON (compressed or uncompressed)")
    parser.add_argument("--test-file", default="data/test.npz")
    parser.add_argument("--batch-size", type=int, default=16)
    parser.add_argument("--num-workers", type=int, default=4)
    args = parser.parse_args()

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    transform = A.Compose([
        A.Resize(ti.SIZE, ti.SIZE),
        A.Normalize(ti.MEAN, ti.STD),
        ToTensorV2(),
    ])
    dataset = TestNPZDataset(args.test_file, transform)
    loader = DataLoader(
        dataset, batch_size=args.batch_size, shuffle=False,
        collate_fn=collate_test, num_workers=args.num_workers,
    )
    height, width = dataset.image_size
    box_scale = np.asarray([width, height, width, height], dtype=np.float64)

    reference = load_reference(args.reference)
    print(f"Loaded {len(reference)} reference detection entries from {args.reference}")

    winner = None
    for candidate in CANDIDATES:
        if not all(Path(w).exists() for w in candidate["weights"]):
            print(f"- {candidate['name']}: skipped (missing checkpoint)")
            continue
        print(f"- {candidate['name']}:")
        predictions = run_candidate(
            candidate, loader, device, width, height, box_scale
        )
        if compare(candidate["name"], predictions, reference):
            winner = candidate["name"]

    print("\n=== Conclusion ===")
    if winner is None:
        print("No candidate matched exactly. Add the missing configuration to "
              "CANDIDATES and rerun.")
    else:
        print(f"The reference submission was produced by: {winner}")


if __name__ == "__main__":
    main()

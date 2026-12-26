"""Feature embedding analysis for the weak classification tasks (teacher direction 3).

Before changing the classifier head or adding a Supervised Contrastive loss, the
teacher requested a feature-level diagnosis on CLS_03 / CLS_05. This script
extracts the pooled penultimate features (GAP for the baseline, GAP+GMP for the
v2 model) and answers one decision question:

  Case 1 -- features are already separable but the linear head mis-classifies:
            -> nearest-prototype accuracy is clearly HIGHER than head accuracy,
               and most head errors sit closer (in feature space) to their TRUE
               class centre than to the predicted one.
            -> Fix: Cosine Classifier / L2-normalised features / Prototype head.

  Case 2 -- classes overlap heavily in feature space:
            -> nearest-prototype accuracy is also low, and errors sit closer to
               the WRONG class centre; some class-centre pairs are as close as
               the within-class spread.
            -> Fix: feature representation / scale / local detail; only then
               consider Supervised Contrastive loss (with class-aware sampling,
               never a plain SupCon with 2-3 sample classes).

Per task it reports:
  * per-class train count, class-centre norm and mean intra-class cosine distance;
  * class-centre pairwise cosine-distance matrix (saved CSV) and closest pairs;
  * a separability ratio (mean inter-centre distance / mean intra distance);
  * head val accuracy/F1 vs nearest-prototype val accuracy/F1;
  * for every head error: distance to the true centre vs predicted centre.
  * t-SNE scatter (train dots, val crosses) and a .npz dump of the raw features
    for optional UMAP.

Usage:
    python analyze_cls_features.py
    python analyze_cls_features.py --weights outputs/convnext_cls_gapgmp256_s42/best_cls_convnext_model.pth --out cls_feat_gapgmp
"""
from __future__ import annotations

import argparse
from collections import defaultdict
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from torch.utils.data import DataLoader
from sklearn.metrics import f1_score, accuracy_score
from sklearn.manifold import TSNE

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

from train_classification_balanced import ClsOnlyDataset
from train_classification_v2 import MultiHeadClsModelV2, cls_transforms_v2


def l2_normalize(x: np.ndarray) -> np.ndarray:
    """L2-normalise each row to unit length (safe for zero rows)."""
    n = np.linalg.norm(x, axis=1, keepdims=True)
    return x / np.clip(n, 1e-12, None)


def extract_split(model, npz_path: Path, transform, device, batch_size: int):
    """Extract pooled features, labels and head predictions for one split.

    Returns dict[task_id] -> (feats[N,D], labels[N], head_pred[N]).
    """
    dataset = ClsOnlyDataset(npz_path, transform=transform)
    loader = DataLoader(
        dataset, batch_size=batch_size, shuffle=False,
        num_workers=4, pin_memory=True,
    )
    feats = defaultdict(list)
    labels = defaultdict(list)
    head_pred = defaultdict(list)
    model.eval()
    with torch.no_grad():
        for images, labs, task_ids in loader:
            images = images.to(device)
            feat_all = model.extract_features(images).cpu().numpy()
            for tid in set(task_ids):
                idx = [i for i, t in enumerate(task_ids) if t == tid]
                idx_t = torch.as_tensor(idx, device=device)
                logits = model(images[idx_t], tid)
                pred = logits.argmax(dim=1).cpu().numpy()
                feats[tid].append(feat_all[idx])
                labels[tid].append(labs[idx].numpy())
                head_pred[tid].append(pred)
    out = {}
    for tid in feats:
        out[tid] = (
            np.concatenate(feats[tid], axis=0),
            np.concatenate(labels[tid], axis=0),
            np.concatenate(head_pred[tid], axis=0),
        )
    return out


def analyze_task(tid, tr, va, out_dir: Path, do_tsne: bool):
    """Run the full Case-1/Case-2 diagnosis for one task and print a report."""
    f_tr, y_tr, _ = tr
    f_va, y_va, head_va = va
    classes = np.unique(y_tr)
    classes = np.arange(int(classes.max()) + 1)  # cover classes with no train row

    f_tr_n = l2_normalize(f_tr)
    f_va_n = l2_normalize(f_va)

    # Class prototypes (mean of normalised train features, re-normalised).
    proto = np.zeros((len(classes), f_tr.shape[1]), dtype=np.float64)
    intra = np.full(len(classes), np.nan)
    counts = np.zeros(len(classes), dtype=int)
    for c in classes:
        m = y_tr == c
        counts[c] = int(m.sum())
        if counts[c] > 0:
            centre = l2_normalize(f_tr_n[m].mean(axis=0, keepdims=True))[0]
            proto[c] = centre
            # Cosine distance (1 - cosine similarity) to the class centre.
            intra[c] = float(np.mean(1.0 - f_tr_n[m] @ centre))

    # Pairwise centre cosine-distance matrix.
    valid = counts > 0
    inter = 1.0 - proto @ proto.T
    inter[~valid, :] = np.nan
    inter[:, ~valid] = np.nan

    # Nearest-prototype predictions on validation.
    cos_val = f_va_n @ proto.T  # (Nval, C)
    cos_val[:, ~valid] = -np.inf  # never vote for a class without a prototype
    proto_pred = cos_val.argmax(axis=1)

    head_acc = accuracy_score(y_va, head_va)
    proto_acc = accuracy_score(y_va, proto_pred)
    head_f1 = f1_score(
        y_va, head_va, average="macro", labels=classes, zero_division=0
    )
    proto_f1 = f1_score(
        y_va, proto_pred, average="macro", labels=classes, zero_division=0
    )

    # Error analysis: distance to the true centre vs predicted centre.
    err_idx = np.where(head_va != y_va)[0]
    n_closer_true = 0
    n_closer_pred = 0
    err_rows = []
    for i in err_idx:
        true_c = int(y_va[i])
        pred_c = int(head_va[i])
        d_true = float(1.0 - cos_val[i, true_c])
        d_pred = float(1.0 - cos_val[i, pred_c])
        err_rows.append({
            "val_idx": int(i), "true": true_c, "head_pred": pred_c,
            "d_to_true": round(d_true, 4), "d_to_pred": round(d_pred, 4),
            "closer_to": "true" if d_true < d_pred else "pred",
        })
        if d_true < d_pred:
            n_closer_true += 1
        else:
            n_closer_pred += 1
    n_err = len(err_idx)
    frac_true = n_closer_true / n_err if n_err else 0.0

    # Separability: mean inter-centre distance vs mean intra distance.
    iu = np.triu_indices(len(classes), k=1)
    inter_vals = inter[iu]
    inter_vals = inter_vals[~np.isnan(inter_vals)]
    mean_inter = float(np.mean(inter_vals)) if len(inter_vals) else np.nan
    mean_intra = float(np.nanmean(intra))
    sep_ratio = mean_inter / mean_intra if mean_intra > 0 else np.nan

    # Closest class-centre pairs (the most confusable classes).
    pairs = []
    for a in range(len(classes)):
        for b in range(a + 1, len(classes)):
            if not np.isnan(inter[a, b]):
                pairs.append((int(a), int(b), float(inter[a, b])))
    pairs.sort(key=lambda t: t[2])

    print("\n" + "#" * 76)
    print(f"# {tid}  (train={len(y_tr)}, val={len(y_va)}, feat_dim={f_tr.shape[1]})")
    print("#" * 76)
    print("\nPer-class centre / intra-class spread (cosine distance):")
    print("  cls  n_train  intra_dist")
    for c in classes:
        tag = "" if counts[c] > 0 else "  (no train sample)"
        print(f"  {c:>3}   {counts[c]:>5}    "
              f"{(intra[c] if counts[c] else float('nan')):.4f}{tag}")

    print("\nClass-centre cosine-distance matrix (0=identical, 2=opposite):")
    header = "        " + "".join(f"{c:>6}" for c in classes)
    print(header)
    for a in classes:
        row = f"c{a:<4}"
        for b in classes:
            v = inter[a, b]
            row += f"{(v if not np.isnan(v) else float('nan')):>6.3f}"
        print(row)

    print("\nMost confusable centre pairs (smallest distance):")
    for a, b, d in pairs[:6]:
        print(f"  class {a} vs {b}: centre dist {d:.3f}")
    print(f"\nMean inter-centre distance = {mean_inter:.4f}")
    print(f"Mean intra-class distance   = {mean_intra:.4f}")
    print(f"Separability ratio inter/intra = {sep_ratio:.3f} "
          f"(>1.5 well separated, <1.0 strongly overlapping)")

    print("\nValidation: head vs nearest-prototype (feature-only) classifier")
    print(f"  linear head        acc={head_acc:.3f}  macroF1={head_f1:.3f}")
    print(f"  nearest prototype  acc={proto_acc:.3f}  macroF1={proto_f1:.3f}")

    print(f"\nHead errors = {n_err}/{len(y_va)}")
    if n_err:
        print(f"  closer to TRUE centre (head boundary error)  : {n_closer_true} "
              f"({frac_true:.0%})")
        print(f"  closer to PREDICTED centre (feature overlap) : {n_closer_pred} "
              f"({1 - frac_true:.0%})")
        print("  per-error detail:")
        for r in err_rows:
            print(f"    idx{r['val_idx']:>3} true={r['true']} pred={r['head_pred']} "
                  f"d_true={r['d_to_true']:.3f} d_pred={r['d_to_pred']:.3f} "
                  f"-> closer to {r['closer_to']}")

    # Decision hint (data-driven, not a replacement for inspecting the numbers).
    proto_gap = proto_acc - head_acc
    print("\nDecision hint:")
    if proto_acc >= head_acc + 0.10 and frac_true >= 0.6:
        print("  -> Case 1 signal: features are separable, the LINEAR HEAD is the "
              "bottleneck.")
        print("     Try Cosine / L2-normalised / Prototype classifier.")
    elif proto_acc <= head_acc + 0.03 and frac_true < 0.5:
        print("  -> Case 2 signal: classes overlap in FEATURE space.")
        print("     Verify scale/local detail first; only then consider Supervised "
              "Contrastive loss")
        print("     WITH class-aware sampling (2-3 sample classes have no positive "
              "in a plain batch).")
    else:
        print("  -> Mixed / inconclusive: inspect the closest centre pairs and t-SNE; "
              "some classes")
        print("     may be separable (head fix) while others genuinely overlap "
              "(feature fix).")
    print(f"  (proto-acc minus head-acc = {proto_gap:+.3f}; "
          f"errors closer to true = {frac_true:.0%})")

    # Save artefacts.
    pd.DataFrame(inter, index=classes, columns=classes).to_csv(
        out_dir / f"{tid}_centre_distance.csv"
    )
    if n_err:
        pd.DataFrame(err_rows).to_csv(
            out_dir / f"{tid}_errors.csv", index=False
        )
    np.savez(
        out_dir / f"{tid}_features.npz",
        f_train=f_tr, y_train=y_tr, f_val=f_va, y_val=y_va,
        head_pred_val=head_va, proto_pred_val=proto_pred,
        prototypes=proto,
    )

    if do_tsne:
        _plot_tsne(tid, f_tr, y_tr, f_va, y_va, out_dir)


def _plot_tsne(tid, f_tr, y_tr, f_va, y_va, out_dir: Path):
    """Plot a 2-D t-SNE of train (dots) and val (crosses) coloured by class."""
    all_feat = np.concatenate([f_tr, f_va], axis=0)
    n_all = len(all_feat)
    perplexity = min(30, max(5, n_all // 4))
    try:
        z = TSNE(
            n_components=2, perplexity=perplexity, init="pca",
            random_state=42,
        ).fit_transform(all_feat)
    except Exception as exc:  # pragma: no cover - t-SNE is best-effort.
        print(f"  [t-SNE skipped for {tid}: {exc}]")
        return
    z_tr, z_va = z[: len(f_tr)], z[len(f_tr):]
    classes = np.unique(np.concatenate([y_tr, y_va]))
    plt.figure(figsize=(7, 6))
    cmap = plt.get_cmap("tab10")
    for c in classes:
        mt = y_tr == c
        mv = y_va == c
        if mt.any():
            plt.scatter(z_tr[mt, 0], z_tr[mt, 1], s=18, color=cmap(c % 10),
                        marker="o", alpha=0.55, label=f"c{c} train",
                        edgecolors="none")
        if mv.any():
            plt.scatter(z_va[mv, 0], z_va[mv, 1], s=90, color=cmap(c % 10),
                        marker="x", linewidths=2)
    plt.title(f"{tid} t-SNE (dots=train, crosses=val)")
    plt.legend(fontsize=8, ncol=2, loc="best")
    plt.tight_layout()
    plt.savefig(out_dir / f"{tid}_tsne.png", dpi=150)
    plt.close()
    print(f"  Saved t-SNE to {out_dir / f'{tid}_tsne.png'}")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--data-root", default="data")
    parser.add_argument(
        "--weights",
        default="outputs/convnext_classification_only_tta/best_cls_convnext_model.pth",
    )
    parser.add_argument("--tasks", nargs="+", default=["CLS_03", "CLS_05"],
                        help="Task IDs to analyse; pass 'all' for every task.")
    parser.add_argument("--out", default="cls_feat_analysis")
    parser.add_argument("--batch-size", type=int, default=32)
    parser.add_argument("--no-tsne", action="store_true")
    args = parser.parse_args()

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    out_dir = Path(args.out)
    out_dir.mkdir(parents=True, exist_ok=True)

    ckpt = torch.load(args.weights, map_location="cpu")
    pooling = ckpt.get("pooling", "gap")
    in_size = int(ckpt.get("input_size", 256))
    model = MultiHeadClsModelV2(
        ckpt["task_id_to_num_classes"], pooling=pooling
    ).to(device)
    model.load_state_dict(ckpt["model_state_dict"])
    model.eval()
    print(f"Loaded {args.weights} | pooling={pooling} input_size={in_size}")

    transform = cls_transforms_v2(False, in_size)
    root = Path(args.data_root)
    print("Extracting train features...")
    train_data = extract_split(
        model, root / "train.npz", transform, device, args.batch_size
    )
    print("Extracting validation features...")
    val_data = extract_split(
        model, root / "val.npz", transform, device, args.batch_size
    )

    tasks = list(train_data.keys()) if args.tasks == ["all"] else args.tasks
    for tid in tasks:
        if tid not in train_data:
            print(f"[skip] {tid} not found")
            continue
        analyze_task(
            tid, train_data[tid], val_data[tid], out_dir,
            do_tsne=not args.no_tsne,
        )

    print(f"\nDone. Distance matrices, error tables, features and t-SNE saved "
          f"to {out_dir}/")


if __name__ == "__main__":
    main()

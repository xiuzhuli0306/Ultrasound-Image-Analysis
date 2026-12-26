"""Paired comparison of the harmonized hybrid against the current hybrid35.

Training-free analysis of the probabilities exported by the unified TTA run
that includes the harmonized checkpoint (outputs/verify_harmonize). It builds
the exact online candidates under the same per-model TTA protocol:

  old hybrid35 : external production + GAP+GMP pair + GAP320 pair, with
                 CLS_03/CLS_05 overridden by the standalone external model;
  new hybrid h : harmonized model + the same four secondary models, with
                 CLS_03/CLS_05 overridden by the standalone harmonized model.

Both candidates are evaluated on V4_native and V6_flipscales, with per-task
detail, rescue/harm counts and paired stratified bootstrap intervals. The
standalone harmonized model is also compared against external production per
task, so the mechanism can be attributed to CLS_03/CLS_05.

Usage:
    python verify_harmonized_candidate.py \
        --probs-npz outputs/verify_harmonize/cls_unified_tta_probs.npz \
        --bootstrap 2000 --seed 42
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import f1_score


def task_mean_f1(prob_2d: np.ndarray, task_ids: np.ndarray,
                 labels: np.ndarray):
    """Compute per-task macro F1 and their unweighted mean.

    Args:
        prob_2d: Per-sample probability matrix [n_samples, n_classes].
        task_ids: Task identifier of every sample.
        labels: Ground-truth integer label of every sample.

    Returns:
        Tuple of (mean F1, per-task F1 dict).
    """
    per_task = {}
    for tid in sorted(set(task_ids)):
        mask = task_ids == tid
        pred = prob_2d[mask].argmax(axis=1)
        per_task[tid] = float(
            f1_score(labels[mask], pred, average="macro", zero_division=0)
        )
    return float(np.mean(list(per_task.values()))), per_task


def apply_override(base_prob: np.ndarray, source_prob: np.ndarray,
                   task_ids: np.ndarray, override_tasks):
    """Replace ensemble probabilities with a standalone model on tasks.

    Args:
        base_prob: Ensemble probability matrix [n_samples, n_classes].
        source_prob: Standalone override probability matrix.
        task_ids: Task identifier of every sample.
        override_tasks: Iterable of task ids that keep the standalone output.

    Returns:
        New probability matrix with the override applied.
    """
    out = base_prob.copy()
    mask = np.isin(task_ids, list(override_tasks))
    out[mask] = source_prob[mask]
    return out


def rescue_harm_counts(old_pred: np.ndarray, new_pred: np.ndarray,
                       labels: np.ndarray):
    """Count predictions rescued and broken by the new candidate.

    Args:
        old_pred: Predicted labels of the current hybrid.
        new_pred: Predicted labels of the harmonized hybrid.
        labels: Ground-truth integer labels.

    Returns:
        Dict with rescue, harm, unchanged-correct and unchanged-wrong counts.
    """
    old_correct = old_pred == labels
    new_correct = new_pred == labels
    return {
        "rescue": int(np.sum(~old_correct & new_correct)),
        "harm": int(np.sum(old_correct & ~new_correct)),
        "unchanged_correct": int(np.sum(old_correct & new_correct)),
        "unchanged_wrong": int(np.sum(~old_correct & ~new_correct)),
    }


def bootstrap_difference(prob_a: np.ndarray, prob_b: np.ndarray,
                         task_ids: np.ndarray, labels: np.ndarray,
                         n_bootstrap: int, seed: int):
    """Paired stratified bootstrap of task-mean F1 (A minus B).

    Args:
        prob_a: Probability matrix of candidate A.
        prob_b: Probability matrix of candidate B.
        task_ids: Task identifier of every sample.
        labels: Ground-truth labels.
        n_bootstrap: Number of bootstrap replicates.
        seed: Random generator seed.

    Returns:
        Dict with point estimates, percentile interval and win frequency.
    """
    rng = np.random.default_rng(seed)
    indices_by_task = {
        tid: np.where(task_ids == tid)[0]
        for tid in sorted(set(task_ids))
    }
    point_a, _ = task_mean_f1(prob_a, task_ids, labels)
    point_b, _ = task_mean_f1(prob_b, task_ids, labels)
    differences = []
    for _ in range(n_bootstrap):
        sampled = np.concatenate([
            rng.choice(indices, size=len(indices), replace=True)
            for indices in indices_by_task.values()
        ])
        f1_a, _ = task_mean_f1(
            prob_a[sampled], task_ids[sampled], labels[sampled]
        )
        f1_b, _ = task_mean_f1(
            prob_b[sampled], task_ids[sampled], labels[sampled]
        )
        differences.append(f1_a - f1_b)
    differences = np.asarray(differences)
    return {
        "point_a": round(point_a, 4),
        "point_b": round(point_b, 4),
        "point_difference": round(point_a - point_b, 4),
        "p2.5": round(float(np.percentile(differences, 2.5)), 4),
        "p50": round(float(np.percentile(differences, 50.0)), 4),
        "p97.5": round(float(np.percentile(differences, 97.5)), 4),
        "win_frequency": round(float(np.mean(differences > 0.0)), 4),
    }


def find_index(model_tags, required: str):
    """Return the unique model index whose tag contains a required string.

    Args:
        model_tags: List of checkpoint tag strings.
        required: Substring the tag must contain.

    Returns:
        Model index.

    Raises:
        ValueError: If zero or multiple tags match.
    """
    matches = [
        i for i, tag in enumerate(model_tags) if required in str(tag)
    ]
    if len(matches) != 1:
        raise ValueError(
            f"Expected exactly one tag containing '{required}', got {matches}."
        )
    return matches[0]


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--probs-npz", required=True)
    parser.add_argument("--bootstrap", type=int, default=2000)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--out-dir", default="")
    args = parser.parse_args()

    data = np.load(args.probs_npz, allow_pickle=True)
    probs = data["probs"]
    gts = data["gts"]
    task_ids = data["task_ids"]
    configs = list(data["configs"])
    model_tags = list(data["model_tags"])

    out_dir = (
        Path(args.out_dir) if args.out_dir
        else Path(args.probs_npz).parent
    )
    out_dir.mkdir(parents=True, exist_ok=True)

    external_index = find_index(model_tags, "external")
    harmonized_index = find_index(model_tags, "harmonize")
    gapgmp_indices = [
        i for i, tag in enumerate(model_tags) if "gapgmp" in str(tag)
    ]
    gap320_indices = [
        i for i, tag in enumerate(model_tags) if "gap320" in str(tag)
    ]
    old_members = sorted(
        [external_index] + gapgmp_indices + gap320_indices
    )
    new_members = sorted(
        [harmonized_index] + gapgmp_indices + gap320_indices
    )

    if "V4_native" not in configs:
        raise ValueError("The cached npz must contain V4_native.")
    judged_configs = [
        name for name in ("V4_native", "V6_flipscales") if name in configs
    ]

    summary_rows, per_task_rows = [], []
    built = {}
    for config_name in judged_configs:
        c_idx = configs.index(config_name)
        external_prob = probs[external_index, c_idx]
        harmonized_prob = probs[harmonized_index, c_idx]
        old_ensemble = probs[old_members, c_idx].mean(axis=0)
        new_ensemble = probs[new_members, c_idx].mean(axis=0)
        old_hybrid = apply_override(
            old_ensemble, external_prob, task_ids,
            ("CLS_03", "CLS_05"),
        )
        new_hybrid = apply_override(
            new_ensemble, harmonized_prob, task_ids,
            ("CLS_03", "CLS_05"),
        )
        built[config_name] = (old_hybrid, new_hybrid)

        old_f1, _ = task_mean_f1(old_hybrid, task_ids, gts)
        new_f1, _ = task_mean_f1(new_hybrid, task_ids, gts)
        summary_rows.append({
            "config": config_name,
            "old_hybrid35_f1": round(old_f1, 4),
            "new_harmonized_f1": round(new_f1, 4),
            "difference": round(new_f1 - old_f1, 4),
        })

        for tid in sorted(set(task_ids)):
            mask = task_ids == tid
            old_task, _ = task_mean_f1(
                old_hybrid[mask], task_ids[mask], gts[mask]
            )
            new_task, _ = task_mean_f1(
                new_hybrid[mask], task_ids[mask], gts[mask]
            )
            per_task_rows.append({
                "config": config_name,
                "task_id": tid,
                "old_hybrid35_f1": round(old_task, 4),
                "new_harmonized_f1": round(new_task, 4),
                "difference": round(new_task - old_task, 4),
            })

    summary_table = pd.DataFrame(summary_rows)
    print("=== Hybrid candidate task-mean macro F1 ===")
    print(summary_table.to_string(index=False))

    per_task_table = pd.DataFrame(per_task_rows)
    print("\n=== Per-task hybrid comparison ===")
    print(per_task_table.to_string(index=False))

    # Standalone production versus harmonized model, per task and config.
    standalone_rows = []
    for config_name in judged_configs:
        c_idx = configs.index(config_name)
        for tid in sorted(set(task_ids)):
            mask = task_ids == tid
            ext_f1, _ = task_mean_f1(
                probs[external_index, c_idx][mask],
                task_ids[mask], gts[mask],
            )
            harm_f1, _ = task_mean_f1(
                probs[harmonized_index, c_idx][mask],
                task_ids[mask], gts[mask],
            )
            standalone_rows.append({
                "config": config_name,
                "task_id": tid,
                "external_f1": round(ext_f1, 4),
                "harmonized_f1": round(harm_f1, 4),
                "difference": round(harm_f1 - ext_f1, 4),
            })
    standalone_table = pd.DataFrame(standalone_rows)
    print("\n=== Standalone external vs harmonized per task ===")
    print(standalone_table.to_string(index=False))

    v4_old, v4_new = built["V4_native"]
    print("\n=== Rescue / harm counts on V4_native ===")
    counts = rescue_harm_counts(
        v4_old.argmax(axis=1), v4_new.argmax(axis=1), gts
    )
    for key, value in counts.items():
        print(f"  {key}: {value}")

    bootstrap_export = {
        "new_vs_old_hybrid_V4": bootstrap_difference(
            v4_new, v4_old, task_ids, gts,
            args.bootstrap, args.seed,
        ),
        "harmonized_vs_external_V4": bootstrap_difference(
            probs[harmonized_index, configs.index("V4_native")],
            probs[external_index, configs.index("V4_native")],
            task_ids, gts, args.bootstrap, args.seed,
        ),
    }
    if "V6_flipscales" in built:
        v6_old, v6_new = built["V6_flipscales"]
        bootstrap_export["new_vs_old_hybrid_V6"] = (
            bootstrap_difference(
                v6_new, v6_old, task_ids, gts,
                args.bootstrap, args.seed,
            )
        )

    print("\n=== Paired bootstrap intervals ===")
    for name, result in bootstrap_export.items():
        print(f"\n  {name}:")
        for key, value in result.items():
            print(f"    {key}: {value}")

    summary_table.to_csv(
        out_dir / "harmonized_hybrid_summary.csv", index=False
    )
    per_task_table.to_csv(
        out_dir / "harmonized_hybrid_per_task.csv", index=False
    )
    standalone_table.to_csv(
        out_dir / "harmonized_standalone_per_task.csv", index=False
    )
    with open(out_dir / "harmonized_hybrid_bootstrap.json", "w",
              encoding="utf-8") as f:
        json.dump(bootstrap_export, f, indent=2)

    print(f"\nSaved summary -> {out_dir / 'harmonized_hybrid_summary.csv'}")
    print(f"Saved per-task -> {out_dir / 'harmonized_hybrid_per_task.csv'}")
    print(f"Saved bootstrap -> {out_dir / 'harmonized_hybrid_bootstrap.json'}")


if __name__ == "__main__":
    main()

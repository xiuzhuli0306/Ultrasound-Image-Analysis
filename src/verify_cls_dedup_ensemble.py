"""Deduplicated ensemble analysis after the unified TTA sweep.

The unified sweep showed that the external checkpoint and the own
convnext_classification_only_tta checkpoint produce identical probabilities
under every configuration, so any "external vs own" comparison double-counts
the same production model. This script detects such duplicates from the saved
probabilities and evaluates clean, non-redundant ensemble candidates:

  * clean five-model ensemble (production + GAP+GMP pair + GAP320 pair);
  * production plus one architecture pair at a time;
  * architecture pairs on their own;
  * the four non-production models;
  * the original six-entry average (production counted twice) for reference.

Stratified bootstrap confidence intervals compare the clean five-model
ensemble against the standalone production model on V4_native and
V6_flipscales. No training is involved.

Usage:
    python verify_cls_dedup_ensemble.py \
        --probs-npz outputs/verify_unified_tta/cls_unified_tta_probs.npz \
        --bootstrap 2000 --seed 42
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import f1_score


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


def detect_duplicates(probs: np.ndarray):
    """Group model indices whose probabilities are identical across configs.

    Args:
        probs: Array [n_models, n_configs, n_samples, MAX_CLASSES].

    Returns:
        List of lists of equivalent model indices.
    """
    n_models = probs.shape[0]
    groups = []
    assigned = set()
    for m_idx in range(n_models):
        if m_idx in assigned:
            continue
        members = [m_idx]
        assigned.add(m_idx)
        for other in range(m_idx + 1, n_models):
            if other in assigned:
                continue
            if np.array_equal(probs[m_idx], probs[other]):
                members.append(other)
                assigned.add(other)
        groups.append(members)
    return groups


def bootstrap_difference(probs: np.ndarray, config_index: int, member_indices,
                         baseline_index: int, task_ids: np.ndarray,
                         labels: np.ndarray, n_bootstrap: int, seed: int):
    """Stratified bootstrap of ensemble minus baseline task-mean F1.

    Args:
        probs: Full probability array.
        config_index: Configuration column to evaluate.
        member_indices: Ensemble member model indices.
        baseline_index: Standalone baseline model index.
        task_ids: Task identifier of every sample.
        labels: Ground-truth integer label of every sample.
        n_bootstrap: Number of bootstrap replicates.
        seed: Random generator seed.

    Returns:
        Dict with point estimates, percentile intervals and win frequency.
    """
    rng = np.random.default_rng(seed)
    indices_by_task = {
        tid: np.where(task_ids == tid)[0]
        for tid in sorted(set(task_ids))
    }
    baseline = probs[baseline_index, config_index]
    ensemble = probs[member_indices, config_index].mean(axis=0)
    base_point, _ = task_mean_f1(baseline, task_ids, labels)
    ens_point, _ = task_mean_f1(ensemble, task_ids, labels)

    differences = []
    for _ in range(n_bootstrap):
        sampled = np.concatenate([
            rng.choice(indices, size=len(indices), replace=True)
            for indices in indices_by_task.values()
        ])
        base_f1, _ = task_mean_f1(
            baseline[sampled], task_ids[sampled], labels[sampled]
        )
        ens_f1, _ = task_mean_f1(
            ensemble[sampled], task_ids[sampled], labels[sampled]
        )
        differences.append(ens_f1 - base_f1)

    differences = np.asarray(differences)
    return {
        "baseline_point": base_point,
        "ensemble_point": ens_point,
        "point_difference": ens_point - base_point,
        "difference_p2.5": float(np.percentile(differences, 2.5)),
        "difference_p50": float(np.percentile(differences, 50.0)),
        "difference_p97.5": float(np.percentile(differences, 97.5)),
        "ensemble_win_frequency": float(np.mean(differences > 0.0)),
    }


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

    out_dir = Path(args.out_dir) if args.out_dir else Path(args.probs_npz).parent
    out_dir.mkdir(parents=True, exist_ok=True)

    duplicate_groups = detect_duplicates(probs)
    print("=== Duplicate model groups (identical probabilities) ===")
    for group in duplicate_groups:
        print(f"  {[model_tags[i] for i in group]} -> indices {group}")

    # Index roles in the known checkpoint layout.
    prod_indices = duplicate_groups[0]
    prod_index = prod_indices[0]
    gapgmp_indices = [
        i for i, tag in enumerate(model_tags) if "gapgmp" in str(tag)
    ]
    gap320_indices = [
        i for i, tag in enumerate(model_tags)
        if "gap320" in str(tag)
    ]
    clean_five = sorted(
        [prod_index] + gapgmp_indices + gap320_indices
    )

    candidate_sets = {
        "production_standalone": [prod_index],
        "prod_plus_gapgmp": sorted([prod_index] + gapgmp_indices),
        "prod_plus_gap320": sorted([prod_index] + gap320_indices),
        "gapgmp_pair": gapgmp_indices,
        "gap320_pair": gap320_indices,
        "four_non_production": sorted(gapgmp_indices + gap320_indices),
        "clean_five_model": clean_five,
        "raw_six_double_prod": list(range(len(model_tags))),
    }

    rows = []
    detail_store = {}
    for candidate_name, member_indices in candidate_sets.items():
        for c_idx, config_name in enumerate(configs):
            ensemble = probs[member_indices, c_idx].mean(axis=0)
            mean_f1, per_task = task_mean_f1(ensemble, task_ids, gts)
            rows.append({
                "candidate": candidate_name,
                "members": len(member_indices),
                "config": config_name,
                "task_mean_f1": round(mean_f1, 4),
                "delta_vs_prod": round(
                    mean_f1
                    - task_mean_f1(
                        probs[prod_index, c_idx], task_ids, gts
                    )[0],
                    4,
                ),
            })
            if candidate_name == "clean_five_model":
                detail_store[config_name] = per_task

    table = pd.DataFrame(rows)
    print("\n=== Clean ensemble task-mean macro F1 ===")
    print(table.to_string(index=False))
    table.to_csv(out_dir / "dedup_ensemble_summary.csv", index=False)

    print("\n=== Clean five-model per-task F1 ===")
    for config_name, per_task in detail_store.items():
        print(f"  {config_name}:")
        for tid in sorted(per_task):
            print(f"    {tid}: {per_task[tid]:.4f}")

    bootstrap_export = {}
    for config_name in ("V4_native", "V6_flipscales"):
        config_index = configs.index(config_name)
        result = bootstrap_difference(
            probs, config_index, clean_five, prod_index,
            task_ids, gts, args.bootstrap, args.seed,
        )
        bootstrap_export[config_name] = result
        print(
            f"\n=== Bootstrap clean five vs production on {config_name} "
            f"({args.bootstrap} replicates) ==="
        )
        for key, value in result.items():
            print(f"  {key}: {value}")

    with open(out_dir / "dedup_bootstrap.json", "w", encoding="utf-8") as f:
        json.dump(bootstrap_export, f, indent=2)

    print(f"\nSaved clean summary -> {out_dir / 'dedup_ensemble_summary.csv'}")
    print(f"Saved bootstrap report -> {out_dir / 'dedup_bootstrap.json'}")
    print(
        "Recommended first online candidate: clean five-model ensemble on "
        "V4_native. A bootstrap interval covering zero means the val gain is "
        "not detectable; the online leaderboard remains the final judge."
    )


if __name__ == "__main__":
    main()

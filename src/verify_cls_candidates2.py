"""Second-round candidate comparison before the first online submission.

Builds on the probabilities exported by verify_cls_unified_tta.py. The clean
five-model ensemble loses to the standalone production model on CLS_05 (and
marginally on CLS_03), so this script evaluates targeted alternatives:

  clean_five  : production + GAP+GMP pair + GAP320 pair, equal weights.
  prod_gap320 : production + GAP320 pair, equal weights (the GAP+GMP pair is
                the weakest contributor and is excluded).
  hybrid5     : clean five ensemble, with CLS_05 overridden by the standalone
                production model.
  hybrid35    : clean five ensemble, with CLS_03 and CLS_05 overridden.
  weighted2x  : production carries twice the weight of every other model, no
                task-level selection.

Every candidate is evaluated on all four TTA configurations, with per-task
detail. Stratified bootstrap confidence intervals compare each candidate
against the standalone production model on its aligned configuration.

Usage:
    python verify_cls_candidates2.py \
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


def build_candidate(probs: np.ndarray, config_index: int,
                     candidate_name: str, task_ids: np.ndarray):
    """Assemble one candidate probability matrix for one configuration.

    Args:
        probs: Full probability array [n_models, n_configs, n_samples, 8].
        config_index: Configuration column to use.
        candidate_name: One of the supported candidate identifiers.
        task_ids: Task identifier of every sample.

    Returns:
        Per-sample probability matrix [n_samples, MAX_CLASSES].
    """
    production = probs[0, config_index]
    gapgmp = probs[2:4, config_index].mean(axis=0)
    gap320 = probs[4:6, config_index].mean(axis=0)
    clean_five = probs[[0, 2, 3, 4, 5], config_index].mean(axis=0)

    if candidate_name == "clean_five":
        return clean_five
    if candidate_name == "prod_gap320":
        return probs[[0, 4, 5], config_index].mean(axis=0)
    if candidate_name == "weighted2x":
        weighted = (
            2.0 * production + gapgmp + gap320
        ) / 4.0
        return weighted

    override_tasks = (
        {"CLS_05"} if candidate_name == "hybrid5"
        else {"CLS_03", "CLS_05"}
    )
    merged = clean_five.copy()
    override_mask = np.array(
        [tid in override_tasks for tid in task_ids], dtype=bool
    )
    merged[override_mask] = production[override_mask]
    return merged


def bootstrap_difference(candidate_prob: np.ndarray,
                         baseline_prob: np.ndarray,
                         task_ids: np.ndarray, labels: np.ndarray,
                         n_bootstrap: int, seed: int):
    """Stratified bootstrap of candidate minus baseline task-mean F1.

    Returns:
        Dict with point estimates, percentile intervals and win frequency.
    """
    rng = np.random.default_rng(seed)
    indices_by_task = {
        tid: np.where(task_ids == tid)[0]
        for tid in sorted(set(task_ids))
    }
    base_point, _ = task_mean_f1(baseline_prob, task_ids, labels)
    cand_point, _ = task_mean_f1(candidate_prob, task_ids, labels)

    differences = []
    for _ in range(n_bootstrap):
        sampled = np.concatenate([
            rng.choice(indices, size=len(indices), replace=True)
            for indices in indices_by_task.values()
        ])
        base_f1, _ = task_mean_f1(
            baseline_prob[sampled], task_ids[sampled], labels[sampled]
        )
        cand_f1, _ = task_mean_f1(
            candidate_prob[sampled], task_ids[sampled], labels[sampled]
        )
        differences.append(cand_f1 - base_f1)

    differences = np.asarray(differences)
    return {
        "baseline_point": base_point,
        "candidate_point": cand_point,
        "point_difference": cand_point - base_point,
        "difference_p2.5": float(np.percentile(differences, 2.5)),
        "difference_p50": float(np.percentile(differences, 50.0)),
        "difference_p97.5": float(np.percentile(differences, 97.5)),
        "candidate_win_frequency": float(np.mean(differences > 0.0)),
    }


CANDIDATES = (
    "clean_five", "prod_gap320", "hybrid5", "hybrid35", "weighted2x",
)
# Configuration each candidate is pre-registered to be judged on.
ALIGNED_CONFIG = {
    "clean_five": "V4_native",
    "prod_gap320": "V6_flipscales",
    "hybrid5": "V4_native",
    "hybrid35": "V4_native",
    "weighted2x": "V4_native",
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

    out_dir = Path(args.out_dir) if args.out_dir else Path(args.probs_npz).parent
    out_dir.mkdir(parents=True, exist_ok=True)

    summary_rows = []
    detail_rows = []
    bootstrap_export = {}

    for candidate_name in CANDIDATES:
        for c_idx, config_name in enumerate(configs):
            candidate_prob = build_candidate(
                probs, c_idx, candidate_name, task_ids
            )
            mean_f1, per_task = task_mean_f1(
                candidate_prob, task_ids, gts
            )
            baseline_prob = probs[0, c_idx]
            base_mean, _ = task_mean_f1(
                baseline_prob, task_ids, gts
            )
            summary_rows.append({
                "candidate": candidate_name,
                "config": config_name,
                "task_mean_f1": round(mean_f1, 4),
                "delta_vs_prod": round(mean_f1 - base_mean, 4),
            })
            for tid, f1_value in per_task.items():
                detail_rows.append({
                    "candidate": candidate_name,
                    "config": config_name,
                    "task_id": tid,
                    "f1": round(f1_value, 4),
                })

        aligned_index = configs.index(ALIGNED_CONFIG[candidate_name])
        candidate_prob = build_candidate(
            probs, aligned_index, candidate_name, task_ids
        )
        result = bootstrap_difference(
            candidate_prob, probs[0, aligned_index],
            task_ids, gts, args.bootstrap, args.seed,
        )
        bootstrap_export[candidate_name] = {
            "aligned_config": ALIGNED_CONFIG[candidate_name],
            **result,
        }

    summary = pd.DataFrame(summary_rows)
    print("=== Candidate task-mean macro F1 ===")
    print(summary.to_string(index=False))

    detail = pd.DataFrame(detail_rows)
    print("\n=== Per-task detail (aligned configurations only) ===")
    aligned_detail = detail[
        detail.apply(
            lambda row: row["config"]
            == ALIGNED_CONFIG[row["candidate"]],
            axis=1,
        )
    ]
    print(aligned_detail.to_string(index=False))

    print("\n=== Bootstrap against standalone production ===")
    for candidate_name, result in bootstrap_export.items():
        print(f"\n  {candidate_name} ({result['aligned_config']}):")
        for key, value in result.items():
            if key != "aligned_config":
                print(f"    {key}: {value}")

    summary.to_csv(out_dir / "candidates2_summary.csv", index=False)
    detail.to_csv(out_dir / "candidates2_per_task.csv", index=False)
    with open(out_dir / "candidates2_bootstrap.json", "w",
              encoding="utf-8") as f:
        json.dump(bootstrap_export, f, indent=2)

    print(f"\nSaved summary -> {out_dir / 'candidates2_summary.csv'}")
    print(f"Saved per-task detail -> "
          f"{out_dir / 'candidates2_per_task.csv'}")
    print(f"Saved bootstrap -> {out_dir / 'candidates2_bootstrap.json'}")


if __name__ == "__main__":
    main()

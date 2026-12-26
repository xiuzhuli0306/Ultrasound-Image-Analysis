"""Offline diagnosis and family-balanced ablation from cached cls probabilities.

Training-free, GPU-free analysis of the probabilities exported by
verify_cls_unified_tta.py. It answers four questions before any further online
submission:

1. Error taxonomy (E5): for each sample, whether the five-model ensemble
   rescues a production error, introduces a new error, or both fail. The
   both-fail cases are split into "a minority member knows the answer" and
   "no member knows the answer", separating fixable weighting issues from
   irreducible representation failures.
2. Family-balanced weighting (E1): each architecture family (GAP/256,
   GAP+GMP/256, GAP/320) carries one third of the total weight instead of
   letting the two-member families dominate.
3. Confidence-scale audit (E2 go/no-go): per-model entropy and max-probability
   statistics determine whether pre-fusion temperature scaling is motivated.
4. Paired bootstrap intervals for the pre-registered online candidates,
   including the current hybrid35 baseline.

Usage:
    python verify_cls_diagnose_family.py \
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


def detect_duplicates(probs: np.ndarray):
    """Group model indices whose probabilities are identical across configs.

    Args:
        probs: Array [n_models, n_configs, n_samples, n_classes].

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


def apply_override(base_prob: np.ndarray, prod_prob: np.ndarray,
                   task_ids: np.ndarray, override_tasks):
    """Replace ensemble probabilities with production on selected tasks.

    Args:
        base_prob: Ensemble probability matrix [n_samples, n_classes].
        prod_prob: Standalone production probability matrix.
        task_ids: Task identifier of every sample.
        override_tasks: Iterable of task ids that keep production output.

    Returns:
        New probability matrix with the override applied.
    """
    out = base_prob.copy()
    mask = np.isin(task_ids, list(override_tasks))
    out[mask] = prod_prob[mask]
    return out


def diagnose_errors(probs: np.ndarray, member_indices, prod_index: int,
                    config_index: int, task_ids: np.ndarray,
                    labels: np.ndarray):
    """Classify samples by the relationship between production and ensemble.

    Categories:
      rescue             : production wrong, ensemble correct.
      harm               : production correct, ensemble wrong.
      both_correct       : both correct.
      both_wrong_minority: both wrong, but at least one member predicts GT.
      all_fail           : both wrong and no member predicts the GT label.

    Args:
        probs: Full probability array [n_models, n_configs, n_samples, n_cls].
        member_indices: Distinct ensemble member model indices.
        prod_index: Production model index.
        config_index: TTA configuration column to evaluate.
        task_ids: Task identifier of every sample.
        labels: Ground-truth integer label of every sample.

    Returns:
        Dict with the category array, votes, correct-member counts, the
        ensemble probability matrix and per-task summary rows.
    """
    votes = np.stack([
        probs[m, config_index].argmax(axis=1) for m in member_indices
    ], axis=0)
    ensemble_prob = probs[member_indices, config_index].mean(axis=0)
    ensemble_pred = ensemble_prob.argmax(axis=1)
    prod_member_pos = member_indices.index(prod_index)
    prod_pred = votes[prod_member_pos]

    n_correct = np.sum(votes == labels[np.newaxis, :], axis=0)
    prod_correct = prod_pred == labels
    ens_correct = ensemble_pred == labels

    categories = np.empty(len(labels), dtype=object)
    categories[prod_correct & ens_correct] = "both_correct"
    categories[~prod_correct & ens_correct] = "rescue"
    categories[prod_correct & ~ens_correct] = "harm"
    both_wrong = ~prod_correct & ~ens_correct
    categories[both_wrong & (n_correct >= 1)] = "both_wrong_minority"
    categories[both_wrong & (n_correct == 0)] = "all_fail"

    rows = []
    for tid in sorted(set(task_ids)):
        mask = task_ids == tid
        prod_f1, _ = task_mean_f1(
            probs[prod_index, config_index][mask],
            task_ids[mask], labels[mask],
        )
        ens_f1, _ = task_mean_f1(
            ensemble_prob[mask], task_ids[mask], labels[mask]
        )
        row = {
            "task_id": tid,
            "n": int(mask.sum()),
            "prod_f1": round(prod_f1, 4),
            "ensemble_f1": round(ens_f1, 4),
        }
        for category in ("rescue", "harm", "both_wrong_minority",
                         "all_fail"):
            row[category] = int(np.sum(categories[mask] == category))
        rows.append(row)
    return {
        "categories": categories,
        "votes": votes,
        "n_correct_members": n_correct,
        "ensemble_prob": ensemble_prob,
        "per_task_rows": rows,
    }


def disagreement_margin_stats(probs: np.ndarray, member_indices,
                              prod_index: int, config_index: int,
                              diagnosis: dict, labels: np.ndarray):
    """Summarize vote disagreement and probability margins.

    Args:
        probs: Full probability array.
        member_indices: Distinct ensemble member indices.
        prod_index: Production model index.
        config_index: TTA configuration column.
        diagnosis: Output of diagnose_errors.
        labels: Ground-truth labels.

    Returns:
        Dict of printable statistics.
    """
    votes = diagnosis["votes"]
    all_agree = np.all(votes == votes[0], axis=0)
    distinct_votes = np.apply_along_axis(
        lambda column: len(set(column)), axis=0, arr=votes
    )
    ensemble_prob = diagnosis["ensemble_prob"]
    prod_prob = probs[prod_index, config_index]

    def margin_summary(prob):
        ordered = np.sort(prob, axis=1)
        return ordered[:, -1] - ordered[:, -2]

    ens_margins = margin_summary(ensemble_prob)
    prod_margins = margin_summary(prod_prob)
    ens_correct = ensemble_prob.argmax(axis=1) == labels
    return {
        "all_agree_fraction": float(np.mean(all_agree)),
        "mean_distinct_votes": float(np.mean(distinct_votes)),
        "ensemble_margin_correct": float(
            np.mean(ens_margins[ens_correct])
        ),
        "ensemble_margin_wrong": float(
            np.mean(ens_margins[~ens_correct])
        ),
        "prod_margin_mean": float(np.mean(prod_margins)),
        "ensemble_margin_mean": float(np.mean(ens_margins)),
    }


def entropy_table(probs: np.ndarray, member_indices, configs, model_tags):
    """Audit per-model confidence scales for the temperature decision.

    Args:
        probs: Full probability array.
        member_indices: Distinct ensemble member indices.
        configs: Configuration name list.
        model_tags: Checkpoint tag list.

    Returns:
        DataFrame of per-model per-config entropy statistics.
    """
    rows = []
    for m in member_indices:
        for c_idx, config_name in enumerate(configs):
            prob = probs[m, c_idx]
            entropy = -np.sum(prob * np.log(prob + 1e-12), axis=1)
            rows.append({
                "model": model_tags[m],
                "config": config_name,
                "mean_entropy_nats": round(float(np.mean(entropy)), 4),
                "mean_max_prob": round(
                    float(np.mean(prob.max(axis=1))), 4
                ),
            })
    return pd.DataFrame(rows)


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

    duplicate_groups = detect_duplicates(probs)
    print("=== Duplicate model groups (identical probabilities) ===")
    for group in duplicate_groups:
        print(f"  {[model_tags[i] for i in group]} -> indices {group}")

    prod_index = duplicate_groups[0][0]
    gapgmp_indices = [
        i for i, tag in enumerate(model_tags) if "gapgmp" in str(tag)
    ]
    gap320_indices = [
        i for i, tag in enumerate(model_tags) if "gap320" in str(tag)
    ]
    member_indices = sorted(
        [prod_index] + gapgmp_indices + gap320_indices
    )

    if "V4_native" not in configs:
        raise ValueError("The cached npz must contain V4_native.")
    v4_index = configs.index("V4_native")
    v6_index = (
        configs.index("V6_flipscales")
        if "V6_flipscales" in configs else -1
    )

    # Candidate probability matrices, built once per configuration.
    matrices = {}
    for c_idx, config_name in enumerate(configs):
        prod_prob = probs[prod_index, c_idx]
        gapgmp_prob = probs[gapgmp_indices, c_idx].mean(axis=0)
        gap320_prob = probs[gap320_indices, c_idx].mean(axis=0)
        matrices[config_name] = {
            "production": prod_prob,
            "clean_five": probs[member_indices, c_idx].mean(axis=0),
            "family_balanced": (
                prod_prob / 3.0 + gapgmp_prob / 3.0
                + gap320_prob / 3.0
            ),
            "weighted2x": (
                2.0 * prod_prob + gapgmp_prob + gap320_prob
            ) / 4.0,
            "prod_gap320": probs[
                [prod_index] + gap320_indices, c_idx
            ].mean(axis=0),
        }

    anchor_rows = []
    for config_name in configs:
        prod_f1, _ = task_mean_f1(
            matrices[config_name]["production"], task_ids, gts
        )
        for candidate, prob in matrices[config_name].items():
            f1_value, _ = task_mean_f1(prob, task_ids, gts)
            anchor_rows.append({
                "candidate": candidate,
                "config": config_name,
                "task_mean_f1": round(f1_value, 4),
                "delta_vs_prod": round(f1_value - prod_f1, 4),
            })
    anchor_table = pd.DataFrame(anchor_rows)
    print("\n=== Candidate task-mean macro F1 (cached probabilities) ===")
    print(anchor_table.to_string(index=False))

    # E5 error taxonomy on the native and flip-scales configurations.
    diagnostics = {}
    for config_name, c_idx in (
        ("V4_native", v4_index),
        ("V6_flipscales", v6_index),
    ):
        if c_idx < 0:
            continue
        diagnosis = diagnose_errors(
            probs, member_indices, prod_index, c_idx, task_ids, gts
        )
        diagnostics[config_name] = diagnosis
        print(f"\n=== Error taxonomy on {config_name} ===")
        for category in ("rescue", "harm", "both_correct",
                         "both_wrong_minority", "all_fail"):
            count = int(np.sum(diagnosis["categories"] == category))
            print(f"  {category}: {count}")
        print(pd.DataFrame(diagnosis["per_task_rows"]).to_string(index=False))

        prod_wrong = probs[prod_index, c_idx].argmax(axis=1) != gts
        ens_wrong = diagnosis["ensemble_prob"].argmax(axis=1) != gts
        majority_right = diagnosis["n_correct_members"] >= 3
        missed_majority = int(
            np.sum(majority_right & prod_wrong & ens_wrong)
        )
        print(f"  majority-right but ensemble wrong: {missed_majority}")

        stats = disagreement_margin_stats(
            probs, member_indices, prod_index, c_idx, diagnosis, gts
        )
        print("  Disagreement / margin stats:")
        for key, value in stats.items():
            print(f"    {key}: {value:.4f}")

    # E2 confidence-scale audit.
    entropy = entropy_table(probs, member_indices, configs, model_tags)
    print("\n=== Per-model confidence scale (temperature go/no-go) ===")
    print(entropy.to_string(index=False))

    # Paired bootstrap for the pre-registered online candidates.
    hybrid35_v4 = apply_override(
        matrices["V4_native"]["clean_five"],
        matrices["V4_native"]["production"],
        task_ids, ("CLS_03", "CLS_05"),
    )
    family_hybrid_v4 = apply_override(
        matrices["V4_native"]["family_balanced"],
        matrices["V4_native"]["production"],
        task_ids, ("CLS_03", "CLS_05"),
    )
    bootstrap_export = {
        "family_hybrid35_vs_hybrid35_V4": bootstrap_difference(
            family_hybrid_v4, hybrid35_v4, task_ids, gts,
            args.bootstrap, args.seed,
        ),
        "family_vs_clean_five_V4": bootstrap_difference(
            matrices["V4_native"]["family_balanced"],
            matrices["V4_native"]["clean_five"],
            task_ids, gts, args.bootstrap, args.seed,
        ),
    }
    if v6_index >= 0:
        bootstrap_export["prod_gap320_V6_vs_hybrid35_V4"] = (
            bootstrap_difference(
                matrices["V6_flipscales"]["prod_gap320"],
                hybrid35_v4, task_ids, gts,
                args.bootstrap, args.seed,
            )
        )

    print("\n=== Paired bootstrap intervals ===")
    for name, result in bootstrap_export.items():
        print(f"\n  {name}:")
        for key, value in result.items():
            print(f"    {key}: {value}")

    anchor_table.to_csv(
        out_dir / "family_anchor_summary.csv", index=False
    )
    entropy.to_csv(out_dir / "family_entropy_summary.csv", index=False)
    for config_name, diagnosis in diagnostics.items():
        pd.DataFrame(diagnosis["per_task_rows"]).to_csv(
            out_dir / f"family_error_taxonomy_{config_name}.csv",
            index=False,
        )
    with open(out_dir / "family_bootstrap.json", "w",
              encoding="utf-8") as f:
        json.dump(bootstrap_export, f, indent=2)

    print(f"\nSaved anchor table -> {out_dir / 'family_anchor_summary.csv'}")
    print(f"Saved entropy table -> {out_dir / 'family_entropy_summary.csv'}")
    print(f"Saved bootstrap report -> {out_dir / 'family_bootstrap.json'}")


if __name__ == "__main__":
    main()

"""Cross-model complementarity and probability-fusion analysis.

Consumes the per-image probabilities exported by verify_cls_unified_tta.py.
Model index 0 is the external (teammate) model; the remaining models are own
models whose probabilities are averaged into an own ensemble. For every TTA
configuration it reports:

  * a four-way agreement table (both correct / external only / own only /
    both wrong), pooled and per task;
  * linear probability fusion
        P = (1 - alpha) P_external + alpha P_own
    for alpha in {0, 0.25, 0.5, 0.75, 1};
  * geometric-mean (log-probability) fusion at equal weights;
  * per-task degradation guard against the external model;
  * stratified bootstrap confidence intervals for the pre-registered neutral
    alpha = 0.5 fusion on the V4_native production configuration.

The validation set is a sanity check only: alpha = 0.5 is pre-registered and
no winner is selected from these 205 images.

Usage:
    python verify_cls_fusion.py \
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

ALPHAS = (0.0, 0.25, 0.5, 0.75, 1.0)
DEGRADATION_GUARD = 0.02
BOOTSTRAP_CONFIG = "V4_native"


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


def linear_fusion(p_external: np.ndarray, p_own: np.ndarray, alpha: float):
    """Return linearly fused probabilities at the given mixing weight."""
    return (1.0 - alpha) * p_external + alpha * p_own


def geometric_fusion(p_external: np.ndarray, p_own: np.ndarray):
    """Return equal-weight geometric-mean probabilities.

    Padding columns are excluded via the external model's positive-probability
    mask, and each fused row is renormalized to sum to one.

    Args:
        p_external: External-model probability matrix.
        p_own: Own-ensemble probability matrix.

    Returns:
        Renormalized geometric-mean probability matrix.
    """
    valid = p_external > 0.0
    log_ext = np.log(np.clip(p_external, 1e-12, 1.0))
    log_own = np.log(np.clip(p_own, 1e-12, 1.0))
    log_fused = np.where(valid, 0.5 * (log_ext + log_own), -np.inf)
    row_max = np.where(valid, log_fused, -np.inf).max(axis=1, keepdims=True)
    fused = np.where(valid, np.exp(log_fused - row_max), 0.0)
    return fused / fused.sum(axis=1, keepdims=True)


def agreement_table(p_external: np.ndarray, p_own: np.ndarray,
                    task_ids: np.ndarray, labels: np.ndarray):
    """Return pooled and per-task four-way agreement counts.

    Returns:
        Tuple of (pooled dict, per-task dict). Each value maps a category
        ('both_correct', 'external_only', 'own_only', 'both_wrong') to a count.
    """
    ext_correct = p_external.argmax(axis=1) == labels
    own_correct = p_own.argmax(axis=1) == labels

    def counts(mask):
        return {
            "both_correct": int(np.sum(ext_correct[mask] & own_correct[mask])),
            "external_only": int(np.sum(ext_correct[mask] & ~own_correct[mask])),
            "own_only": int(np.sum(~ext_correct[mask] & own_correct[mask])),
            "both_wrong": int(np.sum(~ext_correct[mask] & ~own_correct[mask])),
        }

    pooled = counts(np.ones(len(labels), dtype=bool))
    per_task = {
        tid: counts(task_ids == tid)
        for tid in sorted(set(task_ids))
    }
    return pooled, per_task


def bootstrap_interval(p_external: np.ndarray, p_own: np.ndarray,
                       task_ids: np.ndarray, labels: np.ndarray,
                       n_bootstrap: int, seed: int):
    """Stratified bootstrap of the task-mean F1 difference.

    Resamples are drawn independently within each task so every replicate keeps
    the original per-task sample counts.

    Returns:
        Dict with point estimates, percentile intervals and win frequency.
    """
    rng = np.random.default_rng(seed)
    indices_by_task = {
        tid: np.where(task_ids == tid)[0]
        for tid in sorted(set(task_ids))
    }
    fused = linear_fusion(p_external, p_own, alpha=0.5)
    ext_point, _ = task_mean_f1(p_external, task_ids, labels)
    fus_point, _ = task_mean_f1(fused, task_ids, labels)

    differences, ext_scores, fus_scores = [], [], []
    for _ in range(n_bootstrap):
        sampled = np.concatenate([
            rng.choice(indices, size=len(indices), replace=True)
            for indices in indices_by_task.values()
        ])
        ext_f1, _ = task_mean_f1(
            p_external[sampled], task_ids[sampled], labels[sampled]
        )
        fus_f1, _ = task_mean_f1(
            fused[sampled], task_ids[sampled], labels[sampled]
        )
        ext_scores.append(ext_f1)
        fus_scores.append(fus_f1)
        differences.append(fus_f1 - ext_f1)

    differences = np.asarray(differences)
    return {
        "external_point": ext_point,
        "fusion_point": fus_point,
        "point_difference": fus_point - ext_point,
        "difference_p2.5": float(np.percentile(differences, 2.5)),
        "difference_p50": float(np.percentile(differences, 50.0)),
        "difference_p97.5": float(np.percentile(differences, 97.5)),
        "fusion_win_frequency": float(np.mean(differences > 0.0)),
        "n_bootstrap": n_bootstrap,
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
    n_models = probs.shape[0]
    if n_models < 2:
        raise ValueError("Fusion analysis needs at least two models in the .npz.")

    out_dir = Path(args.out_dir) if args.out_dir else Path(args.probs_npz).parent
    out_dir.mkdir(parents=True, exist_ok=True)

    print(f"External model: {model_tags[0]}")
    print(f"Own models ({n_models - 1}): {list(model_tags[1:])}")

    alpha_rows = []
    agreement_export = {}
    for config_name in configs:
        c_idx = configs.index(config_name)
        p_external = probs[0, c_idx]
        p_own = probs[1:, c_idx].mean(axis=0)

        pooled, per_task = agreement_table(
            p_external, p_own, task_ids, gts
        )
        total = sum(pooled.values())
        agreement_export[config_name] = {
            "pooled": pooled,
            "pooled_share": {
                key: round(value / total, 4) for key, value in pooled.items()
            },
            "per_task": per_task,
        }
        print(f"\n=== {config_name}: pooled agreement (n={total}) ===")
        for key, value in pooled.items():
            print(f"  {key:14s}: {value:3d} ({value / total:.1%})")

        if config_name == BOOTSTRAP_CONFIG:
            print("\n  Per-task agreement counts:")
            for tid, counts in per_task.items():
                print(f"    {tid}: {counts}")

        ext_mean, ext_detail = task_mean_f1(p_external, task_ids, gts)
        for alpha in ALPHAS:
            fused = linear_fusion(p_external, p_own, alpha)
            mean_f1, detail = task_mean_f1(fused, task_ids, gts)
            alpha_rows.append({
                "config": config_name,
                "fusion": "linear",
                "alpha": alpha,
                "task_mean_f1": round(mean_f1, 4),
                "delta_vs_external": round(mean_f1 - ext_mean, 4),
            })
            if alpha == 0.5:
                print(
                    f"  Degradation guard (linear alpha=0.5, threshold "
                    f"{DEGRADATION_GUARD}):"
                )
                flagged = False
                for tid in sorted(detail):
                    task_delta = detail[tid] - ext_detail[tid]
                    if task_delta < -DEGRADATION_GUARD:
                        flagged = True
                        print(f"    [WARN] {tid}: {task_delta:+.4f}")
                if not flagged:
                    print("    no task degrades beyond the noise threshold.")

        geometric = geometric_fusion(p_external, p_own)
        geo_mean, _ = task_mean_f1(geometric, task_ids, gts)
        alpha_rows.append({
            "config": config_name,
            "fusion": "geometric",
            "alpha": 0.5,
            "task_mean_f1": round(geo_mean, 4),
            "delta_vs_external": round(geo_mean - ext_mean, 4),
        })

    alpha_table = pd.DataFrame(alpha_rows)
    print("\n=== Fusion task-mean macro F1 ===")
    print(alpha_table.to_string(index=False))
    alpha_table.to_csv(out_dir / "fusion_alpha_summary.csv", index=False)

    bootstrap_config_index = configs.index(BOOTSTRAP_CONFIG)
    bootstrap_result = bootstrap_interval(
        probs[0, bootstrap_config_index],
        probs[1:, bootstrap_config_index].mean(axis=0),
        task_ids, gts, args.bootstrap, args.seed,
    )
    print(
        f"\n=== Bootstrap on {BOOTSTRAP_CONFIG} (linear alpha=0.5, "
        f"{args.bootstrap} replicates) ==="
    )
    for key, value in bootstrap_result.items():
        print(f"  {key}: {value}")

    with open(out_dir / "fusion_agreement.json", "w", encoding="utf-8") as f:
        json.dump(
            {"agreement": agreement_export, "bootstrap": bootstrap_result},
            f, indent=2,
        )

    print(f"\nSaved fusion table -> {out_dir / 'fusion_alpha_summary.csv'}")
    print(f"Saved agreement/bootstrap report -> "
          f"{out_dir / 'fusion_agreement.json'}")
    print(
        "Pre-registered online candidate: linear alpha=0.5 on V4_native. "
        "A bootstrap interval covering zero means no detectable val gain; "
        "the online leaderboard remains the final judge."
    )


if __name__ == "__main__":
    main()

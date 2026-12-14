"""Evaluation metrics and paired statistical tests for the model ablation (Task 3.5).

Primary metric is PR-AUC (average precision); accuracy is deliberately absent
because of the 8.07 % default rate.

Significance testing note: with 5 CV folds the plain paired t-test is
anti-conservative (fold training sets overlap, so per-fold scores are
correlated) and the Wilcoxon signed-rank test cannot return a two-sided
p-value below 0.0625 for N = 5. We therefore report, side by side:
  - paired t-test (as specified in the plan),
  - Wilcoxon signed-rank (as specified; exact p, floor 0.0625),
  - Nadeau-Bengio corrected resampled t-test (variance corrected for overlap),
  - paired bootstrap CI on the pooled out-of-fold PR-AUC difference.
"""

from __future__ import annotations

from typing import Dict, Tuple

import numpy as np
from scipy import stats
from sklearn.metrics import (
    average_precision_score,
    brier_score_loss,
    f1_score,
    precision_recall_curve,
    precision_score,
    recall_score,
    roc_auc_score,
)


def best_f1_threshold(y_true: np.ndarray, y_score: np.ndarray) -> float:
    """Threshold maximising positive-class F1 (computed on the given data)."""
    prec, rec, thr = precision_recall_curve(y_true, y_score)
    f1 = 2 * prec[:-1] * rec[:-1] / np.maximum(prec[:-1] + rec[:-1], 1e-12)
    return float(thr[int(np.argmax(f1))])


def compute_metrics(
    y_true: np.ndarray,
    y_score: np.ndarray,
    threshold: float = 0.5,
) -> Dict[str, float]:
    """PR-AUC, ROC-AUC, Brier, plus Macro-F1 / precision / recall at two thresholds.

    The "opt" metrics use the F1-optimal threshold found on the same data, so
    they are an optimistic upper bound and are labelled accordingly.
    Precision / recall are for the positive (default) class.
    """
    y_true = np.asarray(y_true)
    out = {
        "pr_auc": average_precision_score(y_true, y_score),
        "roc_auc": roc_auc_score(y_true, y_score),
        "brier": brier_score_loss(y_true, y_score),
    }
    opt = best_f1_threshold(y_true, y_score)
    for tag, t in (("at0.5", threshold), ("opt", opt)):
        pred = (y_score >= t).astype(int)
        out[f"macro_f1_{tag}"] = f1_score(y_true, pred, average="macro", zero_division=0)
        out[f"precision_{tag}"] = precision_score(y_true, pred, zero_division=0)
        out[f"recall_{tag}"] = recall_score(y_true, pred, zero_division=0)
    out["opt_threshold"] = opt
    return out


def paired_tests(
    scores_a: np.ndarray,
    scores_b: np.ndarray,
    n_train: int,
    n_test: int,
) -> Dict[str, float]:
    """Compare per-fold scores of model B against model A (d = B - A, two-sided).

    Returns paired-t, Wilcoxon, and Nadeau-Bengio corrected t statistics/p-values.
    """
    a, b = np.asarray(scores_a, float), np.asarray(scores_b, float)
    d = b - a
    k = len(d)
    t_res = stats.ttest_rel(b, a)
    try:
        w_res = stats.wilcoxon(b, a, method="exact")
        w_stat, w_p = float(w_res.statistic), float(w_res.pvalue)
    except ValueError:  # all differences zero
        w_stat, w_p = float("nan"), 1.0

    var_d = d.var(ddof=1)
    nb_se = np.sqrt((1.0 / k + n_test / n_train) * var_d)
    nb_t = d.mean() / nb_se if nb_se > 0 else float("inf")
    nb_p = 2 * stats.t.sf(abs(nb_t), df=k - 1)

    return {
        "mean_diff": float(d.mean()),
        "sd_diff": float(d.std(ddof=1)),
        "df": k - 1,
        "t_stat": float(t_res.statistic),
        "t_p": float(t_res.pvalue),
        "wilcoxon_stat": w_stat,
        "wilcoxon_p": w_p,
        "nb_t_stat": float(nb_t),
        "nb_p": float(nb_p),
    }


def paired_bootstrap_pr_auc(
    y_true: np.ndarray,
    p_a: np.ndarray,
    p_b: np.ndarray,
    n_boot: int = 500,
    seed: int = 42,
) -> Tuple[float, float, float, float]:
    """Paired bootstrap of PR-AUC(B) - PR-AUC(A) on pooled OOF predictions.

    Returns (observed_diff, ci_low, ci_high, one_sided_p for B > A).
    """
    rng = np.random.default_rng(seed)
    n = len(y_true)
    obs = average_precision_score(y_true, p_b) - average_precision_score(y_true, p_a)
    diffs = np.empty(n_boot)
    for i in range(n_boot):
        idx = rng.integers(0, n, n)
        yt = y_true[idx]
        diffs[i] = average_precision_score(yt, p_b[idx]) - average_precision_score(yt, p_a[idx])
    lo, hi = np.percentile(diffs, [2.5, 97.5])
    p_one = float((np.sum(diffs <= 0) + 1) / (n_boot + 1))
    return float(obs), float(lo), float(hi), p_one

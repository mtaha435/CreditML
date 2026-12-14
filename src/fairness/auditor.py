"""Disparity audit with fairlearn MetricFrame (Task 5.2).

Operating point: binary decisions require a threshold, and Demographic Parity is
extremely sensitive to it (and to differing score scales across models). The
primary audit therefore flags the **top 20 % highest predicted risk** for every
model (matched overall selection rate, so models are comparable); 10 % and 30 %
are reported as sensitivity checks.

Per model x attribute we report per-group selection rate, TPR, FPR, subgroup
PR-AUC / ROC-AUC (MetricFrame), and the aggregate gaps:
  DP  = max-min selection rate            (Demographic Parity Difference)
  EO  = max-min TPR                       (Equal Opportunity Difference, primary)
  FPR = max-min FPR                       (Predictive Equality gap)
Uncertainty: paired bootstrap over applicants (threshold recomputed per resample).
"""

from __future__ import annotations

from typing import Dict, List

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from fairlearn.metrics import (
    MetricFrame, demographic_parity_difference, false_positive_rate, selection_rate, true_positive_rate,
)
from sklearn.metrics import average_precision_score, roc_auc_score

from src.config import FIGURES_DIR, PROCESSED_DATA_DIR, TABLES_DIR, TARGET_COL
from src.fairness.demographic_slicing import attribute_views, load_sensitive_attributes

OOF_DIR = PROCESSED_DATA_DIR / "oof"
AUDIT_MODELS = ["C", "D", "C_U", "D_U"]
PRIMARY_RATE = 0.20
SENSITIVITY_RATES = [0.10, 0.20, 0.30]


def top_rate_threshold(score: np.ndarray, rate: float) -> float:
    """Score above which the top ``rate`` fraction of rows are flagged."""
    return float(np.quantile(score, 1.0 - rate))


def _gaps_fast(y: np.ndarray, pred: np.ndarray, g: np.ndarray, n_groups: int) -> Dict[str, float]:
    """Vectorised DP / EO / FPR gaps from integer group codes."""
    cnt = np.bincount(g, minlength=n_groups).astype(float)
    pos = np.bincount(g, weights=(y == 1), minlength=n_groups)
    neg = cnt - pos
    sel = np.bincount(g, weights=pred, minlength=n_groups)
    tp = np.bincount(g, weights=pred * (y == 1), minlength=n_groups)
    fp = sel - tp
    sr, tpr, fpr = sel / cnt, tp / np.maximum(pos, 1), fp / np.maximum(neg, 1)
    return {"dp": np.ptp(sr), "eo": np.ptp(tpr), "fpr_gap": np.ptp(fpr)}


def audit_model(y: np.ndarray, score: np.ndarray, groups: np.ndarray, rate: float) -> Dict[str, pd.DataFrame]:
    """MetricFrame-based per-group table and aggregate gaps for one model/attribute."""
    pred = (score >= top_rate_threshold(score, rate)).astype(int)
    mf = MetricFrame(
        metrics={"selection_rate": selection_rate, "tpr": true_positive_rate, "fpr": false_positive_rate},
        y_true=y, y_pred=pred, sensitive_features=groups,
    )
    mf_score = MetricFrame(
        metrics={"pr_auc": average_precision_score, "roc_auc": roc_auc_score},
        y_true=y, y_pred=score, sensitive_features=groups,
    )
    by_group = mf.by_group.join(mf_score.by_group)
    by_group["n"] = pd.Series(groups).value_counts()
    by_group["base_rate"] = pd.Series(y).groupby(groups).mean()
    d, s = mf.difference(), mf_score.difference()
    summary = {
        "dp_diff": demographic_parity_difference(y, pred, sensitive_features=groups),
        "eo_diff_tpr": d["tpr"], "fpr_gap": d["fpr"],
        "equalized_odds_diff": max(d["tpr"], d["fpr"]),
        "pr_auc_gap": s["pr_auc"], "roc_auc_gap": s["roc_auc"],
    }
    return {"by_group": by_group, "summary": pd.Series(summary)}


def bootstrap_gaps(y, scores: Dict[str, np.ndarray], groups, rate=PRIMARY_RATE, n_boot=300, seed=42) -> pd.DataFrame:
    """Paired bootstrap of dp/eo/fpr_gap for every model (same resample for all models)."""
    codes, _ = pd.factorize(groups)
    n_groups = codes.max() + 1
    rng = np.random.default_rng(seed)
    rows = []
    for b in range(n_boot):
        idx = rng.integers(0, len(y), len(y))
        for m, sc in scores.items():
            s = sc[idx]
            pred = (s >= np.quantile(s, 1 - rate)).astype(float)
            rows.append({"boot": b, "model": m, **_gaps_fast(y[idx], pred, codes[idx], n_groups)})
    return pd.DataFrame(rows)


def run_audit(n_boot: int = 300) -> None:
    TABLES_DIR.mkdir(parents=True, exist_ok=True)
    FIGURES_DIR.mkdir(parents=True, exist_ok=True)
    y_all = pd.read_parquet(PROCESSED_DATA_DIR / "train_baseline.parquet", columns=[TARGET_COL])[TARGET_COL].to_numpy()
    oof = {m: np.load(OOF_DIR / f"oof_{m}.npy") for m in AUDIT_MODELS}
    views = attribute_views(load_sensitive_attributes())

    group_rows, summary_rows, boot_all, delta_rows = [], [], {}, []
    for attr, (mask, groups) in views.items():
        y = y_all[mask]
        scores = {m: oof[m][mask] for m in AUDIT_MODELS}
        for rate in SENSITIVITY_RATES:
            for m in AUDIT_MODELS:
                res = audit_model(y, scores[m], groups, rate)
                summary_rows.append({"attribute": attr, "model": m, "flag_rate": rate, **res["summary"].to_dict()})
                if rate == PRIMARY_RATE:
                    bg = res["by_group"].reset_index().rename(columns={"index": "group", "sensitive_feature_0": "group"})
                    group_rows.append(bg.assign(attribute=attr, model=m))
        boot = bootstrap_gaps(y, scores, groups, n_boot=n_boot)
        boot_all[attr] = boot
        # Paired differences: does adding relational history change the gap?
        for a, b, label in (("C", "D", "D - C (aware)"), ("C_U", "D_U", "D_U - C_U (unaware)"),
                            ("D", "D_U", "D_U - D (effect of withholding)")):
            for gap in ("dp", "eo", "fpr_gap"):
                pa = boot[boot.model == a].set_index("boot")[gap]
                pb = boot[boot.model == b].set_index("boot")[gap]
                diff = pb - pa
                point_a = [r for r in summary_rows if r["attribute"] == attr and r["model"] == a and r["flag_rate"] == PRIMARY_RATE][0]
                point_b = [r for r in summary_rows if r["attribute"] == attr and r["model"] == b and r["flag_rate"] == PRIMARY_RATE][0]
                key = {"dp": "dp_diff", "eo": "eo_diff_tpr", "fpr_gap": "fpr_gap"}[gap]
                delta_rows.append({
                    "attribute": attr, "comparison": label, "gap": gap,
                    "observed_delta": point_b[key] - point_a[key],
                    "ci_low": diff.quantile(0.025), "ci_high": diff.quantile(0.975),
                    "significant": bool(diff.quantile(0.025) > 0 or diff.quantile(0.975) < 0),
                })

    pd.concat(group_rows).to_csv(TABLES_DIR / "fairness_audit_groups.csv", index=False)
    summ = pd.DataFrame(summary_rows)
    # bootstrap 95% CIs for the primary operating point
    ci = []
    for attr, boot in boot_all.items():
        g = boot.groupby("model")[["dp", "eo", "fpr_gap"]]
        lo, hi = g.quantile(0.025), g.quantile(0.975)
        for m in AUDIT_MODELS:
            ci.append({"attribute": attr, "model": m, "flag_rate": PRIMARY_RATE,
                       "dp_ci_low": lo.loc[m, "dp"], "dp_ci_high": hi.loc[m, "dp"],
                       "eo_ci_low": lo.loc[m, "eo"], "eo_ci_high": hi.loc[m, "eo"]})
    summ = summ.merge(pd.DataFrame(ci), on=["attribute", "model", "flag_rate"], how="left")
    summ.to_csv(TABLES_DIR / "fairness_audit_summary.csv", index=False)
    deltas = pd.DataFrame(delta_rows)
    deltas.to_csv(TABLES_DIR / "fairness_audit_deltas.csv", index=False)

    prim = summ[summ.flag_rate == PRIMARY_RATE]
    print("\nPrimary audit (top-20% flagged):\n", prim[["attribute", "model", "dp_diff", "eo_diff_tpr", "fpr_gap", "pr_auc_gap"]].round(4).to_string(index=False))
    print("\nPaired deltas:\n", deltas.round(4).to_string(index=False))
    _plot(prim)


def _plot(prim: pd.DataFrame) -> None:
    fig, axes = plt.subplots(2, 2, figsize=(12, 8), sharey="row")
    colors = {"C": "#fc8d62", "D": "#b2260e", "C_U": "#8da0cb", "D_U": "#1f4e9c"}
    for j, attr in enumerate(("gender", "age")):
        d = prim[prim.attribute == attr].set_index("model").loc[AUDIT_MODELS]
        for i, (val, lo, hi, title) in enumerate((
            ("dp_diff", "dp_ci_low", "dp_ci_high", "Demographic Parity Difference"),
            ("eo_diff_tpr", "eo_ci_low", "eo_ci_high", "Equal Opportunity Difference (TPR gap)"),
        )):
            ax = axes[i, j]
            err = np.vstack([d[val] - d[lo], d[hi] - d[val]])
            ax.bar(AUDIT_MODELS, d[val], yerr=err, color=[colors[m] for m in AUDIT_MODELS], capsize=4)
            ax.set_title(f"{title} - {attr}", fontsize=11)
            for k, m in enumerate(AUDIT_MODELS):
                ax.text(k, d.loc[m, val], f"{d.loc[m, val]:.3f}", ha="center", va="bottom", fontsize=9)
    fig.suptitle("Fairness disparities at matched 20% flag rate (95% bootstrap CI; _U = unaware of gender/age)", fontsize=12)
    plt.tight_layout()
    plt.savefig(FIGURES_DIR / "fairness_disparity_comparison.png", dpi=200, bbox_inches="tight")
    plt.close()


if __name__ == "__main__":
    run_audit()

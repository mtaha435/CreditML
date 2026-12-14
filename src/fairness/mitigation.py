"""Post-processing mitigation and the utility-fairness Pareto frontier (Tasks 5.3, 5.4).

Leak-free protocol (cross-fitting): for each CV fold k, a fairlearn
``ThresholdOptimizer`` is fit on the out-of-fold scores/labels of the *other four*
folds and applied to fold k. Pooling the five applied folds gives mitigated
predictions for every applicant that never used that applicant's own label.

ThresholdOptimizer returns a randomised classifier (mixes two thresholds per
group for equalized odds), so all metrics are computed from the per-row
probability of predicting 1 (``_pmf_predict``) -- exact expectations, no sampling noise.

Unconstrained baseline: a single global threshold maximising balanced accuracy
(the same objective given to ThresholdOptimizer), chosen on the fit folds.

Pareto sweep: fairlearn has no relaxation knob, so the 20 frontier points are the
convex mixtures  pmf(lambda) = (1-lambda)*pmf_unconstrained + lambda*pmf_mitigated,
lambda in [0, 1] -- each is itself a valid randomised classifier.
"""

from __future__ import annotations

from typing import Dict, Tuple

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from fairlearn.postprocessing import ThresholdOptimizer
from sklearn.base import BaseEstimator, ClassifierMixin
from sklearn.metrics import average_precision_score, roc_curve

from src.config import FIGURES_DIR, FOLD_SPLITS_PATH, N_FOLDS, PROCESSED_DATA_DIR, TABLES_DIR, TARGET_COL
from src.fairness.demographic_slicing import attribute_views, load_sensitive_attributes
from src.utils.splitting import load_fold_splits

OOF_DIR = PROCESSED_DATA_DIR / "oof"
N_LAMBDA = 20
CONSTRAINTS = ("equalized_odds", "true_positive_rate_parity")


class ScoreEstimator(BaseEstimator, ClassifierMixin):
    """Pass-through 'fitted estimator': the single feature column already is P(default)."""

    def fit(self, X=None, y=None):
        self.classes_ = np.array([0, 1])
        return self

    def predict_proba(self, X):
        s = np.asarray(X, dtype=float).reshape(-1)
        return np.column_stack([1.0 - s, s])


def balanced_accuracy_threshold(y: np.ndarray, score: np.ndarray) -> float:
    fpr, tpr, thr = roc_curve(y, score)
    return float(thr[int(np.argmax((tpr + 1 - fpr) / 2))])


def expected_metrics(y: np.ndarray, pmf: np.ndarray, g: np.ndarray) -> Dict[str, float]:
    """Expected utility and disparity metrics of a randomised classifier."""
    pos, neg = (y == 1), (y == 0)
    tp, fp = (pmf * pos).sum(), (pmf * neg).sum()
    fn, tn = pos.sum() - tp, neg.sum() - fp
    tpr, tnr = tp / pos.sum(), tn / neg.sum()
    f1_pos = 2 * tp / (2 * tp + fp + fn)
    f1_neg = 2 * tn / (2 * tn + fn + fp)
    sr, tprs, fprs = [], [], []
    for grp in np.unique(g):
        m = g == grp
        sr.append(pmf[m].mean())
        tprs.append(pmf[m & pos].sum() / max((m & pos).sum(), 1))
        fprs.append(pmf[m & neg].sum() / max((m & neg).sum(), 1))
    return {
        "pr_auc_pmf": average_precision_score(y, pmf),
        "macro_f1": (f1_pos + f1_neg) / 2, "balanced_acc": (tpr + tnr) / 2,
        "selection_rate": pmf.mean(), "tpr": tpr, "fpr": 1 - tnr,
        "dp_diff": np.ptp(sr), "eo_diff_tpr": np.ptp(tprs), "fpr_gap": np.ptp(fprs),
        "equalized_odds_diff": max(np.ptp(tprs), np.ptp(fprs)),
    }


def cross_fit(y: np.ndarray, score: np.ndarray, g: np.ndarray, rows: np.ndarray, splits, constraint: str
              ) -> Tuple[np.ndarray, np.ndarray]:
    """Return (pmf_unconstrained, pmf_mitigated) over ``rows`` (a boolean mask of valid rows)."""
    n = len(y)
    pmf_raw, pmf_mit = np.full(n, np.nan), np.full(n, np.nan)
    gfull = np.full(n, "", dtype=object)
    gfull[rows] = g
    for k in range(N_FOLDS):
        va = np.zeros(n, bool); va[splits[k]["val"]] = True
        fit, ev = rows & ~va, rows & va
        thr = balanced_accuracy_threshold(y[fit], score[fit])
        pmf_raw[ev] = (score[ev] >= thr).astype(float)
        to = ThresholdOptimizer(
            estimator=ScoreEstimator().fit(), constraints=constraint,
            objective="balanced_accuracy_score", prefit=True, predict_method="predict_proba",
        )
        to.fit(pd.DataFrame({"s": score[fit]}), y[fit], sensitive_features=gfull[fit])
        pmf_mit[ev] = to._pmf_predict(pd.DataFrame({"s": score[ev]}), sensitive_features=gfull[ev])[:, 1]
        print(f"    fold {k} done")
    return pmf_raw[rows], pmf_mit[rows]


def run_mitigation(models=("D", "D_U")) -> None:
    TABLES_DIR.mkdir(parents=True, exist_ok=True)
    FIGURES_DIR.mkdir(parents=True, exist_ok=True)
    y_all = pd.read_parquet(PROCESSED_DATA_DIR / "train_baseline.parquet", columns=[TARGET_COL])[TARGET_COL].to_numpy()
    oof = {m: np.load(OOF_DIR / f"oof_{m}.npy") for m in ("C", "D", "D_U")}
    splits = load_fold_splits(FOLD_SPLITS_PATH)
    views = attribute_views(load_sensitive_attributes())

    frontier, summary = [], []
    raw_points = []
    for attr, (mask, g) in views.items():
        y = y_all[mask]
        # Raw (unmitigated) Model C / D / D_U at cross-fitted balanced-accuracy thresholds
        for m in ("C", "D", "D_U"):
            sc = oof[m]
            pmf = np.full(len(y_all), np.nan)
            for k in range(N_FOLDS):
                va = np.zeros(len(y_all), bool); va[splits[k]["val"]] = True
                thr = balanced_accuracy_threshold(y_all[mask & ~va], sc[mask & ~va])
                pmf[mask & va] = (sc[mask & va] >= thr)
            raw_points.append({"attribute": attr, "model": m, "variant": "raw", **expected_metrics(y, pmf[mask], g)})
        for m in models:
            for cons in CONSTRAINTS:
                print(f"[{attr}] model {m}, constraint {cons}")
                pmf_raw, pmf_mit = cross_fit(y_all, oof[m], g, mask, splits, cons)
                for lam in np.linspace(0, 1, N_LAMBDA):
                    pmf = (1 - lam) * pmf_raw + lam * pmf_mit
                    frontier.append({"attribute": attr, "model": m, "constraint": cons, "lambda": lam,
                                     **expected_metrics(y, pmf, g)})
                summary.append({"attribute": attr, "model": m, "constraint": cons, "variant": "unconstrained",
                                **expected_metrics(y, pmf_raw, g)})
                summary.append({"attribute": attr, "model": m, "constraint": cons, "variant": "mitigated",
                                **expected_metrics(y, pmf_mit, g)})
    front = pd.DataFrame(frontier)
    front.to_csv(TABLES_DIR / "pareto_frontier_points.csv", index=False)
    raw = pd.DataFrame(raw_points)
    raw.to_csv(TABLES_DIR / "fairness_raw_operating_points.csv", index=False)
    summ = pd.DataFrame(summary)
    summ.to_csv(TABLES_DIR / "fairness_mitigation_summary.csv", index=False)

    cost = _cost_of_fairness(front, summ)
    cost.to_csv(TABLES_DIR / "cost_of_fairness.csv", index=False)
    print("\nRaw operating points:\n", raw[["attribute", "model", "macro_f1", "balanced_acc", "dp_diff", "eo_diff_tpr", "fpr_gap"]].round(4).to_string(index=False))
    print("\nMitigation summary:\n", summ[["attribute", "model", "constraint", "variant", "macro_f1", "balanced_acc", "pr_auc_pmf", "dp_diff", "eo_diff_tpr", "fpr_gap"]].round(4).to_string(index=False))
    print("\nCost of fairness:\n", cost.round(4).to_string(index=False))
    _plot_pareto(front, raw)


def _cost_of_fairness(front: pd.DataFrame, summ: pd.DataFrame) -> pd.DataFrame:
    """Utility lost per unit of EO-gap reduction, full mitigation and at the 50 %-reduction point."""
    rows = []
    for (attr, m, cons), f in front.groupby(["attribute", "model", "constraint"]):
        f = f.sort_values("lambda")
        base, full = f.iloc[0], f.iloc[-1]
        half = f[f["eo_diff_tpr"] <= base["eo_diff_tpr"] / 2]
        for label, pt in (("full", full), ("half_gap", half.iloc[0] if len(half) else None)):
            if pt is None:
                continue
            d_eo = base["eo_diff_tpr"] - pt["eo_diff_tpr"]
            rows.append({
                "attribute": attr, "model": m, "constraint": cons, "point": label, "lambda": pt["lambda"],
                "eo_gap_before": base["eo_diff_tpr"], "eo_gap_after": pt["eo_diff_tpr"],
                "delta_macro_f1": base["macro_f1"] - pt["macro_f1"],
                "delta_balanced_acc": base["balanced_acc"] - pt["balanced_acc"],
                "delta_pr_auc_pmf": base["pr_auc_pmf"] - pt["pr_auc_pmf"],
                "cost_f1_per_eo": (base["macro_f1"] - pt["macro_f1"]) / d_eo if d_eo > 1e-9 else np.nan,
                "cost_pr_auc_per_eo": (base["pr_auc_pmf"] - pt["pr_auc_pmf"]) / d_eo if d_eo > 1e-9 else np.nan,
            })
    return pd.DataFrame(rows)


def _plot_pareto(front: pd.DataFrame, raw: pd.DataFrame) -> None:
    fig, axes = plt.subplots(1, 2, figsize=(15, 6))
    styles = {("D", "equalized_odds"): ("#b2260e", "-", "D + equalized odds"),
              ("D", "true_positive_rate_parity"): ("#b2260e", "--", "D + TPR parity"),
              ("D_U", "equalized_odds"): ("#1f4e9c", "-", "D_U + equalized odds"),
              ("D_U", "true_positive_rate_parity"): ("#1f4e9c", "--", "D_U + TPR parity")}
    marks = {"C": ("#fc8d62", "s"), "D": ("#b2260e", "o"), "D_U": ("#1f4e9c", "o")}
    for ax, attr in zip(axes, ("gender", "age")):
        for (m, cons), (c, ls, lab) in styles.items():
            f = front[(front.attribute == attr) & (front.model == m) & (front.constraint == cons)].sort_values("lambda")
            ax.plot(f["eo_diff_tpr"], f["macro_f1"], color=c, ls=ls, lw=2, marker=".", label=lab)
            ax.scatter(f["eo_diff_tpr"].iloc[-1], f["macro_f1"].iloc[-1], color=c, marker="*", s=180, zorder=5, edgecolor="k")
        for _, r in raw[raw.attribute == attr].iterrows():
            c, mk = marks[r["model"]]
            ax.scatter(r["eo_diff_tpr"], r["macro_f1"], color=c, marker=mk, s=110, zorder=6, edgecolor="k")
            ax.annotate(f"raw {r['model']}", (r["eo_diff_tpr"], r["macro_f1"]), textcoords="offset points", xytext=(6, 6), fontsize=9)
        ax.set_xlabel("Equal Opportunity Difference (TPR gap)  ->  0 is fairer")
        ax.set_ylabel("Macro F1 (utility)")
        ax.set_title(f"Utility-fairness trade-off, {attr} (stars = fully mitigated)")
        ax.grid(alpha=0.3)
        ax.legend(fontsize=8)
    plt.tight_layout()
    plt.savefig(FIGURES_DIR / "pareto_fairness_utility_curve.png", dpi=200, bbox_inches="tight")
    plt.close()


if __name__ == "__main__":
    run_mitigation()

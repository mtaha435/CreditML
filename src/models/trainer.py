"""5-fold training harness, OOF collection, and ablation evaluation (Phase 3).

Usage::

    python -m src.models.trainer train A B C D     # train (skips models with cached OOF)
    python -m src.models.trainer evaluate          # metrics, tests, figure, tables

Models: A = LogReg/application, B = LogReg/relational,
        C = LightGBM/application, D = LightGBM/relational.

OOF predictions are cached in data/processed/oof/oof_<model>.npy (row order of
the feature matrix), so evaluation and later phases never retrain.
"""

from __future__ import annotations

import argparse
import time
from typing import Dict, Tuple

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.metrics import precision_recall_curve, roc_curve

from src.config import (
    FIGURES_DIR, FOLD_SPLITS_PATH, MODELS_DIR, N_FOLDS, PRIMARY_ID,
    PROCESSED_DATA_DIR, TABLES_DIR, TARGET_COL,
)
from src.models.baseline_logistic import fit_predict_logistic
from src.models.lightgbm_model import fit_predict_lgbm
from src.utils.metrics import compute_metrics, paired_bootstrap_pr_auc, paired_tests
from src.utils.splitting import load_fold_splits

OOF_DIR = PROCESSED_DATA_DIR / "oof"

# Columns withheld from the "unaware" variants (Phase 5): the protected attributes
# plus the one engineered ratio that is a direct function of age.
UNAWARE_EXCLUDE = ("CODE_GENDER", "DAYS_BIRTH", "RATIO_EMPLOYED_TO_BIRTH")

# model -> (estimator family, feature set, excluded columns)
MODEL_SPECS: Dict[str, Tuple[str, str, Tuple[str, ...]]] = {
    "A": ("logistic", "baseline", ()),
    "B": ("logistic", "relational", ()),
    "C": ("lightgbm", "baseline", ()),
    "D": ("lightgbm", "relational", ()),
    # Fairness-through-unawareness variants of C and D (Task 5.1)
    "C_U": ("lightgbm", "baseline", UNAWARE_EXCLUDE),
    "D_U": ("lightgbm", "relational", UNAWARE_EXCLUDE),
}
ABLATION_MODELS = ["A", "B", "C", "D"]  # Phase 3 comparison set
MODEL_LABELS = {
    "A": "A: LogReg (application)", "B": "B: LogReg (+relational)",
    "C": "C: LightGBM (application)", "D": "D: LightGBM (+relational)",
}

# Kaggle sentinel for "unemployed/pensioner" in DAYS_EMPLOYED (a 1000-year tenure)
DAYS_EMPLOYED_SENTINEL = 365243


def load_matrix(feature_set: str, exclude: Tuple[str, ...] = ()) -> Tuple[pd.DataFrame, np.ndarray]:
    """Load a feature matrix, returning (features, target).

    Cleaning shared by every model: drop ID/target, turn the DAYS_EMPLOYED
    sentinel into NaN, and map +/-inf (from ratio features) to NaN. These are
    row-wise, label-free operations, so they are leak-free to do before splitting.
    """
    df = pd.read_parquet(PROCESSED_DATA_DIR / f"train_{feature_set}.parquet")
    y = df[TARGET_COL].to_numpy(dtype=np.int8)
    X = df.drop(columns=[TARGET_COL, PRIMARY_ID, *[c for c in exclude if c in df.columns]])
    if "DAYS_EMPLOYED" in X:
        X["DAYS_EMPLOYED"] = X["DAYS_EMPLOYED"].replace(DAYS_EMPLOYED_SENTINEL, np.nan)
    # String columns -> category (levels are label-free; needed by LightGBM, handled in LogReg)
    str_cols = X.columns[~X.dtypes.map(lambda d: pd.api.types.is_numeric_dtype(d) or isinstance(d, pd.CategoricalDtype))]
    X[str_cols] = X[str_cols].astype("category")
    num = X.select_dtypes(include="number").columns
    X[num] = X[num].replace([np.inf, -np.inf], np.nan)
    return X, y


def train_model(name: str, force: bool = False) -> np.ndarray:
    """Train one model across all folds; return (and cache) the OOF probabilities."""
    family, feature_set, exclude = MODEL_SPECS[name]
    OOF_DIR.mkdir(parents=True, exist_ok=True)
    oof_path = OOF_DIR / f"oof_{name}.npy"
    if oof_path.exists() and not force:
        print(f"[Model {name}] cached OOF found -> skipping")
        return np.load(oof_path)

    X, y = load_matrix(feature_set, exclude)
    splits = load_fold_splits(FOLD_SPLITS_PATH)
    oof = np.full(len(y), np.nan, dtype=np.float64)
    MODELS_DIR.mkdir(parents=True, exist_ok=True)
    fold_rows = []

    for k in range(N_FOLDS):
        t0 = time.time()
        tr, va = splits[k]["train"], splits[k]["val"]
        Xtr, Xva = X.iloc[tr], X.iloc[va]
        if family == "logistic":
            p, meta = fit_predict_logistic(Xtr, y[tr], Xva)
        else:
            p, clf, meta = fit_predict_lgbm(Xtr, y[tr], Xva)
            clf.booster_.save_model(str(MODELS_DIR / f"lgb_model_{name.lower()}_fold_{k}.txt"))
        oof[va] = p
        m = compute_metrics(y[va], p)
        fold_rows.append({"model": name, "fold": k, **m, **meta})
        print(f"[Model {name}] fold {k}: PR-AUC={m['pr_auc']:.4f} ROC-AUC={m['roc_auc']:.4f} "
              f"{meta} ({time.time() - t0:.0f}s)")

    assert not np.isnan(oof).any(), "OOF has unfilled rows"
    np.save(oof_path, oof)
    pd.DataFrame(fold_rows).to_csv(OOF_DIR / f"fold_metrics_{name}.csv", index=False)
    return oof


# ---------------------------------------------------------------------------
# Evaluation (Task 3.5)
# ---------------------------------------------------------------------------

def _latex_table(summary: pd.DataFrame) -> str:
    cols = [("pr_auc", "PR-AUC"), ("roc_auc", "ROC-AUC"), ("macro_f1_at0.5", "Macro-F1@0.5"),
            ("macro_f1_opt", "Macro-F1 (opt)"), ("brier", "Brier")]
    lines = ["\\begin{tabular}{l" + "c" * len(cols) + "}", "\\toprule",
             "Model & " + " & ".join(c[1] for c in cols) + " \\\\", "\\midrule"]
    for name, row in summary.iterrows():
        cells = [f"{row[c + '_mean']:.4f} $\\pm$ {row[c + '_std']:.4f}" for c, _ in cols]
        lines.append(f"{MODEL_LABELS[name]} & " + " & ".join(cells) + " \\\\")
    lines += ["\\bottomrule", "\\end{tabular}"]
    return "\n".join(lines)


def evaluate_all(n_boot: int = 500) -> None:
    """Compute metrics, paired tests, the PR/ROC figure, and the LaTeX/CSV tables."""
    TABLES_DIR.mkdir(parents=True, exist_ok=True)
    FIGURES_DIR.mkdir(parents=True, exist_ok=True)
    y = pd.read_parquet(PROCESSED_DATA_DIR / "train_baseline.parquet", columns=[TARGET_COL])[TARGET_COL].to_numpy()
    splits = load_fold_splits(FOLD_SPLITS_PATH)
    oof = {m: np.load(OOF_DIR / f"oof_{m}.npy") for m in ABLATION_MODELS}

    # Per-fold metrics (recomputed from OOF so the table always matches the cache)
    rows = []
    for m, p in oof.items():
        for k in range(N_FOLDS):
            va = splits[k]["val"]
            rows.append({"model": m, "fold": k, **compute_metrics(y[va], p[va])})
    fold_df = pd.DataFrame(rows)
    fold_df.to_csv(TABLES_DIR / "ablation_fold_metrics.csv", index=False)

    metric_cols = [c for c in fold_df.columns if c not in ("model", "fold")]
    agg = fold_df.groupby("model")[metric_cols].agg(["mean", "std"])
    agg.columns = [f"{a}_{b}" for a, b in agg.columns]
    pooled = pd.DataFrame({m: compute_metrics(y, p) for m, p in oof.items()}).T
    pooled.columns = [f"pooled_{c}" for c in pooled.columns]
    summary = agg.join(pooled)
    summary.to_csv(TABLES_DIR / "ablation_summary_metrics.csv")
    (TABLES_DIR / "ablation_metrics_table.tex").write_text(_latex_table(summary))
    print("\n" + summary[["pr_auc_mean", "pr_auc_std", "roc_auc_mean", "roc_auc_std",
                          "macro_f1_opt_mean", "brier_mean"]].round(4).to_string())

    # Paired tests (A->B linear, C->D non-linear)
    n_tr, n_te = len(splits[0]["train"]), len(splits[0]["val"])
    test_rows = []
    for a, b, label in (("A", "B", "Linear: B vs A"), ("C", "D", "Non-linear: D vs C")):
        for metric in ("pr_auc", "roc_auc"):
            sa = fold_df[fold_df.model == a].sort_values("fold")[metric].to_numpy()
            sb = fold_df[fold_df.model == b].sort_values("fold")[metric].to_numpy()
            res = paired_tests(sa, sb, n_tr, n_te)
            row = {"comparison": label, "metric": metric, **res}
            if metric == "pr_auc":
                obs, lo, hi, p1 = paired_bootstrap_pr_auc(y, oof[a], oof[b], n_boot=n_boot)
                row.update(pooled_diff=obs, boot_ci_low=lo, boot_ci_high=hi, boot_p_one_sided=p1)
            test_rows.append(row)
    tests = pd.DataFrame(test_rows)
    tests.to_csv(TABLES_DIR / "paired_ttest_significance.csv", index=False)
    print("\n" + tests.round(5).to_string(index=False))

    # PR + ROC curves on one canvas (pooled OOF)
    fig, (ax_pr, ax_roc) = plt.subplots(1, 2, figsize=(14, 6))
    colors = {"A": "#8da0cb", "B": "#1f4e9c", "C": "#fc8d62", "D": "#b2260e"}
    for m, p in oof.items():
        pr, rc, _ = precision_recall_curve(y, p)
        fpr, tpr, _ = roc_curve(y, p)
        ax_pr.plot(rc, pr, color=colors[m], lw=2,
                   label=f"{MODEL_LABELS[m]} (AP={summary.loc[m, 'pooled_pr_auc']:.3f})")
        ax_roc.plot(fpr, tpr, color=colors[m], lw=2,
                    label=f"{MODEL_LABELS[m]} (AUC={summary.loc[m, 'pooled_roc_auc']:.3f})")
    ax_pr.axhline(y.mean(), color="grey", ls="--", lw=1, label=f"Base rate {y.mean():.3f}")
    ax_roc.plot([0, 1], [0, 1], color="grey", ls="--", lw=1)
    ax_pr.set(xlabel="Recall", ylabel="Precision", title="Precision-Recall (pooled OOF)")
    ax_roc.set(xlabel="False positive rate", ylabel="True positive rate", title="ROC (pooled OOF)")
    ax_pr.legend(fontsize=9); ax_roc.legend(fontsize=9, loc="lower right")
    plt.tight_layout()
    plt.savefig(FIGURES_DIR / "pr_roc_curves_ablation.png", dpi=200, bbox_inches="tight")
    plt.close()
    print(f"\nSaved figure/tables to {FIGURES_DIR} and {TABLES_DIR}")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("action", choices=["train", "evaluate"])
    ap.add_argument("models", nargs="*", default=ABLATION_MODELS)
    ap.add_argument("--force", action="store_true")
    ap.add_argument("--n-boot", type=int, default=500)
    a = ap.parse_args()
    if a.action == "train":
        for mname in a.models:
            train_model(mname, force=a.force)
    else:
        evaluate_all(n_boot=a.n_boot)

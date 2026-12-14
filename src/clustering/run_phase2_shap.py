"""Phase 2b: K-Means on only the top-SHAP features (supervisor-suggested variant).

Instead of clustering the full behavioural subspace (168 columns), cluster on
the N numeric features with the highest mean |SHAP| in Model D. Two candidate
pools are compared:

  behavioral : BUREAU_/PREV_/behavioural RATIO_ columns only (same universe as
               Phase 2, just ranked and truncated by SHAP) -> still "behaviour"
  all        : any numeric feature (adds EXT_SOURCE_*, AMT_ANNUITY, ...), with
               the protected attributes withheld (gender, age, employed/birth)

Feature-selection leakage: the global SHAP ranking was computed from OOF
predictions on all rows, so it carries label information, and clusters built
from it will associate with default more easily than label-blind clusters.
To bound this, every config is also re-run with a per-fold ranking taken from
that fold's Model D booster (split-gain importance, training rows only), which
never sees the validation labels. The chi-square p-values are descriptive of
risk stratification, not an independent test of unsupervised structure.

Outputs (the original Phase 2 files are not touched):
  reports/tables/cluster_shap_summary.csv           one row per config x source x fold
  reports/tables/cluster_shap_features.csv          selected features per config
  reports/tables/cluster_shap_<pool>_top<N>_stats.csv / _chi_square.csv
  reports/figures/cluster_shap_<pool>_top<N>_{rates,elbow}.png

Usage::  python -m src.clustering.run_phase2_shap
"""

from __future__ import annotations

import warnings
from typing import Dict, List

import lightgbm as lgb
import numpy as np
import pandas as pd

from src.clustering.kmeans_optimizer import (
    K_RANGE, KMeansClusterer, plot_elbow_silhouette, run_kmeans_sweep, select_optimal_k,
)
from src.clustering.preprocessor import BehavioralPreprocessor, isolate_behavioral_features
from src.clustering.profile_evaluator import (
    assign_archetypes, chi_square_test, compute_cluster_profiles, compute_cluster_risk,
    plot_cluster_default_rates,
)
from src.config import (
    FIGURES_DIR, FOLD_SPLITS_PATH, MODELS_DIR, N_FOLDS, PRIMARY_ID, PROCESSED_DATA_DIR,
    TABLES_DIR, TARGET_COL,
)
from src.models.trainer import UNAWARE_EXCLUDE
from src.utils.splitting import load_fold_splits

POOLS = ("behavioral", "all")
TOP_N = (10, 20)


def candidate_pool(df: pd.DataFrame, pool: str) -> List[str]:
    """Numeric columns eligible for clustering under a pool definition."""
    if pool == "behavioral":
        return list(isolate_behavioral_features(df, id_cols=[PRIMARY_ID]).columns)
    num = df.select_dtypes(include="number").columns
    drop = {TARGET_COL, PRIMARY_ID, *UNAWARE_EXCLUDE}
    return [c for c in num if c not in drop]


def clean_numeric(df: pd.DataFrame) -> pd.DataFrame:
    """Label-free cleaning so non-behavioural columns suit log1p + scaling.

    DAYS_EMPLOYED sentinel -> NaN; +/-inf -> NaN; columns that are entirely
    <= 0 (the DAYS_* convention) are sign-flipped, because the shared log1p
    step clips negatives to 0 and would otherwise erase them.
    """
    out = df.copy()
    if "DAYS_EMPLOYED" in out:
        out["DAYS_EMPLOYED"] = out["DAYS_EMPLOYED"].replace(365243, np.nan)
    num = out.select_dtypes(include="number").columns
    out[num] = out[num].replace([np.inf, -np.inf], np.nan)
    for c in num:
        if out[c].max() <= 0 and out[c].min() < 0:
            out[c] = -out[c]
    return out


def rank_global_shap(pool_cols: List[str]) -> List[str]:
    """Pool columns ordered by global mean |SHAP| (Model D, pooled OOF)."""
    g = pd.read_csv(TABLES_DIR / "shap_global_importance.csv")
    return [f for f in g.sort_values("mean_abs_shap", ascending=False).feature if f in set(pool_cols)]


def rank_fold_gain(pool_cols: List[str], fold: int) -> List[str]:
    """Pool columns ordered by split-gain in the fold's Model D booster (train rows only)."""
    b = lgb.Booster(model_file=str(MODELS_DIR / f"lgb_model_d_fold_{fold}.txt"))
    imp = pd.Series(b.feature_importance("gain"), index=b.feature_name())
    imp = imp[imp.index.isin(pool_cols)].sort_values(ascending=False)
    return list(imp.index)


def _fit_cluster(Xtr: pd.DataFrame, Xva: pd.DataFrame, k: int):
    bp = BehavioralPreprocessor(variance_target=0.90)
    Ztr, Zva = bp.fit_transform(Xtr, Xva)
    km = KMeansClusterer(n_clusters=k)
    km.fit_predict(Ztr)
    return bp, Ztr, km, km.predict(Zva)


def run_config(df: pd.DataFrame, splits: Dict, pool: str, n: int) -> List[dict]:
    tag = f"{pool}_top{n}"
    cols_pool = candidate_pool(df, pool)
    top = rank_global_shap(cols_pool)[:n]
    print(f"\n=== {tag}: {top}")
    rows, feat_rows = [], [{"config": tag, "rank": i + 1, "feature": f} for i, f in enumerate(top)]

    # ---- fold 0 with the global SHAP ranking: k sweep, profile, figures
    tr, va = df.iloc[splits[0]["train"]].reset_index(drop=True), df.iloc[splits[0]["val"]].reset_index(drop=True)
    bp = BehavioralPreprocessor(variance_target=0.90)
    Ztr, Zva = bp.fit_transform(tr[top], va[top])
    sweep = run_kmeans_sweep(Ztr, K_RANGE)
    k = select_optimal_k(sweep)
    plot_elbow_silhouette(sweep, k, FIGURES_DIR / f"cluster_shap_{tag}_elbow.png")
    km = KMeansClusterer(n_clusters=k)
    km.fit_predict(Ztr)
    lab = km.predict(Zva)
    yv = va[TARGET_COL].to_numpy(dtype=np.float32)
    risk = assign_archetypes(compute_cluster_risk(lab, yv), va[top], lab)
    chi = chi_square_test(lab, yv)
    plot_cluster_default_rates(risk, chi, FIGURES_DIR / f"cluster_shap_{tag}_rates.png")
    # (not save_cluster_stats: it always writes the shared cluster_chi_square.csv,
    # which would overwrite the original Phase 2 result)
    prof = compute_cluster_profiles(lab, va[top], yv)
    risk.merge(prof.reset_index(), on="cluster", how="left", suffixes=("", "_median")).to_csv(
        TABLES_DIR / f"cluster_shap_{tag}_stats.csv", index=False)
    pd.DataFrame([chi]).to_csv(TABLES_DIR / f"cluster_shap_{tag}_chi_square.csv", index=False)
    sil = float(sweep.loc[sweep.k == k, "silhouette"].iloc[0])
    print(risk[["cluster", "archetype", "n", "default_rate", "relative_risk"]].to_string(index=False))

    # ---- all folds, k* fixed, two feature-selection sources
    for source in ("shap_global", "fold_gain"):
        for f in range(N_FOLDS):
            cols = top if source == "shap_global" else rank_fold_gain(cols_pool, f)[:n]
            if source == "fold_gain":
                feat_rows += [{"config": f"{tag}|gain|fold{f}", "rank": i + 1, "feature": c} for i, c in enumerate(cols)]
            trf, vaf = df.iloc[splits[f]["train"]].reset_index(drop=True), df.iloc[splits[f]["val"]].reset_index(drop=True)
            _, _, _, labf = _fit_cluster(trf[cols], vaf[cols], k)
            yf = vaf[TARGET_COL].to_numpy(dtype=np.float32)
            r, c = compute_cluster_risk(labf, yf), chi_square_test(labf, yf)
            rows.append({
                "pool": pool, "top_n": n, "source": source, "fold": f, "k": k,
                "silhouette_fold0": sil if f == 0 else np.nan,
                "chi2": c["chi2"], "p_value": c["p_value"], "min_default_rate": r["default_rate"].min(),
                "max_default_rate": r["default_rate"].max(),
                "overlap_with_global": len(set(cols) & set(top)),
            })
    pd.DataFrame(feat_rows).to_csv(TABLES_DIR / f"cluster_shap_features_{tag}.csv", index=False)
    return rows


def main() -> None:
    warnings.filterwarnings("ignore")
    df = clean_numeric(pd.read_parquet(PROCESSED_DATA_DIR / "train_relational.parquet"))
    splits = load_fold_splits(FOLD_SPLITS_PATH)
    rows: List[dict] = []
    for pool in POOLS:
        for n in TOP_N:
            rows += run_config(df, splits, pool, n)
    out = pd.DataFrame(rows)
    out.to_csv(TABLES_DIR / "cluster_shap_summary.csv", index=False)
    agg = out.groupby(["pool", "top_n", "source"]).agg(
        k=("k", "first"), silhouette=("silhouette_fold0", "max"),
        chi2_mean=("chi2", "mean"), p_max=("p_value", "max"),
        rate_min=("min_default_rate", "mean"), rate_max=("max_default_rate", "mean"),
        overlap=("overlap_with_global", "mean"),
    )
    print("\n" + agg.round(4).to_string())


if __name__ == "__main__":
    main()

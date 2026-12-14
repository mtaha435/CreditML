"""Global attribution, dependence/tipping points, and subgroup analysis (Tasks 4.2-4.4)."""

from __future__ import annotations

from typing import Dict, List, Optional

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import pyarrow.parquet as pq
import shap
from scipy import stats

from src.config import FIGURES_DIR, PROCESSED_DATA_DIR, RANDOM_SEED, TABLES_DIR

# Ratios built only from the current application (or age / family size): not "relational"
APPLICATION_ONLY_RATIOS = {
    "RATIO_ANNUITY_TO_INCOME", "RATIO_CREDIT_TO_INCOME", "RATIO_CREDIT_TO_ANNUITY",
    "RATIO_GOODS_TO_CREDIT", "RATIO_EMPLOYED_TO_BIRTH", "RATIO_INCOME_PER_FAMILY_MEMBER",
}
GROUPS = ["Application (raw)", "Application-only ratios", "Relational rollups", "Relational ratios"]


def _app_columns() -> set:
    return set(pq.read_schema(PROCESSED_DATA_DIR / "train_baseline.parquet").names) - {"TARGET", "SK_ID_CURR"}


def feature_group(name: str, app_cols: Optional[set] = None) -> str:
    app_cols = app_cols if app_cols is not None else _app_columns()
    if name in app_cols:
        return GROUPS[0]
    if name in APPLICATION_ONLY_RATIOS:
        return GROUPS[1]
    return GROUPS[3] if name.startswith("RATIO_") else GROUPS[2]


def numeric_view(X: pd.DataFrame) -> pd.DataFrame:
    """Categoricals -> integer codes so shap plots can colour by value (NaN stays NaN)."""
    out = X.copy()
    for c in out.columns[out.dtypes.map(lambda d: isinstance(d, pd.CategoricalDtype))]:
        codes = out[c].cat.codes.astype("float32")
        out[c] = codes.where(codes >= 0)
    return out


# ---------------------------------------------------------------------------
# Task 4.2
# ---------------------------------------------------------------------------

def global_importance(phi: np.ndarray, names: List[str]) -> pd.DataFrame:
    """Mean |SHAP| per feature with its group, rank and share of total."""
    app = _app_columns()
    imp = np.abs(phi).mean(axis=0)
    df = pd.DataFrame({"feature": names, "mean_abs_shap": imp})
    df["group"] = [feature_group(n, app) for n in names]
    df = df.sort_values("mean_abs_shap", ascending=False).reset_index(drop=True)
    df["rank"] = np.arange(1, len(df) + 1)
    df["share_pct"] = 100 * df["mean_abs_shap"] / df["mean_abs_shap"].sum()
    return df


def relational_share(imp: pd.DataFrame) -> pd.DataFrame:
    """Importance share by feature group, plus the combined 'Relational' total."""
    g = imp.groupby("group").agg(
        n_features=("feature", "size"),
        total_mean_abs_shap=("mean_abs_shap", "sum"),
        share_pct=("share_pct", "sum"),
    ).reindex(GROUPS)
    rel = g.loc[[GROUPS[2], GROUPS[3]]].sum()
    g.loc["RELATIONAL (rollups + relational ratios)"] = rel
    return g


def beeswarm_top25(phi, X_num: pd.DataFrame, imp: pd.DataFrame, n_sample: int = 20000) -> None:
    rng = np.random.default_rng(RANDOM_SEED)
    idx = np.sort(rng.choice(len(phi), size=min(n_sample, len(phi)), replace=False))
    plt.figure(figsize=(10, 9))
    shap.summary_plot(phi[idx], X_num.iloc[idx], max_display=25, show=False, plot_size=None)
    plt.title("Model D - SHAP beeswarm, top 25 features (log-odds; 20k-row sample)", fontsize=12)
    plt.tight_layout()
    plt.savefig(FIGURES_DIR / "shap_beeswarm_top25.png", dpi=200, bbox_inches="tight")
    plt.close()


# ---------------------------------------------------------------------------
# Task 4.3
# ---------------------------------------------------------------------------

def tipping_point(x: np.ndarray, s: np.ndarray, n_bins: int = 25) -> Dict[str, float]:
    """Locate where the binned-median SHAP curve settles from negative to positive.

    Bins are quantile bins of x (NaNs ignored). Returns the interpolated x* of the
    last negative->non-negative crossing after which the curve stays >= 0, plus the
    Spearman direction. x* is NaN if no such crossing exists.
    """
    ok = np.isfinite(x)
    x, s = x[ok], s[ok]
    edges = np.unique(np.quantile(x, np.linspace(0, 1, n_bins + 1)))
    b = np.clip(np.searchsorted(edges, x, side="right") - 1, 0, len(edges) - 2)
    bx = np.array([np.median(x[b == i]) for i in range(len(edges) - 1) if (b == i).any()])
    bs = np.array([np.median(s[b == i]) for i in range(len(edges) - 1) if (b == i).any()])
    rho = stats.spearmanr(x, s).statistic
    star = np.nan
    for i in range(len(bs) - 2, -1, -1):
        if bs[i] < 0 <= bs[i + 1] and (bs[i + 1:] >= 0).all():
            star = bx[i] + (0 - bs[i]) * (bx[i + 1] - bx[i]) / (bs[i + 1] - bs[i])
            break
    return {"x_star": float(star), "spearman_x_shap": float(rho),
            "n_finite": int(ok.sum()), "n_missing": int((~ok).sum()),
            "shap_at_p10": float(np.median(s[x <= np.quantile(x, 0.1)])),
            "shap_at_p90": float(np.median(s[x >= np.quantile(x, 0.9)]))}


DEPENDENCE_PANELS = [  # (feature, interaction, title)
    ("PREV_CC_UTILIZATION_MAX_MAX", "AMT_CREDIT", "Credit-card utilization (max)"),
    ("RATIO_INSTALLMENT_SHORTFALL_TO_INCOME", "AGE_YEARS", "Installment shortfall / income"),
    ("BUREAU_ACTIVE_COUNT", "auto", "Active bureau loans (count)"),
]


def dependence_figure_and_tipping(phi, X_num: pd.DataFrame, names: List[str], extra: List[str]) -> pd.DataFrame:
    X_plot = X_num.copy()
    X_plot["AGE_YEARS"] = -X_plot["DAYS_BIRTH"] / 365.25  # colouring only; not a model feature
    plot_names = names + ["AGE_YEARS"]
    rng = np.random.default_rng(RANDOM_SEED)
    idx = np.sort(rng.choice(len(phi), size=30000, replace=False))
    phi_plot = np.hstack([phi[idx], np.zeros((len(idx), 1), dtype=phi.dtype)])  # dummy SHAP col for AGE_YEARS
    X_s = X_plot.iloc[idx][plot_names]
    col = {n: i for i, n in enumerate(names)}

    fig, axes = plt.subplots(1, 3, figsize=(20, 5.5))
    for ax, (feat, inter, title) in zip(axes, DEPENDENCE_PANELS):
        shap.dependence_plot(
            col[feat], phi_plot, X_s, feature_names=plot_names, interaction_index=inter,
            xmin="percentile(1)", xmax="percentile(99)", ax=ax, show=False, dot_size=6, alpha=0.5,
        )
        ax.axhline(0, color="k", lw=0.8)
        ax.set_title(title, fontsize=12)
        ax.set_ylabel("SHAP value (log-odds)")
    plt.tight_layout()
    plt.savefig(FIGURES_DIR / "shap_dependence_ratios.png", dpi=200, bbox_inches="tight")
    plt.close()

    rows = []
    for feat in [p[0] for p in DEPENDENCE_PANELS] + extra:
        rows.append({"feature": feat, **tipping_point(X_num[feat].to_numpy(dtype=float), phi[:, col[feat]])})
    return pd.DataFrame(rows)


# ---------------------------------------------------------------------------
# Task 4.4
# ---------------------------------------------------------------------------

def subgroup_disparities(phi, X: pd.DataFrame, names: List[str], imp: pd.DataFrame,
                         rel_thresh: float = 0.25, q_thresh: float = 1e-3, top_n: int = 50) -> pd.DataFrame:
    """Compare mean |SHAP| across gender and age brackets; flag candidate proxy features."""
    gender = X["CODE_GENDER"].astype(object).to_numpy()
    age = (-X["DAYS_BIRTH"] / 365.25).to_numpy()
    bracket = np.where(age < 30, "young", np.where(age < 50, "middle", "senior"))
    A = np.abs(phi)
    m, f = gender == "M", gender == "F"  # 'XNA' (n=4) excluded
    out = pd.DataFrame({"feature": names})
    out["importance_overall"] = A.mean(0)
    out["I_male"], out["I_female"] = A[m].mean(0), A[f].mean(0)
    out["delta_I_male_minus_female"] = out["I_male"] - out["I_female"]
    out["rel_diff_gender"] = out["delta_I_male_minus_female"] / ((out["I_male"] + out["I_female"]) / 2 + 1e-12)
    out["signed_mean_male"], out["signed_mean_female"] = phi[m].mean(0), phi[f].mean(0)
    out["mwu_p_gender"] = [stats.mannwhitneyu(A[m, j], A[f, j], method="asymptotic").pvalue for j in range(A.shape[1])]
    for b in ("young", "middle", "senior"):
        out[f"I_{b}"] = A[bracket == b].mean(0)
    out["delta_I_senior_minus_young"] = out["I_senior"] - out["I_young"]
    out["rel_spread_age"] = (out[["I_young", "I_middle", "I_senior"]].max(axis=1)
                             - out[["I_young", "I_middle", "I_senior"]].min(axis=1)) / (out["importance_overall"] + 1e-12)
    out["kw_p_age"] = [stats.kruskal(*[A[bracket == b, j] for b in ("young", "middle", "senior")]).pvalue
                       for j in range(A.shape[1])]
    # Benjamini-Hochberg q-values (constant-SHAP features give NaN p -> treat as p = 1)
    for p in ("mwu_p_gender", "kw_p_age"):
        out[p] = out[p].fillna(1.0)
        order = np.argsort(out[p].to_numpy())
        ranked = out[p].to_numpy()[order] * len(out) / (np.arange(len(out)) + 1)
        q = np.minimum.accumulate(ranked[::-1])[::-1]
        out.loc[out.index[order], p.replace("_p_", "_q_")] = np.minimum(q, 1)
    # Feature-value association with the protected attributes (is the feature itself a proxy?)
    Xn = numeric_view(X[names])
    is_male = (gender == "M").astype(float)
    sel = m | f
    out["spearman_with_age"] = Xn.corrwith(pd.Series(age, index=Xn.index), method="spearman").reindex(names).to_numpy()
    out["spearman_with_male"] = Xn[sel].corrwith(pd.Series(is_male[sel], index=Xn.index[sel]), method="spearman").reindex(names).to_numpy()
    out = out.merge(imp[["feature", "group", "rank"]], on="feature")
    direct = out["feature"].isin(["CODE_GENDER", "DAYS_BIRTH"])
    top = out["rank"] <= top_n
    out["flag_gender"] = top & ~direct & (out["rel_diff_gender"].abs() >= rel_thresh) & (out["mwu_q_gender"] < q_thresh)
    out["flag_age"] = top & ~direct & (out["rel_spread_age"] >= rel_thresh) & (out["kw_q_age"] < q_thresh)
    out["direct_protected_attribute"] = direct
    return out.sort_values("rank").reset_index(drop=True)

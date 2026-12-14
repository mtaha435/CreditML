"""Cluster risk profiling, Chi-Square hypothesis testing, and archetype assignment.

Task 2.4 of the project plan.

Given out-of-fold cluster labels and targets, computes:
  - Empirical default rate per cluster (ȳ_c)
  - Relative Risk (RR_c) and Odds Ratio (OR_c) vs global baseline
  - Pearson's Chi-Square test of independence (cluster × default status)
  - Cluster characterization via median behavioral metrics
  - Descriptive financial archetype labels
  - Bar chart of per-cluster default rates
  - CSV of demographic/behavioral stats per cluster
"""

from __future__ import annotations

from pathlib import Path
from typing import Dict, List, Optional, Tuple

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy.stats import chi2_contingency

from src.config import FIGURES_DIR, TABLES_DIR


# ---------------------------------------------------------------------------
# Risk statistics
# ---------------------------------------------------------------------------

def compute_cluster_risk(
    cluster_labels: np.ndarray,
    targets: np.ndarray,
) -> pd.DataFrame:
    """Compute per-cluster default rate, Relative Risk, and Odds Ratio.

    Args:
        cluster_labels: Integer cluster assignments, shape (n,).
        targets: Binary default labels (0/1), shape (n,).

    Returns:
        DataFrame with columns:
          cluster, n, n_default, default_rate, relative_risk, odds_ratio
        sorted by default_rate descending.
    """
    global_rate = targets.mean()
    global_odds = global_rate / (1 - global_rate + 1e-10)

    clusters = np.unique(cluster_labels)
    records = []
    for c in clusters:
        mask = cluster_labels == c
        n = int(mask.sum())
        n_default = int(targets[mask].sum())
        rate = n_default / n if n > 0 else 0.0
        rr = rate / (global_rate + 1e-10)
        cluster_odds = rate / (1 - rate + 1e-10)
        or_ = cluster_odds / (global_odds + 1e-10)
        records.append({
            "cluster": int(c),
            "n": n,
            "n_default": n_default,
            "default_rate": rate,
            "relative_risk": rr,
            "odds_ratio": or_,
        })

    df = pd.DataFrame(records).sort_values("default_rate", ascending=False).reset_index(drop=True)
    print(
        f"Global default rate: {global_rate:.4%}  |  "
        f"Cluster default rates: {df['default_rate'].min():.4%} – {df['default_rate'].max():.4%}"
    )
    return df


# ---------------------------------------------------------------------------
# Chi-Square test
# ---------------------------------------------------------------------------

def chi_square_test(
    cluster_labels: np.ndarray,
    targets: np.ndarray,
) -> Dict[str, float]:
    """Pearson's Chi-Square test of independence: cluster assignment vs default status.

    Contingency table: rows = clusters, cols = {non-default, default}.

    Args:
        cluster_labels: Integer cluster assignments, shape (n,).
        targets: Binary default labels (0/1), shape (n,).

    Returns:
        Dict with keys: chi2, p_value, dof, significant (bool, p < 0.001).
    """
    clusters = np.unique(cluster_labels)
    contingency = np.array([
        [
            int(((cluster_labels == c) & (targets == 0)).sum()),
            int(((cluster_labels == c) & (targets == 1)).sum()),
        ]
        for c in clusters
    ])

    chi2_stat, p_value, dof, _ = chi2_contingency(contingency)
    significant = bool(p_value < 0.001)

    result = {
        "chi2": float(chi2_stat),
        "p_value": float(p_value),
        "dof": int(dof),
        "significant": significant,
    }

    print(
        f"Chi-Square test: χ²={chi2_stat:.2f}, dof={dof}, p={p_value:.2e}  "
        f"→ {'SIGNIFICANT (p < 0.001)' if significant else 'NOT SIGNIFICANT'}"
    )
    return result


# ---------------------------------------------------------------------------
# Archetype labelling
# ---------------------------------------------------------------------------

def assign_archetypes(
    risk_df: pd.DataFrame,
    X_behav: Optional[pd.DataFrame] = None,
    cluster_labels: Optional[np.ndarray] = None,
    top_features: int = 2,
) -> pd.DataFrame:
    """Label each cluster with a risk tier plus its most distinctive behaviors.

    The label is derived from the data: for every cluster, each behavioral
    feature's cluster median is compared to the global median in units of the
    feature's IQR, and the ``top_features`` largest deviations are named
    (e.g. "Tier 1 (highest risk): high PREV_INST_LATE_RATIO_MEAN, low
    BUREAU_CREDIT_ACTIVE_CLOSED_RATIO"). Analysts can then map these to
    human-readable archetypes after inspecting the profile table.

    Args:
        risk_df: DataFrame from compute_cluster_risk(), sorted by default_rate desc.
        X_behav: Un-scaled behavioral features aligned with ``cluster_labels``.
        cluster_labels: Cluster assignments aligned with ``X_behav``.
        top_features: Number of distinguishing features named per cluster.

    Returns:
        risk_df with an additional 'archetype' column.
    """
    risk_df = risk_df.copy()
    n = len(risk_df)
    descriptors = [""] * n
    if X_behav is not None and cluster_labels is not None:
        global_med = X_behav.median()
        iqr = (X_behav.quantile(0.75) - X_behav.quantile(0.25)).replace(0, np.nan)
        cluster_med = X_behav.groupby(np.asarray(cluster_labels)).median()
        z = (cluster_med - global_med).div(iqr).dropna(axis=1, how="all")
        for i, c in enumerate(risk_df["cluster"]):
            top = z.loc[c].abs().sort_values(ascending=False).head(top_features).index
            descriptors[i] = ", ".join(
                f"{'high' if z.loc[c, f] > 0 else 'low'} {f}" for f in top
            )
    tiers = [
        f"Tier {i + 1}" + (" (highest risk)" if i == 0 else " (lowest risk)" if i == n - 1 else "")
        for i in range(n)
    ]
    risk_df["archetype"] = [f"{t}: {d}" if d else t for t, d in zip(tiers, descriptors)]
    return risk_df


# ---------------------------------------------------------------------------
# Behavioral profile (median stats per cluster)
# ---------------------------------------------------------------------------

def compute_cluster_profiles(
    cluster_labels: np.ndarray,
    X_behav: pd.DataFrame,
    targets: np.ndarray,
    top_n_cols: int = 15,
) -> pd.DataFrame:
    """Compute median behavioral metrics per cluster for characterization.

    Args:
        cluster_labels: Integer cluster assignments, shape (n,).
        X_behav: Behavioral feature DataFrame (un-scaled, pre-PCA), shape (n, d).
        targets: Binary default labels (0/1), shape (n,).
        top_n_cols: Number of behavioral columns to include in the profile table.

    Returns:
        DataFrame indexed by cluster with median feature values + default rate.
    """
    df = X_behav.copy()
    df["_cluster"] = cluster_labels
    df["_target"] = targets

    # Choose the most informative columns: those with highest variance across cluster medians
    feature_cols = [c for c in X_behav.columns if c not in {"_cluster", "_target"}]
    medians = df.groupby("_cluster")[feature_cols].median()

    col_variance = medians.var(axis=0).sort_values(ascending=False)
    top_cols = col_variance.head(top_n_cols).index.tolist()

    profile = medians[top_cols].copy()
    profile["default_rate"] = df.groupby("_cluster")["_target"].mean()
    profile["n"] = df.groupby("_cluster").size()
    profile.index.name = "cluster"

    print(f"Cluster profiles computed for {len(profile)} clusters, top {top_n_cols} discriminating features.")
    return profile


# ---------------------------------------------------------------------------
# Figures & tables
# ---------------------------------------------------------------------------

def plot_cluster_default_rates(
    risk_df: pd.DataFrame,
    chi2_result: Dict[str, float],
    output_path: Path = FIGURES_DIR / "cluster_default_rates.png",
) -> Path:
    """Bar chart of per-cluster default rates with global baseline reference.

    Args:
        risk_df: DataFrame from assign_archetypes() with archetype labels.
        chi2_result: Output of chi_square_test().
        output_path: Destination for the PNG.

    Returns:
        Path to the saved figure.
    """
    output_path.parent.mkdir(parents=True, exist_ok=True)

    # Sort by cluster ID for consistent ordering
    df = risk_df.sort_values("cluster").reset_index(drop=True)

    labels = [f"C{row.cluster}\n{row.archetype.split(':')[0]}" for _, row in df.iterrows()]
    rates = df["default_rate"].to_numpy() * 100
    global_rate = (df["n_default"].sum() / df["n"].sum()) * 100

    colors = plt.cm.RdYlGn_r(np.linspace(0.15, 0.85, len(df)))  # type: ignore[attr-defined]

    fig, ax = plt.subplots(figsize=(max(8, len(df) * 1.6), 6))
    bars = ax.bar(labels, rates, color=colors, edgecolor="white", linewidth=0.8)

    # Annotate bars with rate + size
    for bar, (_, row) in zip(bars, df.iterrows()):
        ax.text(
            bar.get_x() + bar.get_width() / 2,
            bar.get_height() + 0.3,
            f"{row.default_rate:.2%}\n(n={row.n:,})",
            ha="center", va="bottom", fontsize=8.5,
        )

    ax.axhline(global_rate, color="steelblue", linestyle="--", linewidth=1.8,
               label=f"Global baseline: {global_rate:.2f}%")

    sig_str = (
        f"χ²={chi2_result['chi2']:.1f}, p={chi2_result['p_value']:.2e} ✓"
        if chi2_result["significant"]
        else f"χ²={chi2_result['chi2']:.1f}, p={chi2_result['p_value']:.4f}"
    )
    ax.set_title(
        f"Empirical Default Rate by Behavioral Cluster\n({sig_str})",
        fontsize=13,
    )
    ax.set_ylabel("Default Rate (%)", fontsize=12)
    ax.set_xlabel("Cluster", fontsize=12)
    ax.legend(fontsize=10)
    ax.set_ylim(0, min(rates.max() * 1.3, 100))

    plt.tight_layout()
    plt.savefig(output_path, dpi=150, bbox_inches="tight")
    plt.close()

    print(f"Cluster default rate chart saved to: {output_path}")
    return output_path


def save_cluster_stats(
    risk_df: pd.DataFrame,
    profile_df: pd.DataFrame,
    chi2_result: Dict[str, float],
    output_path: Path = TABLES_DIR / "cluster_demographic_stats.csv",
) -> Path:
    """Save merged cluster risk + behavioral profile stats to CSV.

    Args:
        risk_df: Output of assign_archetypes().
        profile_df: Output of compute_cluster_profiles().
        chi2_result: Output of chi_square_test().
        output_path: Destination for the CSV.

    Returns:
        Path to the saved CSV.
    """
    output_path.parent.mkdir(parents=True, exist_ok=True)

    merged = risk_df.merge(
        profile_df.reset_index(), on="cluster", how="left", suffixes=("", "_median")
    )
    merged.to_csv(output_path, index=False)
    pd.DataFrame([chi2_result]).to_csv(output_path.with_name("cluster_chi_square.csv"), index=False)

    print(f"Cluster stats saved to: {output_path}")
    return output_path


# ---------------------------------------------------------------------------
# Full pipeline convenience
# ---------------------------------------------------------------------------

def run_profiling_pipeline(
    cluster_labels: np.ndarray,
    targets: np.ndarray,
    X_behav: pd.DataFrame,
) -> Tuple[pd.DataFrame, Dict[str, float], pd.DataFrame]:
    """Execute the full cluster profiling pipeline.

    Args:
        cluster_labels: OOF cluster labels, shape (n,).
        targets: Binary default labels (0/1), shape (n,).
        X_behav: Un-scaled behavioral feature DataFrame aligned with cluster_labels.

    Returns:
        (risk_df_with_archetypes, chi2_result, profile_df)
    """
    risk_df = compute_cluster_risk(cluster_labels, targets)
    chi2_result = chi_square_test(cluster_labels, targets)
    risk_df = assign_archetypes(risk_df, X_behav, cluster_labels)
    profile_df = compute_cluster_profiles(cluster_labels, X_behav, targets)
    plot_cluster_default_rates(risk_df, chi2_result)
    save_cluster_stats(risk_df, profile_df, chi2_result)

    return risk_df, chi2_result, profile_df

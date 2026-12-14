"""Behavioral feature isolation and preprocessing for unsupervised clustering (Phase 2).

Implements two responsibilities:
  1. Isolating the behavioral subspace X_behav from the full feature matrix —
     strictly excluding TARGET, static demographics, and primary keys.
  2. Applying skew correction (log1p), StandardScaler, and PCA within a
     single sklearn Pipeline, fit on training data only, with a scree plot
     saved to reports/figures/pca_variance_explained.png.

Tasks 2.1 and 2.2 of the project plan.
"""

from __future__ import annotations

from pathlib import Path
from typing import List, Optional, Tuple

import matplotlib
matplotlib.use("Agg")  # headless rendering
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.decomposition import PCA
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import FunctionTransformer, StandardScaler

from src.config import FIGURES_DIR, PRIMARY_ID, TARGET_COL

# ---------------------------------------------------------------------------
# Demographic columns to exclude from the behavioral subspace
# (prevents the clustering from rediscovering protected-attribute structure)
# ---------------------------------------------------------------------------
DEMOGRAPHIC_EXCLUSIONS: List[str] = [
    "CODE_GENDER",
    "DAYS_BIRTH",
    "NAME_EDUCATION_TYPE",
    "NAME_FAMILY_STATUS",
    "CNT_CHILDREN",
    "REGION_POPULATION_RELATIVE",
    # Age bracket derived columns (created downstream in fairness module)
    "AGE_YEARS",
    "AGE_BRACKET",
]

# Behavioral columns come from the relational rollups and the behavioral ratios.
BEHAVIORAL_PREFIXES = ("BUREAU_", "PREV_", "RATIO_")

# RATIO_* columns describing the *current application* or demographics rather
# than past conduct (EMPLOYED_TO_BIRTH / INCOME_PER_FAMILY_MEMBER use age / family size).
NON_BEHAVIORAL_RATIOS: List[str] = [
    "RATIO_ANNUITY_TO_INCOME",
    "RATIO_CREDIT_TO_INCOME",
    "RATIO_CREDIT_TO_ANNUITY",
    "RATIO_GOODS_TO_CREDIT",
    "RATIO_EMPLOYED_TO_BIRTH",
    "RATIO_INCOME_PER_FAMILY_MEMBER",
]

# Skewness threshold: columns with |skewness| > this get log1p-transformed
SKEW_THRESHOLD: float = 1.5


# ---------------------------------------------------------------------------
# Task 2.1 — Behavioral Feature Isolation
# ---------------------------------------------------------------------------

def isolate_behavioral_features(
    df: pd.DataFrame,
    target_col: str = TARGET_COL,
    id_cols: Optional[List[str]] = None,
    extra_exclusions: Optional[List[str]] = None,
) -> pd.DataFrame:
    """Extract the pure behavioral subspace X_behav from the full feature matrix.

    Excludes:
      - Target column
      - Primary key / ID columns
      - Static demographic variables (DEMOGRAPHIC_EXCLUSIONS)
      - Current-application columns and application-time ratios (only BUREAU_*,
        PREV_* and behavioral RATIO_* columns are kept)
      - Any caller-specified extra exclusions
      - Non-numeric columns (object / category dtypes)

    Args:
        df: Full merged feature DataFrame (application + relational).
        target_col: Name of the binary target column.
        id_cols: Primary key columns to drop (default: [PRIMARY_ID]).
        extra_exclusions: Additional column names to exclude.

    Returns:
        DataFrame containing only numeric behavioral feature columns,
        with the original row order preserved.
    """
    exclude = set(DEMOGRAPHIC_EXCLUSIONS)
    exclude.add(target_col)
    exclude.update(id_cols or [PRIMARY_ID])
    exclude.update(extra_exclusions or [])
    exclude.update(NON_BEHAVIORAL_RATIOS)

    # Behavioral = relational rollups (bureau / previous-application history) plus
    # the behavioral domain ratios. Static application-time columns are dropped.
    behav_cols = [
        c for c in df.select_dtypes(include="number").columns
        if c not in exclude and c.startswith(BEHAVIORAL_PREFIXES)
    ]

    print(
        f"Behavioral subspace: {len(behav_cols)} numeric features "
        f"(from {df.shape[1]} columns; application-time, demographic, target and ID columns excluded)."
    )
    return df[behav_cols].copy()


# ---------------------------------------------------------------------------
# Task 2.2 — Skew detection helper
# ---------------------------------------------------------------------------

def _detect_skewed_columns(df: pd.DataFrame, threshold: float = SKEW_THRESHOLD) -> List[str]:
    """Return list of column names whose absolute skewness exceeds the threshold."""
    skewed = df.skew().abs()
    skewed_cols = skewed[skewed > threshold].index.tolist()
    print(f"Skew correction: {len(skewed_cols)} / {len(df.columns)} columns have |skew| > {threshold}.")
    return skewed_cols


def _make_log1p_transformer(skewed_cols: List[str], all_cols: List[str]) -> FunctionTransformer:
    """Return a FunctionTransformer that applies log1p only to skewed column positions."""
    skewed_idx = [all_cols.index(c) for c in skewed_cols if c in all_cols]

    def _transform(X: np.ndarray) -> np.ndarray:
        X = X.copy()
        X[:, skewed_idx] = np.log1p(np.maximum(0, X[:, skewed_idx]))
        return X

    return FunctionTransformer(_transform, validate=True)


# ---------------------------------------------------------------------------
# Task 2.2 — BehavioralPreprocessor
# ---------------------------------------------------------------------------

class BehavioralPreprocessor:
    """Fit-on-train, transform-both preprocessing for the behavioral clustering subspace.

    Steps (all fit on training data only):
      1. Median imputation        — fills NaNs left after relational left-joins
      2. log1p skew correction    — applied to columns with |skewness| > 1.5
      3. StandardScaler           — zero-mean, unit-variance
      4. PCA                      — retains components for 90–95 % variance

    After fitting, ``n_components_`` holds the selected PCA dimensionality and
    ``explained_variance_ratio_`` the per-component ratios.

    Usage::

        bp = BehavioralPreprocessor(variance_target=0.90)
        Z_train, Z_val = bp.fit_transform(X_behav_train, X_behav_val)
        bp.save_scree_plot()
    """

    def __init__(
        self,
        variance_target: float = 0.90,
        skew_threshold: float = SKEW_THRESHOLD,
        random_state: int = 42,
    ) -> None:
        self.variance_target = variance_target
        self.skew_threshold = skew_threshold
        self.random_state = random_state

        # Set after fit_transform
        self.feature_names_in_: List[str] = []
        self.skewed_cols_: List[str] = []
        self.n_components_: int = 0
        self.explained_variance_ratio_: np.ndarray = np.array([])
        self._pipeline: Optional[Pipeline] = None
        self._col_medians: Optional[pd.Series] = None

    # ------------------------------------------------------------------
    def fit_transform(
        self,
        X_train: pd.DataFrame,
        X_val: pd.DataFrame,
    ) -> Tuple[np.ndarray, np.ndarray]:
        """Fit on X_train, transform both X_train and X_val.

        Median imputation is applied before skew detection so that skewness
        statistics are not biased by NaN-induced zeros.

        Args:
            X_train: Behavioral feature DataFrame for training rows.
            X_val:   Behavioral feature DataFrame for validation rows.

        Returns:
            (Z_train, Z_val): PCA-projected float32 arrays of shape
                              (n_train, n_components_) and (n_val, n_components_).
        """
        self.feature_names_in_ = list(X_train.columns)

        # Step 1: Median imputation (in-place, fit on train)
        col_medians = X_train.median()
        self._col_medians = col_medians
        X_train_imp = X_train.fillna(col_medians)
        X_val_imp   = X_val.fillna(col_medians)

        # Step 2: Identify skewed columns on training data
        self.skewed_cols_ = _detect_skewed_columns(X_train_imp, self.skew_threshold)
        log1p_tf = _make_log1p_transformer(self.skewed_cols_, self.feature_names_in_)

        # Step 3+4: StandardScaler + full PCA (we select components post-fit)
        self._pipeline = Pipeline([
            ("log1p",  log1p_tf),
            ("scaler", StandardScaler()),
            ("pca",    PCA(n_components=None, random_state=self.random_state)),
        ])

        Z_train_full = self._pipeline.fit_transform(X_train_imp.to_numpy(dtype=np.float64))

        # Determine number of components for target cumulative variance
        cum_var = np.cumsum(self._pipeline["pca"].explained_variance_ratio_)
        self.n_components_ = int(np.searchsorted(cum_var, self.variance_target) + 1)
        self.explained_variance_ratio_ = self._pipeline["pca"].explained_variance_ratio_

        print(
            f"PCA: {self.n_components_} components retain "
            f"{cum_var[self.n_components_ - 1]:.1%} cumulative variance "
            f"(target ≥ {self.variance_target:.0%}) "
            f"from {len(self.feature_names_in_)} input features."
        )

        Z_train = Z_train_full[:, : self.n_components_].astype(np.float32)

        Z_val_full = self._pipeline.transform(X_val_imp.to_numpy(dtype=np.float64))
        Z_val = Z_val_full[:, : self.n_components_].astype(np.float32)

        return Z_train, Z_val

    # ------------------------------------------------------------------
    def transform(self, X: pd.DataFrame) -> np.ndarray:
        """Apply the fitted pipeline to new data.

        Args:
            X: Behavioral feature DataFrame (same columns as X_train).

        Returns:
            PCA-projected float32 array of shape (n_rows, n_components_).
        """
        if self._pipeline is None:
            raise RuntimeError("Call fit_transform() before transform().")
        X_imp = X[self.feature_names_in_].fillna(self._col_medians)
        Z_full = self._pipeline.transform(X_imp.to_numpy(dtype=np.float64))
        return Z_full[:, : self.n_components_].astype(np.float32)

    # ------------------------------------------------------------------
    def save_scree_plot(
        self,
        output_path: Path = FIGURES_DIR / "pca_variance_explained.png",
        max_components: int = 60,
    ) -> Path:
        """Save a scree plot of cumulative and per-component explained variance.

        Args:
            output_path: Destination for the PNG file.
            max_components: Maximum number of components to show on x-axis.

        Returns:
            Path to the saved figure.
        """
        if self._pipeline is None:
            raise RuntimeError("Call fit_transform() before save_scree_plot().")

        output_path.parent.mkdir(parents=True, exist_ok=True)

        evr = self.explained_variance_ratio_
        n_show = min(max_components, len(evr))
        cum_var = np.cumsum(evr)
        components = np.arange(1, n_show + 1)

        fig, ax1 = plt.subplots(figsize=(10, 5))

        # Individual explained variance bars
        ax1.bar(components, evr[:n_show] * 100, color="#4C72B0", alpha=0.75,
                label="Individual variance (%)")
        ax1.set_xlabel("Principal Component", fontsize=12)
        ax1.set_ylabel("Individual Explained Variance (%)", fontsize=12, color="#4C72B0")
        ax1.tick_params(axis="y", labelcolor="#4C72B0")

        # Cumulative variance line on twin axis
        ax2 = ax1.twinx()
        ax2.plot(components, cum_var[:n_show] * 100, color="#DD8452",
                 linewidth=2, marker="o", markersize=3, label="Cumulative variance (%)")
        ax2.axhline(90, color="grey", linestyle="--", linewidth=1, label="90 % threshold")
        ax2.axhline(95, color="grey", linestyle=":",  linewidth=1, label="95 % threshold")
        ax2.axvline(self.n_components_, color="red", linestyle="--", linewidth=1.5,
                    label=f"Selected k={self.n_components_} ({cum_var[self.n_components_-1]:.1%})")
        ax2.set_ylabel("Cumulative Explained Variance (%)", fontsize=12, color="#DD8452")
        ax2.tick_params(axis="y", labelcolor="#DD8452")
        ax2.set_ylim(0, 102)

        # Combined legend
        lines1, labels1 = ax1.get_legend_handles_labels()
        lines2, labels2 = ax2.get_legend_handles_labels()
        ax1.legend(lines1 + lines2, labels1 + labels2, loc="center right", fontsize=9)

        plt.title("PCA Scree Plot — Behavioral Feature Subspace", fontsize=14)
        plt.tight_layout()
        plt.savefig(output_path, dpi=150, bbox_inches="tight")
        plt.close()

        print(f"Scree plot saved to: {output_path}")
        return output_path

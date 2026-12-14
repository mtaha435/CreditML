"""K-Means hyperparameter sweep and cluster assignment for behavioral profiling.

Task 2.3 of the project plan.

Runs a grid sweep for k ∈ {3, 4, 5, 6, 7, 8} on the PCA-projected training
data, records Inertia and Silhouette Score, plots the dual-axis Elbow &
Silhouette Curve, selects the optimal k*, and assigns out-of-fold validation
applicants to their nearest training centroid.
"""

from __future__ import annotations

from pathlib import Path
from typing import Dict, List, Optional, Tuple

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.cluster import KMeans
from sklearn.metrics import silhouette_score

from src.config import FIGURES_DIR, RANDOM_SEED

# k values to sweep
K_RANGE: List[int] = [3, 4, 5, 6, 7, 8]

# Subsample size for Silhouette Score (full 300k is expensive)
SILHOUETTE_SUBSAMPLE: int = 20_000


# ---------------------------------------------------------------------------
# Sweep
# ---------------------------------------------------------------------------

def run_kmeans_sweep(
    Z_train: np.ndarray,
    k_range: List[int] = K_RANGE,
    silhouette_subsample: int = SILHOUETTE_SUBSAMPLE,
    random_state: int = RANDOM_SEED,
    n_init: int = 10,
) -> pd.DataFrame:
    """Fit K-Means for each k and record Inertia and Silhouette Score.

    Silhouette is computed on a stratified random subsample of up to
    ``silhouette_subsample`` training points for computational efficiency.

    Args:
        Z_train: PCA-projected training array, shape (n_train, n_components).
        k_range: List of k values to try.
        silhouette_subsample: Maximum rows used for Silhouette computation.
        random_state: RNG seed for KMeans and subsampling.
        n_init: Number of K-Means initialisations per k.

    Returns:
        DataFrame with columns [k, inertia, silhouette].
    """
    rng = np.random.default_rng(random_state)
    n_train = len(Z_train)
    sub_idx = rng.choice(n_train, size=min(silhouette_subsample, n_train), replace=False)
    Z_sub = Z_train[sub_idx]

    records = []
    print(f"K-Means sweep over k ∈ {k_range} (n_init={n_init}, subsample={len(sub_idx):,}):")
    for k in k_range:
        km = KMeans(
            n_clusters=k,
            init="k-means++",
            n_init=n_init,
            random_state=random_state,
            max_iter=300,
        )
        labels_train = km.fit_predict(Z_train)
        inertia = km.inertia_
        sil = silhouette_score(Z_sub, labels_train[sub_idx], metric="euclidean")
        print(f"  k={k}: inertia={inertia:,.1f}  silhouette={sil:.4f}")
        records.append({"k": k, "inertia": inertia, "silhouette": sil})

    return pd.DataFrame(records)


# ---------------------------------------------------------------------------
# Plot
# ---------------------------------------------------------------------------

def plot_elbow_silhouette(
    sweep_df: pd.DataFrame,
    optimal_k: int,
    output_path: Path = FIGURES_DIR / "elbow_silhouette_plot.png",
) -> Path:
    """Save a dual-axis Elbow & Silhouette Curve.

    Args:
        sweep_df: DataFrame from run_kmeans_sweep() with columns [k, inertia, silhouette].
        optimal_k: Chosen k* — highlighted on the plot with a vertical dashed line.
        output_path: Destination for the PNG.

    Returns:
        Path to the saved figure.
    """
    output_path.parent.mkdir(parents=True, exist_ok=True)

    ks = sweep_df["k"].tolist()
    inertias = sweep_df["inertia"].tolist()
    silhouettes = sweep_df["silhouette"].tolist()

    fig, ax1 = plt.subplots(figsize=(9, 5))

    # Inertia (elbow) — left axis
    color_inertia = "#4C72B0"
    ax1.plot(ks, inertias, color=color_inertia, linewidth=2.5,
             marker="o", markersize=8, label="Inertia (Elbow)")
    ax1.set_xlabel("Number of Clusters (k)", fontsize=12)
    ax1.set_ylabel("Inertia", fontsize=12, color=color_inertia)
    ax1.tick_params(axis="y", labelcolor=color_inertia)

    # Silhouette — right axis
    color_sil = "#DD8452"
    ax2 = ax1.twinx()
    ax2.plot(ks, silhouettes, color=color_sil, linewidth=2.5,
             marker="s", markersize=8, linestyle="--", label="Silhouette Score")
    ax2.set_ylabel("Silhouette Score", fontsize=12, color=color_sil)
    ax2.tick_params(axis="y", labelcolor=color_sil)

    # Optimal k marker
    ax1.axvline(optimal_k, color="red", linestyle=":", linewidth=2,
                label=f"Optimal k* = {optimal_k}")

    # Combined legend
    lines1, labels1 = ax1.get_legend_handles_labels()
    lines2, labels2 = ax2.get_legend_handles_labels()
    ax1.legend(lines1 + lines2, labels1 + labels2, loc="upper right", fontsize=10)

    plt.title("K-Means Hyperparameter Sweep — Elbow & Silhouette Curve", fontsize=14)
    ax1.set_xticks(ks)
    plt.tight_layout()
    plt.savefig(output_path, dpi=150, bbox_inches="tight")
    plt.close()

    print(f"Elbow/Silhouette plot saved to: {output_path}")
    return output_path


# ---------------------------------------------------------------------------
# Optimal k selection
# ---------------------------------------------------------------------------

def select_optimal_k(sweep_df: pd.DataFrame) -> int:
    """Select k* by balancing the Elbow and Silhouette signals.

    Strategy: score each k by combining the normalised second-derivative of
    Inertia (elbow curvature, higher = better elbow) and the normalised
    Silhouette Score. The k with the highest combined score is selected.

    Args:
        sweep_df: DataFrame with columns [k, inertia, silhouette].

    Returns:
        Optimal k*.
    """
    ks = sweep_df["k"].to_numpy()
    inertias = sweep_df["inertia"].to_numpy()
    silhouettes = sweep_df["silhouette"].to_numpy()

    # Second derivative of inertia (curvature) — higher = more elbow-like
    if len(inertias) >= 3:
        curvature = np.zeros(len(inertias))
        curvature[1:-1] = inertias[:-2] - 2 * inertias[1:-1] + inertias[2:]
        # Pad edges conservatively
        curvature[0] = curvature[1]
        curvature[-1] = curvature[-2]
    else:
        curvature = np.ones(len(inertias))

    # Normalise both signals to [0, 1]
    def _norm(arr: np.ndarray) -> np.ndarray:
        rng = arr.max() - arr.min()
        return (arr - arr.min()) / rng if rng > 0 else np.ones_like(arr)

    score = _norm(curvature) + _norm(silhouettes)
    best_idx = int(np.argmax(score))
    optimal_k = int(ks[best_idx])
    print(f"Selected optimal k* = {optimal_k} (combined elbow+silhouette score: {score[best_idx]:.3f})")
    return optimal_k


# ---------------------------------------------------------------------------
# KMeansClusterer — fit on train, assign val
# ---------------------------------------------------------------------------

class KMeansClusterer:
    """Fits K-Means on PCA-projected training data and assigns validation rows.

    Usage::

        kmc = KMeansClusterer(n_clusters=5)
        train_labels = kmc.fit_predict(Z_train)
        val_labels   = kmc.predict(Z_val)
    """

    def __init__(
        self,
        n_clusters: int,
        n_init: int = 10,
        random_state: int = RANDOM_SEED,
    ) -> None:
        self.n_clusters = n_clusters
        self._model: Optional[KMeans] = None
        self._n_init = n_init
        self._random_state = random_state

    @property
    def cluster_centers_(self) -> np.ndarray:
        if self._model is None:
            raise RuntimeError("Call fit_predict() first.")
        return self._model.cluster_centers_

    @property
    def inertia_(self) -> float:
        if self._model is None:
            raise RuntimeError("Call fit_predict() first.")
        return self._model.inertia_

    def fit_predict(self, Z_train: np.ndarray) -> np.ndarray:
        """Fit K-Means on training data and return training cluster labels.

        Args:
            Z_train: PCA-projected float32 array, shape (n_train, n_components).

        Returns:
            Integer cluster label array, shape (n_train,).
        """
        self._model = KMeans(
            n_clusters=self.n_clusters,
            init="k-means++",
            n_init=self._n_init,
            random_state=self._random_state,
            max_iter=300,
        )
        labels = self._model.fit_predict(Z_train)
        print(
            f"KMeans(k={self.n_clusters}) fitted: "
            f"inertia={self._model.inertia_:,.1f}, "
            f"converged in {self._model.n_iter_} iterations."
        )
        return labels.astype(np.int32)

    def predict(self, Z: np.ndarray) -> np.ndarray:
        """Assign rows to nearest training centroid (out-of-fold assignment).

        Args:
            Z: PCA-projected float32 array, shape (n_rows, n_components).

        Returns:
            Integer cluster label array, shape (n_rows,).
        """
        if self._model is None:
            raise RuntimeError("Call fit_predict() first.")
        return self._model.predict(Z).astype(np.int32)


# ---------------------------------------------------------------------------
# Full pipeline convenience
# ---------------------------------------------------------------------------

def run_kmeans_pipeline(
    Z_train: np.ndarray,
    Z_val: np.ndarray,
    k_range: List[int] = K_RANGE,
    silhouette_subsample: int = SILHOUETTE_SUBSAMPLE,
    random_state: int = RANDOM_SEED,
) -> Tuple[KMeansClusterer, np.ndarray, np.ndarray, pd.DataFrame, int]:
    """Execute the full K-Means sweep → selection → assignment pipeline.

    Args:
        Z_train: PCA training array.
        Z_val: PCA validation array.
        k_range: k values to sweep.
        silhouette_subsample: Subsample size for Silhouette.
        random_state: RNG seed.

    Returns:
        (clusterer, train_labels, val_labels, sweep_df, optimal_k)
    """
    sweep_df = run_kmeans_sweep(Z_train, k_range, silhouette_subsample, random_state)
    optimal_k = select_optimal_k(sweep_df)
    plot_elbow_silhouette(sweep_df, optimal_k)

    clusterer = KMeansClusterer(n_clusters=optimal_k, random_state=random_state)
    train_labels = clusterer.fit_predict(Z_train)
    val_labels = clusterer.predict(Z_val)

    return clusterer, train_labels, val_labels, sweep_df, optimal_k

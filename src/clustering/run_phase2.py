"""Phase 2 orchestrator: Unsupervised Behavioral Profiling.

Runs all 4 Phase 2 tasks end-to-end using Fold 0's train/val split:
  - Task 2.1: Isolate behavioral subspace
  - Task 2.2: Skew correction + StandardScaler + PCA (fit on train)
  - Task 2.3: K-Means sweep, optimal k* selection, OOF cluster assignment
  - Task 2.4: Risk profiling, Chi-Square test, archetype labelling, figures & tables

Outputs:
  reports/figures/pca_variance_explained.png
  reports/figures/elbow_silhouette_plot.png
  reports/figures/cluster_default_rates.png
  reports/tables/cluster_demographic_stats.csv
"""

from pathlib import Path

import numpy as np
import pandas as pd

from src.clustering.kmeans_optimizer import run_kmeans_pipeline
from src.clustering.preprocessor import BehavioralPreprocessor, isolate_behavioral_features
from src.clustering.profile_evaluator import run_profiling_pipeline
from src.clustering.kmeans_optimizer import KMeansClusterer
from src.clustering.profile_evaluator import chi_square_test, compute_cluster_risk
from src.config import FOLD_SPLITS_PATH, N_FOLDS, PROCESSED_DATA_DIR, PRIMARY_ID, TABLES_DIR, TARGET_COL
from src.utils.splitting import load_fold_splits


def run_phase2(
    feature_set: str = "relational",
    fold: int = 0,
) -> None:
    """Execute the full Phase 2 unsupervised behavioral profiling pipeline.

    Args:
        feature_set: 'baseline' or 'relational' — which parquet to load.
        fold: CV fold to use for train/val split (default: Fold 0).
    """
    print("\n" + "=" * 65)
    print("PHASE 2: UNSUPERVISED BEHAVIORAL PROFILING")
    print("=" * 65)

    # Load feature matrix
    parquet_path = PROCESSED_DATA_DIR / f"train_{feature_set}.parquet"
    if not parquet_path.exists():
        raise FileNotFoundError(
            f"Feature matrix not found: {parquet_path}\n"
            "Run src/features/build_features.py first."
        )
    print(f"\nLoading {parquet_path.name} ...")
    df = pd.read_parquet(parquet_path)
    print(f"Shape: {df.shape}")

    # Load fold splits
    splits = load_fold_splits(FOLD_SPLITS_PATH)
    train_idx = splits[fold]["train"]
    val_idx = splits[fold]["val"]
    df_train = df.iloc[train_idx].reset_index(drop=True)
    df_val = df.iloc[val_idx].reset_index(drop=True)

    y_train = df_train[TARGET_COL].to_numpy(dtype=np.float32)
    y_val = df_val[TARGET_COL].to_numpy(dtype=np.float32)

    # --- Task 2.1: Isolate behavioral subspace ---
    print("\n--- Task 2.1: Behavioral Feature Isolation ---")
    X_behav_train = isolate_behavioral_features(df_train, id_cols=[PRIMARY_ID])
    X_behav_val = isolate_behavioral_features(df_val, id_cols=[PRIMARY_ID])

    # --- Task 2.2: Skew correction + scaling + PCA ---
    print("\n--- Task 2.2: Skew Correction + StandardScaler + PCA ---")
    bp = BehavioralPreprocessor(variance_target=0.90)
    Z_train, Z_val = bp.fit_transform(X_behav_train, X_behav_val)
    bp.save_scree_plot()

    # --- Task 2.3: K-Means sweep + optimal k* + OOF assignment ---
    print("\n--- Task 2.3: K-Means Sweep & Cluster Assignment ---")
    clusterer, train_labels, val_labels, sweep_df, optimal_k = run_kmeans_pipeline(
        Z_train, Z_val
    )

    print(f"\nTrain label distribution: {dict(zip(*np.unique(train_labels, return_counts=True)))}")
    print(f"Val label distribution:   {dict(zip(*np.unique(val_labels, return_counts=True)))}")

    # --- Task 2.4: Risk profiling + Chi-Square + archetype labels ---
    print("\n--- Task 2.4: Cluster Risk Profiling & Hypothesis Testing ---")
    # Align X_behav_val with val_labels for profiling
    risk_df, chi2_result, profile_df = run_profiling_pipeline(
        cluster_labels=val_labels,
        targets=y_val,
        X_behav=X_behav_val.reset_index(drop=True),
    )

    # Print summary table
    print("\nCluster Risk Summary:")
    summary_cols = ["cluster", "archetype", "n", "default_rate", "relative_risk", "odds_ratio"]
    print(risk_df[summary_cols].to_string(index=False))

    # --- Cross-fold robustness: refit pipeline per fold at k*, test OOF chi-square ---
    print("\n--- Cross-fold robustness check (k* fixed) ---")
    rows = [{
        "fold": fold, "n_components": bp.n_components_, "k": optimal_k,
        "chi2": chi2_result["chi2"], "p_value": chi2_result["p_value"],
        "min_default_rate": risk_df["default_rate"].min(),
        "max_default_rate": risk_df["default_rate"].max(),
    }]
    for f in [i for i in range(N_FOLDS) if i != fold]:
        tr = df.iloc[splits[f]["train"]].reset_index(drop=True)
        va = df.iloc[splits[f]["val"]].reset_index(drop=True)
        bp_f = BehavioralPreprocessor(variance_target=0.90)
        Zt, Zv = bp_f.fit_transform(
            isolate_behavioral_features(tr, id_cols=[PRIMARY_ID]),
            isolate_behavioral_features(va, id_cols=[PRIMARY_ID]),
        )
        km_f = KMeansClusterer(n_clusters=optimal_k)
        km_f.fit_predict(Zt)
        lab = km_f.predict(Zv)
        yv = va[TARGET_COL].to_numpy(dtype=np.float32)
        r = compute_cluster_risk(lab, yv)
        c = chi_square_test(lab, yv)
        rows.append({
            "fold": f, "n_components": bp_f.n_components_, "k": optimal_k,
            "chi2": c["chi2"], "p_value": c["p_value"],
            "min_default_rate": r["default_rate"].min(),
            "max_default_rate": r["default_rate"].max(),
        })
    robust = pd.DataFrame(rows).sort_values("fold")
    TABLES_DIR.mkdir(parents=True, exist_ok=True)
    robust.to_csv(TABLES_DIR / "cluster_fold_robustness.csv", index=False)
    print(robust.to_string(index=False))

    print("\n" + "=" * 65)
    print("PHASE 2 COMPLETE.")
    print("=" * 65)


if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser(description="Run Phase 2: Unsupervised Behavioral Profiling.")
    parser.add_argument("--feature-set", choices=["baseline", "relational"], default="relational")
    parser.add_argument("--fold", type=int, default=0, help="CV fold index to use (0–4).")
    args = parser.parse_args()

    run_phase2(feature_set=args.feature_set, fold=args.fold)

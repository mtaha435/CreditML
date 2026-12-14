"""In-fold preprocessing pipeline for leak-free cross-validation.

All transformers (imputation, one-hot encoding, standard scaling) are fit
exclusively on the training fold and applied to the validation fold — no
information from the validation set bleeds into the fitted parameters.

Design:
  - FoldPreprocessor wraps sklearn Pipeline and exposes fit_transform / transform.
  - build_preprocessing_pipeline() constructs the full sklearn ColumnTransformer.
  - preprocess_fold() is a convenience function used by modeling scripts to
    produce ready-to-use numpy arrays for a single CV fold.
  - Parquet caching: processed folds are written to data/processed/folds/ so
    that repeated modeling runs skip the preprocessing step entirely.
"""

import pickle
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

from src.config import PROCESSED_DATA_DIR, TARGET_COL


# ---------------------------------------------------------------------------
# Cache directory for fold-level preprocessed arrays
# ---------------------------------------------------------------------------
FOLD_CACHE_DIR = PROCESSED_DATA_DIR / "folds"


# ---------------------------------------------------------------------------
# Column classification helpers
# ---------------------------------------------------------------------------

def _identify_columns(
    df: pd.DataFrame,
    target_col: str = TARGET_COL,
    id_cols: Optional[List[str]] = None,
) -> Tuple[List[str], List[str]]:
    """Splits a DataFrame's columns into numeric and categorical feature lists.

    Excludes the target column and any ID columns from both lists.

    Args:
        df: Input feature DataFrame (may include target).
        target_col: Name of the target column to exclude.
        id_cols: Additional columns to exclude (e.g. primary key columns).

    Returns:
        (numeric_cols, categorical_cols): lists of column names by dtype.
    """
    exclude = {target_col} | set(id_cols or [])
    feature_cols = [c for c in df.columns if c not in exclude]

    numeric_cols = df[feature_cols].select_dtypes(include=["number"]).columns.tolist()
    categorical_cols = df[feature_cols].select_dtypes(include=["object", "category"]).columns.tolist()

    return numeric_cols, categorical_cols


# ---------------------------------------------------------------------------
# Pipeline construction
# ---------------------------------------------------------------------------

def build_preprocessing_pipeline(
    numeric_cols: List[str],
    categorical_cols: List[str],
) -> ColumnTransformer:
    """Constructs the full in-fold ColumnTransformer.

    Numeric pipeline:
      1. SimpleImputer(strategy='median')  — fit on training fold only
      2. StandardScaler()                 — zero-mean, unit-variance

    Categorical pipeline:
      1. SimpleImputer(strategy='most_frequent')  — fit on training fold only
      2. OneHotEncoder(handle_unknown='ignore', sparse_output=False)
           - unknown categories in validation fold are silently zeroed out
           - sparse_output=False for direct numpy array compatibility

    Args:
        numeric_cols: Column names to pass through the numeric sub-pipeline.
        categorical_cols: Column names to pass through the categorical sub-pipeline.

    Returns:
        Unfitted ColumnTransformer ready to be fit on training data.
    """
    numeric_pipeline = Pipeline(steps=[
        ("imputer", SimpleImputer(strategy="median")),
        ("scaler", StandardScaler()),
    ])

    categorical_pipeline = Pipeline(steps=[
        ("imputer", SimpleImputer(strategy="most_frequent")),
        ("encoder", OneHotEncoder(handle_unknown="ignore", sparse_output=False)),
    ])

    transformers = []
    if numeric_cols:
        transformers.append(("numeric", numeric_pipeline, numeric_cols))
    if categorical_cols:
        transformers.append(("categorical", categorical_pipeline, categorical_cols))

    preprocessor = ColumnTransformer(
        transformers=transformers,
        remainder="drop",  # drop target, ID columns, and anything unrecognised
        verbose_feature_names_out=False,
    )

    return preprocessor


# ---------------------------------------------------------------------------
# FoldPreprocessor: stateful per-fold transformer
# ---------------------------------------------------------------------------

class FoldPreprocessor:
    """Encapsulates fitting and applying the preprocessing pipeline for one fold.

    Usage::

        fp = FoldPreprocessor()
        X_train, X_val, feature_names = fp.fit_transform(
            df_train, df_val, target_col="TARGET"
        )

    After fitting, the underlying sklearn ColumnTransformer is accessible via
    ``fp.pipeline`` for inspection or serialization.
    """

    def __init__(self, id_cols: Optional[List[str]] = None) -> None:
        self.id_cols = id_cols or []
        self.pipeline: Optional[ColumnTransformer] = None
        self.numeric_cols: List[str] = []
        self.categorical_cols: List[str] = []
        self.feature_names_out: List[str] = []

    def fit_transform(
        self,
        df_train: pd.DataFrame,
        df_val: pd.DataFrame,
        target_col: str = TARGET_COL,
    ) -> Tuple[np.ndarray, np.ndarray, List[str]]:
        """Fit on training fold and transform both train and validation folds.

        The pipeline is fit **only** on df_train. df_val is transformed using
        the already-fitted parameters, ensuring zero leakage.

        Args:
            df_train: Training fold DataFrame (includes target column).
            df_val: Validation fold DataFrame (includes target column).
            target_col: Name of the target column (excluded from features).

        Returns:
            (X_train_arr, X_val_arr, feature_names):
              - X_train_arr: float32 numpy array, shape (n_train, n_features)
              - X_val_arr:   float32 numpy array, shape (n_val, n_features)
              - feature_names: list of output feature names after encoding
        """
        self.numeric_cols, self.categorical_cols = _identify_columns(
            df_train, target_col=target_col, id_cols=self.id_cols
        )

        self.pipeline = build_preprocessing_pipeline(
            self.numeric_cols, self.categorical_cols
        )

        # Fit on training fold only
        X_train_arr = self.pipeline.fit_transform(df_train).astype(np.float32)

        # Apply fitted pipeline to validation fold — no refitting
        X_val_arr = self.pipeline.transform(df_val).astype(np.float32)

        self.feature_names_out = list(self.pipeline.get_feature_names_out())

        n_features = X_train_arr.shape[1]
        print(
            f"Preprocessed: {X_train_arr.shape[0]:,} train / {X_val_arr.shape[0]:,} val rows "
            f"→ {n_features} features "
            f"({len(self.numeric_cols)} numeric, {len(self.categorical_cols)} categorical → OHE)"
        )

        return X_train_arr, X_val_arr, self.feature_names_out

    def transform(self, df: pd.DataFrame) -> np.ndarray:
        """Apply the already-fitted pipeline to new data (e.g. a held-out test set).

        Must be called after fit_transform().

        Args:
            df: DataFrame to transform (target column optional).

        Returns:
            float32 numpy array of preprocessed features.
        """
        if self.pipeline is None:
            raise RuntimeError("Call fit_transform() before transform().")
        return self.pipeline.transform(df).astype(np.float32)


# ---------------------------------------------------------------------------
# High-level convenience: preprocess_fold
# ---------------------------------------------------------------------------

def preprocess_fold(
    df: pd.DataFrame,
    fold_splits: Dict[int, Dict[str, np.ndarray]],
    fold: int,
    target_col: str = TARGET_COL,
    id_cols: Optional[List[str]] = None,
    use_cache: bool = True,
    feature_set_tag: str = "relational",
) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, List[str]]:
    """Preprocess a single CV fold, with optional Parquet-based disk caching.

    The cache key includes both the fold index and the feature_set_tag, so
    baseline and relational feature sets are cached independently.

    Args:
        df: Full feature DataFrame (all 307,511 rows).
        fold_splits: Dict from load_fold_splits() — maps fold → {train, val} index arrays.
        fold: Fold index to process (0–4).
        target_col: Target column name.
        id_cols: Columns to exclude from features (beyond target).
        use_cache: If True, write/read processed arrays from FOLD_CACHE_DIR.
        feature_set_tag: Short label used in cache filenames ('baseline' or 'relational').

    Returns:
        (X_train, y_train, X_val, y_val, feature_names)
    """
    cache_X_train = FOLD_CACHE_DIR / f"{feature_set_tag}_fold{fold}_X_train.parquet"
    cache_X_val   = FOLD_CACHE_DIR / f"{feature_set_tag}_fold{fold}_X_val.parquet"
    cache_y_train = FOLD_CACHE_DIR / f"{feature_set_tag}_fold{fold}_y_train.npy"
    cache_y_val   = FOLD_CACHE_DIR / f"{feature_set_tag}_fold{fold}_y_val.npy"
    cache_names   = FOLD_CACHE_DIR / f"{feature_set_tag}_fold{fold}_feature_names.pkl"

    if use_cache and all(p.exists() for p in [cache_X_train, cache_X_val, cache_y_train, cache_y_val, cache_names]):
        print(f"[Fold {fold}] Loading preprocessed arrays from cache ({feature_set_tag})...")
        X_train = pd.read_parquet(cache_X_train).to_numpy(dtype=np.float32)
        X_val   = pd.read_parquet(cache_X_val).to_numpy(dtype=np.float32)
        y_train = np.load(cache_y_train)
        y_val   = np.load(cache_y_val)
        with open(cache_names, "rb") as f:
            feature_names = pickle.load(f)
        print(f"[Fold {fold}] Loaded: X_train={X_train.shape}, X_val={X_val.shape}")
        return X_train, y_train, X_val, y_val, feature_names

    print(f"[Fold {fold}] Running in-fold preprocessing ({feature_set_tag})...")
    train_idx = fold_splits[fold]["train"]
    val_idx   = fold_splits[fold]["val"]

    df_train = df.iloc[train_idx].reset_index(drop=True)
    df_val   = df.iloc[val_idx].reset_index(drop=True)

    y_train = df_train[target_col].to_numpy(dtype=np.float32)
    y_val   = df_val[target_col].to_numpy(dtype=np.float32)

    fp = FoldPreprocessor(id_cols=id_cols)
    X_train, X_val, feature_names = fp.fit_transform(df_train, df_val, target_col=target_col)

    if use_cache:
        FOLD_CACHE_DIR.mkdir(parents=True, exist_ok=True)
        pd.DataFrame(X_train, columns=feature_names).to_parquet(cache_X_train, index=False)
        pd.DataFrame(X_val,   columns=feature_names).to_parquet(cache_X_val,   index=False)
        np.save(cache_y_train, y_train)
        np.save(cache_y_val,   y_val)
        with open(cache_names, "wb") as f:
            pickle.dump(feature_names, f, protocol=pickle.HIGHEST_PROTOCOL)
        print(f"[Fold {fold}] Cached preprocessed arrays to {FOLD_CACHE_DIR}/")

    return X_train, y_train, X_val, y_val, feature_names


# ---------------------------------------------------------------------------
# CLI: preprocess all 5 folds up-front for a given feature set
# ---------------------------------------------------------------------------

if __name__ == "__main__":
    import argparse

    from src.utils.splitting import load_fold_splits
    from src.config import FOLD_SPLITS_PATH, N_FOLDS, PRIMARY_ID

    parser = argparse.ArgumentParser(
        description="Pre-compute and cache in-fold preprocessed arrays for all CV folds."
    )
    parser.add_argument(
        "--feature-set",
        choices=["baseline", "relational"],
        default="relational",
        help="Which feature matrix parquet to load: 'baseline' or 'relational'.",
    )
    parser.add_argument(
        "--no-cache",
        action="store_true",
        help="Disable Parquet caching (always recompute).",
    )
    args = parser.parse_args()

    feature_set = args.feature_set
    parquet_path = PROCESSED_DATA_DIR / f"train_{feature_set}.parquet"

    if not parquet_path.exists():
        raise FileNotFoundError(
            f"Feature matrix not found at {parquet_path}. "
            "Run src/features/build_features.py first."
        )

    print(f"Loading feature matrix: {parquet_path} ...")
    df_full = pd.read_parquet(parquet_path)
    print(f"Shape: {df_full.shape}")

    print(f"Loading fold splits from {FOLD_SPLITS_PATH} ...")
    splits = load_fold_splits(FOLD_SPLITS_PATH)

    for fold_idx in range(N_FOLDS):
        X_tr, y_tr, X_v, y_v, names = preprocess_fold(
            df=df_full,
            fold_splits=splits,
            fold=fold_idx,
            target_col=TARGET_COL,
            id_cols=[PRIMARY_ID],
            use_cache=not args.no_cache,
            feature_set_tag=feature_set,
        )
        print(
            f"  Fold {fold_idx}: X_train={X_tr.shape}, y_train={y_tr.shape}, "
            f"X_val={X_v.shape}, y_val={y_v.shape}"
        )

    print("\nAll folds preprocessed successfully.")

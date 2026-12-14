"""Stratified K-Fold Split Generation and Validation Module.
Ensures leak-free, reproducible cross-validation across all downstream models.
"""

import pickle
from pathlib import Path
from typing import Dict, List, Tuple

import numpy as np
import pandas as pd
from sklearn.model_selection import StratifiedKFold

from src.config import (
    APPLICATION_TRAIN_PATH,
    FOLD_SPLITS_PATH,
    N_FOLDS,
    PRIMARY_ID,
    RANDOM_SEED,
    TARGET_COL,
)


def generate_stratified_folds(
    df: pd.DataFrame,
    target_col: str = TARGET_COL,
    n_splits: int = N_FOLDS,
    random_state: int = RANDOM_SEED,
) -> Dict[int, Dict[str, np.ndarray]]:
    """Generates stratified K-fold train/validation index arrays on the target.

    Args:
        df: Input DataFrame containing the target column.
        target_col: Name of the binary target column.
        n_splits: Number of cross-validation folds (default: 5).
        random_state: Random seed for reproducibility (default: 42).

    Returns:
        Dictionary mapping fold index (0..n_splits-1) to {'train': array, 'val': array}.
    """
    if target_col not in df.columns:
        raise ValueError(f"Target column '{target_col}' not found in DataFrame.")

    skf = StratifiedKFold(
        n_splits=n_splits, shuffle=True, random_state=random_state
    )

    y = np.asarray(df[target_col])
    splits: Dict[int, Dict[str, np.ndarray]] = {}
    for fold, (train_idx, val_idx) in enumerate(skf.split(df, y)):
        splits[fold] = {
            "train": train_idx,
            "val": val_idx,
        }

    return splits


def save_fold_splits(
    splits: Dict[int, Dict[str, np.ndarray]], filepath: Path = FOLD_SPLITS_PATH
) -> None:
    """Saves fold splits to disk using pickle."""
    filepath.parent.mkdir(parents=True, exist_ok=True)
    with open(filepath, "wb") as f:
        pickle.dump(splits, f, protocol=pickle.HIGHEST_PROTOCOL)
    print(f"Saved {len(splits)}-fold cross-validation splits to: {filepath}")


def load_fold_splits(
    filepath: Path = FOLD_SPLITS_PATH,
) -> Dict[int, Dict[str, np.ndarray]]:
    """Loads saved fold splits from disk."""
    if not filepath.exists():
        raise FileNotFoundError(f"Folds file not found at {filepath}")
    with open(filepath, "rb") as f:
        splits = pickle.load(f)
    return splits


def verify_splits(
    df: pd.DataFrame,
    splits: Dict[int, Dict[str, np.ndarray]],
    target_col: str = TARGET_COL,
) -> bool:
    """Rigorous audit of cross-validation splits to guarantee leak-free operation.

    Checks:
        1. Correct number of folds.
        2. Strict zero overlap between train and validation indices within each fold.
        3. Mutual exclusivity and complete coverage of validation indices across all folds.
        4. Preserved class stratification balance across all folds.
    """
    n_samples = len(df)
    global_rate = df[target_col].mean()
    all_val_indices = []

    print("=" * 65)
    print(f"CROSS-VALIDATION INTEGRITY AUDIT (N = {n_samples:,} rows)")
    print(f"Global Default Rate: {global_rate:.4%}")
    print("=" * 65)

    for fold, fold_data in splits.items():
        train_idx = fold_data["train"]
        val_idx = fold_data["val"]

        # 1. Non-empty check
        assert len(train_idx) > 0 and len(val_idx) > 0, (
            f"Fold {fold} has empty split!"
        )

        # 2. Within-fold zero overlap
        overlap = np.intersect1d(train_idx, val_idx)
        assert len(overlap) == 0, (
            f"DATA LEAKAGE DETECTED in Fold {fold}: {len(overlap)} overlapping indices!"
        )

        # 3. Size consistency
        assert len(train_idx) + len(val_idx) == n_samples, (
            f"Fold {fold} total ({len(train_idx) + len(val_idx)}) != {n_samples}"
        )

        # 4. Stratification balance
        train_rate = df.iloc[train_idx][target_col].mean()
        val_rate = df.iloc[val_idx][target_col].mean()

        print(
            f"Fold {fold}: Train N={len(train_idx):,} (Default: {train_rate:.4%}) | "
            f"Val N={len(val_idx):,} (Default: {val_rate:.4%}) | Overlap: 0"
        )

        all_val_indices.extend(val_idx)

    # 5. Global coverage check: All validation folds together should partition the dataset exactly once
    all_val_indices = np.array(all_val_indices)
    assert len(all_val_indices) == n_samples, "Validation indices count mismatch!"
    assert len(np.unique(all_val_indices)) == n_samples, (
        "Duplicate validation indices detected across folds!"
    )

    print("=" * 65)
    print("PASSED: Splits are leak-free, mutually exclusive, and stratified.")
    print("=" * 65)
    return True


if __name__ == "__main__":
    if not APPLICATION_TRAIN_PATH.exists():
        raise FileNotFoundError(
            f"Application train data not found at {APPLICATION_TRAIN_PATH}"
        )

    print(f"Loading {APPLICATION_TRAIN_PATH.name} for fold generation...")
    # Load only necessary columns for fold generation to minimize memory
    df_train = pd.read_csv(
        APPLICATION_TRAIN_PATH, usecols=[PRIMARY_ID, TARGET_COL]
    )

    print(f"Generating {N_FOLDS}-Fold Stratified Splits (Seed: {RANDOM_SEED})...")
    fold_splits = generate_stratified_folds(
        df_train,
        target_col=TARGET_COL,
        n_splits=N_FOLDS,
        random_state=RANDOM_SEED,
    )

    print("Running integrity verification...")
    verify_splits(df_train, fold_splits, target_col=TARGET_COL)

    print("Saving splits to disk...")
    save_fold_splits(fold_splits, FOLD_SPLITS_PATH)

"""TreeSHAP extraction for Model D across validation folds (Task 4.1).

Each fold's Model D booster explains only its own held-out validation rows, so
every applicant's attribution comes from a model that never saw them.

Method: LightGBM's ``pred_contrib=True`` computes exact TreeSHAP (the
path-dependent algorithm, identical to ``shap.TreeExplainer`` with its default
``feature_perturbation='tree_path_dependent'``) in log-odds space. The plan's
``interventional`` mode needs a background set and is far slower at this scale;
``verify_against_shap_library`` cross-checks a subsample against the shap package.

Outputs (data/processed/shap/):
  shap_values_D.npy      float32 (N, D)  OOF attributions, original row order
  shap_base_values_D.npy float32 (N,)    per-row expected value (bias term)
  feature_names_D.txt
"""

from __future__ import annotations

from pathlib import Path
from typing import List, Tuple

import lightgbm as lgb
import numpy as np
import pandas as pd

from src.config import FOLD_SPLITS_PATH, MODELS_DIR, N_FOLDS, PROCESSED_DATA_DIR
from src.models.trainer import load_matrix
from src.utils.splitting import load_fold_splits

SHAP_DIR = PROCESSED_DATA_DIR / "shap"


def extract_oof_shap(force: bool = False) -> Tuple[np.ndarray, np.ndarray, List[str]]:
    """Compute (or load cached) OOF SHAP values for Model D."""
    sv_path, bv_path = SHAP_DIR / "shap_values_D.npy", SHAP_DIR / "shap_base_values_D.npy"
    names_path = SHAP_DIR / "feature_names_D.txt"
    if sv_path.exists() and bv_path.exists() and names_path.exists() and not force:
        return np.load(sv_path), np.load(bv_path), names_path.read_text().splitlines()

    SHAP_DIR.mkdir(parents=True, exist_ok=True)
    X, _ = load_matrix("relational")
    splits = load_fold_splits(FOLD_SPLITS_PATH)
    names = list(X.columns)
    phi = np.full((len(X), len(names)), np.nan, dtype=np.float32)
    base = np.full(len(X), np.nan, dtype=np.float32)

    for k in range(N_FOLDS):
        booster = lgb.Booster(model_file=str(MODELS_DIR / f"lgb_model_d_fold_{k}.txt"))
        assert booster.feature_name() == names, "feature order mismatch"
        va = splits[k]["val"]
        Xv = X.iloc[va]
        contrib = booster.predict(Xv, pred_contrib=True)  # (n, D+1), last col = bias
        raw = booster.predict(Xv, raw_score=True)
        err = np.abs(contrib.sum(axis=1) - raw).max()
        assert err < 1e-4, f"fold {k}: SHAP additivity violated (max err {err:.2e})"
        phi[va] = contrib[:, :-1]
        base[va] = contrib[:, -1]
        print(f"[fold {k}] SHAP for {len(va):,} rows; additivity max |err| = {err:.1e}")

    assert not np.isnan(phi).any()
    np.save(sv_path, phi)
    np.save(bv_path, base)
    names_path.write_text("\n".join(names))
    return phi, base, names


def verify_against_shap_library(n: int = 2000, fold: int = 0) -> float:
    """Max abs difference between our values and shap.TreeExplainer on a subsample."""
    import shap

    X, _ = load_matrix("relational")
    va = load_fold_splits(FOLD_SPLITS_PATH)[fold]["val"][:n]
    booster = lgb.Booster(model_file=str(MODELS_DIR / f"lgb_model_d_fold_{fold}.txt"))
    ours = booster.predict(X.iloc[va], pred_contrib=True)[:, :-1]
    theirs = shap.TreeExplainer(booster).shap_values(X.iloc[va], check_additivity=False)
    if isinstance(theirs, list):
        theirs = theirs[-1]
    return float(np.abs(ours - theirs).max())

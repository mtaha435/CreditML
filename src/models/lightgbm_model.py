"""Models C & D: LightGBM (Tasks 3.3 and 3.4).

Identical hyperparameters for both models so the ablation isolates the feature
set. Early stopping monitors PR-AUC on an *inner* 10 % stratified holdout of the
training fold (not the validation fold) so that out-of-fold scores are not
tuned on the data they are evaluated on.
"""

from __future__ import annotations

from typing import Tuple

import lightgbm as lgb
import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split

from src.config import RANDOM_SEED

LGB_PARAMS = dict(
    n_estimators=1000,
    learning_rate=0.03,
    num_leaves=31,
    max_depth=6,
    subsample=0.8,
    subsample_freq=1,  # LightGBM ignores `subsample` unless bagging_freq > 0
    colsample_bytree=0.8,
    random_state=RANDOM_SEED,
    metric="average_precision",  # sole monitored metric -> early stopping is on PR-AUC
    verbose=-1,
)
EARLY_STOPPING_ROUNDS = 50
INNER_VAL_FRACTION = 0.10


def fit_predict_lgbm(
    X_train: pd.DataFrame,
    y_train: np.ndarray,
    X_val: pd.DataFrame,
) -> Tuple[np.ndarray, lgb.LGBMClassifier, dict]:
    """Fit on the training fold, return validation-fold probabilities and the model."""
    spw = float((y_train == 0).sum() / (y_train == 1).sum())  # ~11.38
    X_fit, X_es, y_fit, y_es = train_test_split(
        X_train, y_train, test_size=INNER_VAL_FRACTION, stratify=y_train,
        random_state=RANDOM_SEED,
    )
    clf = lgb.LGBMClassifier(scale_pos_weight=spw, **LGB_PARAMS)
    clf.fit(
        X_fit, y_fit,
        eval_X=X_es,
        eval_y=y_es,
        callbacks=[lgb.early_stopping(EARLY_STOPPING_ROUNDS, verbose=False)],
    )
    return clf.predict_proba(X_val)[:, 1], clf, {"best_iteration": int(clf.best_iteration_)}

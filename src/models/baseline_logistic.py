"""Models A & B: class-weighted Logistic Regression (Tasks 3.1 and 3.2).

Model A uses Feature Set 1 (application only); Model B uses Feature Set 2
(application + relational + domain ratios). Preprocessing (median impute,
StandardScaler, OHE) is fit on the training fold only via FoldPreprocessor.
"""

from __future__ import annotations

from typing import Tuple

import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression

from src.config import RANDOM_SEED
from src.features.preprocessing import FoldPreprocessor


def fit_predict_logistic(
    X_train: pd.DataFrame,
    y_train: np.ndarray,
    X_val: pd.DataFrame,
) -> Tuple[np.ndarray, dict]:
    """Fit on the training fold, return validation-fold default probabilities."""
    # SimpleImputer(most_frequent) is safest on plain object columns
    cat_cols = X_train.select_dtypes(include="category").columns
    X_train = X_train.astype({c: "object" for c in cat_cols})
    X_val = X_val.astype({c: "object" for c in cat_cols})

    fp = FoldPreprocessor()
    A_train, A_val, names = fp.fit_transform(X_train, X_val, target_col="__none__")

    clf = LogisticRegression(
        class_weight="balanced", max_iter=1000, solver="lbfgs", C=1.0,
        random_state=RANDOM_SEED,
    )
    clf.fit(A_train, y_train)
    return clf.predict_proba(A_val)[:, 1], {"n_features": len(names), "n_iter": int(clf.n_iter_[0])}

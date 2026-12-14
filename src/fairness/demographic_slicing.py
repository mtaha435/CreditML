"""Sensitive-attribute extraction and fairness-through-unawareness setup (Task 5.1).

Gender comes from ``CODE_GENDER`` (the 4 'XNA' rows are excluded from gender
audits). Age = -DAYS_BIRTH / 365.25, binned into <25, 25-34, 35-49, 50+.

"Unawareness" is implemented by the C_U / D_U models (src.models.trainer), which
withhold ``CODE_GENDER``, ``DAYS_BIRTH`` and the age-derived
``RATIO_EMPLOYED_TO_BIRTH``. Remaining features can still act as proxies; the
audit therefore evaluates aware and unaware models side by side.
"""

from __future__ import annotations

from typing import Dict, Tuple

import numpy as np
import pandas as pd

from src.config import PROCESSED_DATA_DIR

AGE_BINS = [0, 25, 35, 50, 200]
AGE_LABELS = ["<25", "25-34", "35-49", "50+"]


def load_sensitive_attributes() -> pd.DataFrame:
    """Return a DataFrame aligned with the feature-matrix rows.

    Columns: gender ('M'/'F'/'XNA'), age_years, age_group, gender_valid (bool).
    """
    d = pd.read_parquet(PROCESSED_DATA_DIR / "train_baseline.parquet", columns=["CODE_GENDER", "DAYS_BIRTH"])
    age = (-d["DAYS_BIRTH"] / 365.25).astype("float64")
    out = pd.DataFrame({
        "gender": d["CODE_GENDER"].astype(str).to_numpy(),
        "age_years": age.to_numpy(),
        "age_group": pd.cut(age, AGE_BINS, right=False, labels=AGE_LABELS).astype(str).to_numpy(),
    })
    out["gender_valid"] = out["gender"].isin(["M", "F"])
    return out


def attribute_views(sens: pd.DataFrame) -> Dict[str, Tuple[np.ndarray, np.ndarray]]:
    """{attribute: (row_mask, group_labels_for_masked_rows)} for the audit."""
    return {
        "gender": (sens["gender_valid"].to_numpy(), sens.loc[sens["gender_valid"], "gender"].to_numpy()),
        "age": (np.ones(len(sens), dtype=bool), sens["age_group"].to_numpy()),
    }

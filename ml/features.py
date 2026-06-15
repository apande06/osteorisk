"""Feature assembly for the career-ending-risk model.

Clinical purpose:
    The risk model reasons over two complementary views of an athlete: what the
    MRI shows (grade, edema burden, fracture line, bone geometry) and the context
    that drives bone health (training load, energy availability, prior injuries,
    BMD, vitamin D). This module assembles those into one feature table, keeping
    the subject-level train/val/test split intact.

Technical purpose:
    Reads ``clinical.csv`` + ``splits.csv``, coerces booleans to 0/1, and returns
    NumPy matrices for scikit-learn.
"""

from __future__ import annotations

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import numpy as np
import pandas as pd

import constants as C
from exceptions import InsufficientDataError

_BOOL_COLS = ("sex_female", "energy_availability_low", "fracture_line", "site_high_risk")
TARGET = "career_ending"


def load_feature_frame() -> pd.DataFrame:
    """Load and join clinical + biomarker + split data, with booleans as 0/1.

    Raises:
        InsufficientDataError: If the dataset has not been generated/split.
    """
    if not C.CLINICAL_CSV.exists():
        raise InsufficientDataError(0, 1)
    df = pd.read_csv(C.CLINICAL_CSV)
    splits_path = C.DATASET_DIR / "splits.csv"
    if not splits_path.exists():
        raise InsufficientDataError(0, 1)
    df = df.merge(pd.read_csv(splits_path), on="athlete_id")
    for col in _BOOL_COLS:
        df[col] = df[col].astype(int)
    df[TARGET] = df[TARGET].astype(int)
    return df


def get_split(df: pd.DataFrame, split: str) -> tuple[np.ndarray, np.ndarray, pd.DataFrame]:
    """Return ``(X, y, rows)`` for one split.

    Args:
        df: Frame from :func:`load_feature_frame`.
        split: One of ``"train"``, ``"val"``, ``"test"``.

    Returns:
        Feature matrix, target vector, and the underlying rows (for reporting).
    """
    rows = df[df["split"] == split].reset_index(drop=True)
    X = rows[list(C.ALL_FEATURES)].to_numpy(dtype=np.float32)
    y = rows[TARGET].to_numpy(dtype=int)
    return X, y, rows


__all__ = ["load_feature_frame", "get_split", "TARGET"]

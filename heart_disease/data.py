"""Load the Cleveland heart-disease data from the UCI Machine Learning Repository."""

from __future__ import annotations

import urllib.request
from pathlib import Path

import numpy as np
import pandas as pd

URL = ("https://archive.ics.uci.edu/ml/machine-learning-databases/"
       "heart-disease/processed.cleveland.data")

COLUMNS = [
    "age", "sex", "cp", "trestbps", "chol", "fbs", "restecg",
    "thalach", "exang", "oldpeak", "slope", "ca", "thal", "num",
]

# Plain numbers, and codes that name a category rather than an amount.
NUMERIC = ["age", "trestbps", "chol", "thalach", "oldpeak", "ca"]
CATEGORICAL = ["sex", "cp", "fbs", "restecg", "exang", "slope", "thal"]


def download(path: Path) -> Path:
    """Fetch the data file once and keep a copy at ``path``."""
    path.parent.mkdir(parents=True, exist_ok=True)
    urllib.request.urlretrieve(URL, path)
    return path


def load(path: str | Path = "data/processed.cleveland.data") -> tuple[pd.DataFrame, pd.Series]:
    """Return ``(features, target)``. The target is 1 for heart disease, 0 for none.

    The file marks missing values with ``?``. They are kept as missing here and
    filled in later inside each cross-validation fold, so no patients are thrown
    away and nothing about a test fold leaks into training.
    """
    path = Path(path)
    if not path.exists():
        download(path)
    frame = pd.read_csv(path, header=None, names=COLUMNS, na_values="?")
    target = (frame.pop("num") > 0).astype(int)  # 1 to 4 all mean "disease present"
    return frame, target


def validate(features: pd.DataFrame, target: pd.Series) -> None:
    """Fail early with a clear message if the file is not the expected data."""
    if list(features.columns) != COLUMNS[:-1]:
        raise ValueError(f"Unexpected columns: {list(features.columns)}")
    if len(features) < 100:
        raise ValueError(f"Only {len(features)} rows; is this the right file?")
    if not set(np.unique(target)) <= {0, 1}:
        raise ValueError("The target must be 0 or 1")

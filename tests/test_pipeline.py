"""Checks that the code runs end to end.

These use a small made-up table with the same columns as the real data, so they
test the code, not the medical question. The real results come from
``python -m heart_disease.evaluate``.
"""

import numpy as np
import pandas as pd
import pytest

from heart_disease import data
from heart_disease.evaluate import compare
from heart_disease.models import build_models


def made_up_patients(n: int = 150, seed: int = 0):
    rng = np.random.default_rng(seed)
    sick = rng.integers(0, 2, n)
    features = pd.DataFrame({
        "age": rng.normal(54, 9, n) + 4 * sick,
        "sex": rng.integers(0, 2, n),
        "cp": rng.integers(1, 5, n),
        "trestbps": rng.normal(131, 17, n),
        "chol": rng.normal(246, 50, n),
        "fbs": rng.integers(0, 2, n),
        "restecg": rng.integers(0, 3, n),
        "thalach": rng.normal(150, 22, n) - 15 * sick,
        "exang": rng.integers(0, 2, n),
        "oldpeak": np.abs(rng.normal(1, 1, n)) + sick,
        "slope": rng.integers(1, 4, n),
        "ca": rng.integers(0, 4, n).astype(float),
        "thal": rng.choice([3.0, 6.0, 7.0], n),
    })
    features.loc[[3, 40], "ca"] = np.nan      # the real file has a few missing values
    features.loc[[7], "thal"] = np.nan
    return features, pd.Series(sick)


def test_every_model_trains_with_missing_values():
    features, target = made_up_patients()
    for name, model in build_models().items():
        model.fit(features, target)
        assert set(model.predict(features)) <= {0, 1}, name


def test_compare_returns_sensible_scores():
    features, target = made_up_patients()
    table = compare(features, target, folds=3, repeats=2)
    assert {"model", "accuracy", "roc_auc", "sensitivity", "precision"} <= set(table.columns)
    assert table[["accuracy", "roc_auc", "sensitivity", "precision"]].to_numpy().min() >= 0
    assert table[["accuracy", "roc_auc", "sensitivity", "precision"]].to_numpy().max() <= 1
    assert (table["roc_auc"] > 0.55).all()       # the made-up signal is learnable
    assert table["roc_auc"].is_monotonic_decreasing


def test_loader_turns_question_marks_into_missing_and_target_into_0_or_1(tmp_path):
    rows = [
        "63.0,1.0,1.0,145.0,233.0,1.0,2.0,150.0,0.0,2.3,3.0,0.0,6.0,0",
        "67.0,1.0,4.0,160.0,286.0,0.0,2.0,108.0,1.0,1.5,2.0,3.0,3.0,2",
        "37.0,1.0,3.0,130.0,250.0,0.0,0.0,187.0,0.0,3.5,3.0,?,3.0,0",
    ]
    path = tmp_path / "tiny.data"
    path.write_text("\n".join(rows) + "\n")
    features, target = data.load(path)
    assert features["ca"].isna().sum() == 1
    assert target.tolist() == [0, 1, 0]          # "2" (disease) becomes 1
    with pytest.raises(ValueError):
        data.validate(features, target)          # three rows is not the real file

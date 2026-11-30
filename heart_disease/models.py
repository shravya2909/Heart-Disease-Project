"""The models that are compared, each wrapped so preprocessing is part of the model."""

from __future__ import annotations

from sklearn.compose import ColumnTransformer
from sklearn.ensemble import RandomForestClassifier
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.svm import SVC

from .data import CATEGORICAL, NUMERIC


def preprocessing(scale: bool) -> ColumnTransformer:
    """Fill gaps, one-hot encode category codes and (for distance-based models) scale numbers."""
    numeric_steps = [("fill", SimpleImputer(strategy="median"))]
    if scale:
        numeric_steps.append(("scale", StandardScaler()))
    return ColumnTransformer([
        ("numbers", Pipeline(numeric_steps), NUMERIC),
        ("categories", Pipeline([
            ("fill", SimpleImputer(strategy="most_frequent")),
            ("one_hot", OneHotEncoder(handle_unknown="ignore")),
        ]), CATEGORICAL),
    ])


def build_models(seed: int = 42) -> dict:
    """Name -> unfitted model. Scaling lives inside each model, so it is learned from training data only."""
    models = {
        "Logistic regression": Pipeline([
            ("prep", preprocessing(scale=True)),
            ("model", LogisticRegression(max_iter=5000)),
        ]),
        "Support vector machine": Pipeline([
            ("prep", preprocessing(scale=True)),
            ("model", SVC(kernel="rbf")),
        ]),
        "Random forest": Pipeline([
            ("prep", preprocessing(scale=False)),
            ("model", RandomForestClassifier(n_estimators=300, random_state=seed)),
        ]),
    }
    try:  # XGBoost is optional: the comparison runs without it
        from xgboost import XGBClassifier
    except ImportError:
        return models
    models["XGBoost"] = Pipeline([
        ("prep", preprocessing(scale=False)),
        ("model", XGBClassifier(n_estimators=200, max_depth=3, learning_rate=0.05,
                                eval_metric="logloss", random_state=seed)),
    ])
    return models

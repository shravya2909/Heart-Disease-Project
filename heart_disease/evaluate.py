"""Compare the models with repeated cross-validation and draw the figures.

    python -m heart_disease.evaluate                       # downloads the data once
    python -m heart_disease.evaluate --data path/to/processed.cleveland.data
"""

from __future__ import annotations

import argparse
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.inspection import permutation_importance
from sklearn.metrics import ConfusionMatrixDisplay, RocCurveDisplay
from sklearn.model_selection import (
    RepeatedStratifiedKFold,
    StratifiedKFold,
    cross_val_predict,
    cross_validate,
    train_test_split,
)

from . import data
from .models import build_models

SCORING = {
    "accuracy": "accuracy",
    "roc_auc": "roc_auc",
    "sensitivity": "recall",      # share of sick patients that are caught
    "precision": "precision",
}


def compare(features, target, seed: int = 42, folds: int = 5, repeats: int = 10) -> pd.DataFrame:
    """Mean and spread of each metric over ``folds * repeats`` train/test splits."""
    splitter = RepeatedStratifiedKFold(n_splits=folds, n_repeats=repeats, random_state=seed)
    rows = []
    for name, model in build_models(seed).items():
        scores = cross_validate(model, features, target, cv=splitter, scoring=SCORING)
        row = {"model": name}
        for metric in SCORING:
            values = scores[f"test_{metric}"]
            row[metric] = values.mean()
            row[f"{metric}_std"] = values.std()
        rows.append(row)
    return pd.DataFrame(rows).sort_values("roc_auc", ascending=False).reset_index(drop=True)


def single_split_accuracy(features, target, seed: int = 42) -> pd.DataFrame:
    """The original notebook's approach (one 80/20 split), shown to illustrate how unstable it is."""
    rows = []
    for split_seed in range(seed, seed + 20):
        x_train, x_test, y_train, y_test = train_test_split(
            features, target, test_size=0.2, random_state=split_seed, stratify=target)
        for name, model in build_models(seed).items():
            rows.append({"split": split_seed, "model": name,
                         "accuracy": model.fit(x_train, y_train).score(x_test, y_test)})
    return pd.DataFrame(rows)


def plot_comparison(table: pd.DataFrame, path: Path) -> None:
    fig, axes = plt.subplots(1, 2, figsize=(10.5, 4.2), sharey=False)
    for ax, metric, label in ((axes[0], "accuracy", "Accuracy"), (axes[1], "roc_auc", "ROC AUC")):
        ordered = table.sort_values(metric)
        ax.barh(ordered["model"], ordered[metric], xerr=ordered[f"{metric}_std"],
                color="#d81b60", alpha=0.85, capsize=3)
        ax.set_xlim(0.6, 1.0)
        ax.set_xlabel(f"{label} (mean ± spread over 50 splits)")
        ax.grid(axis="x", alpha=0.3)
    fig.tight_layout()
    fig.savefig(path, dpi=130)
    plt.close(fig)


def plot_roc_and_confusion(features, target, best_name: str, seed: int, path: Path) -> None:
    model = build_models(seed)[best_name]
    cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=seed)
    method = "decision_function" if hasattr(model, "decision_function") else "predict_proba"
    score = cross_val_predict(model, features, target, cv=cv, method=method)
    if score.ndim == 2:
        score = score[:, 1]
    predicted = cross_val_predict(model, features, target, cv=cv)

    fig, (left, right) = plt.subplots(1, 2, figsize=(9.5, 4.2))
    RocCurveDisplay.from_predictions(target, score, ax=left, name=best_name)
    left.plot([0, 1], [0, 1], "--", color="#90a4ae")
    left.set_title("ROC curve (every patient predicted while held out)")
    ConfusionMatrixDisplay.from_predictions(
        target, predicted, display_labels=["No disease", "Disease"], ax=right, cmap="PuRd", colorbar=False)
    right.set_title("Confusion matrix (held-out predictions)")
    fig.tight_layout()
    fig.savefig(path, dpi=130)
    plt.close(fig)


def plot_importance(features, target, seed: int, path: Path) -> None:
    """Which measurements matter most, measured on data the model has not seen."""
    x_train, x_test, y_train, y_test = train_test_split(
        features, target, test_size=0.25, random_state=seed, stratify=target)
    model = build_models(seed)["Logistic regression"].fit(x_train, y_train)
    result = permutation_importance(model, x_test, y_test, n_repeats=30, random_state=seed,
                                    scoring="roc_auc")
    order = np.argsort(result.importances_mean)
    fig, ax = plt.subplots(figsize=(6.5, 4.6))
    ax.barh(np.array(features.columns)[order], result.importances_mean[order],
            xerr=result.importances_std[order], color="#d81b60", alpha=0.85, capsize=3)
    ax.set_xlabel("Drop in ROC AUC when the measurement is shuffled")
    ax.set_title("Logistic regression: what the model relies on")
    ax.grid(axis="x", alpha=0.3)
    fig.tight_layout()
    fig.savefig(path, dpi=130)
    plt.close(fig)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", default="data/processed.cleveland.data")
    parser.add_argument("--out", default="docs")
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    features, target = data.load(args.data)
    data.validate(features, target)
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)

    print(f"{len(features)} patients, {int(target.sum())} with heart disease, "
          f"{int(features.isna().any(axis=1).sum())} with a missing value")
    table = compare(features, target, seed=args.seed)
    table.to_csv(out / "model_comparison.csv", index=False)
    print(table.round(3).to_string(index=False))

    spread = single_split_accuracy(features, target, seed=args.seed)
    summary = spread.groupby("model")["accuracy"].agg(["min", "max"])
    summary.to_csv(out / "single_split_spread.csv")
    print("\nAccuracy of one 80/20 split, over 20 different splits:")
    print(summary.round(3).to_string())

    plot_comparison(table, out / "model_comparison.png")
    plot_roc_and_confusion(features, target, table.loc[0, "model"], args.seed, out / "best_model.png")
    plot_importance(features, target, args.seed, out / "feature_importance.png")
    print(f"\nWrote results and figures to {out.resolve()}")


if __name__ == "__main__":
    main()

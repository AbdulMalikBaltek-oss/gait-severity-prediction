"""Regression metrics at stride level and at subject level."""

from __future__ import annotations

import numpy as np
import pandas as pd


def regression_metrics(y_true, y_pred) -> dict[str, float]:
    y_true, y_pred = np.asarray(y_true, float), np.asarray(y_pred, float)
    error = y_pred - y_true
    mse = float(np.mean(error**2))
    total = float(np.sum((y_true - y_true.mean()) ** 2))
    varies = y_true.std() > 0 and y_pred.std() > 1e-9
    return {
        "MAE": float(np.mean(np.abs(error))),
        "R": float(np.corrcoef(y_true, y_pred)[0, 1]) if varies else float("nan"),
        "R2": 1 - float(np.sum(error**2)) / total if total > 0 else float("nan"),
        "MSE": mse,
        "RMSE": mse**0.5,
    }


def subject_metrics(predictions: pd.DataFrame) -> dict[str, float]:
    """Average each person's stride predictions first, then score one value per person."""
    people = predictions.groupby("subject")[["y_true", "y_pred"]].mean()
    return regression_metrics(people["y_true"], people["y_pred"])


def bootstrap_mae(errors, draws: int = 5000, seed: int = 0) -> list[float]:
    """95% interval for the mean absolute error, resampling people."""
    errors = np.asarray(errors, float)
    picks = np.random.default_rng(seed).integers(0, len(errors), (draws, len(errors)))
    return [float(v) for v in np.percentile(errors[picks].mean(1), [2.5, 97.5])]

"""Classical regressors on the raw gait features, plus a constant predictor."""

from __future__ import annotations

from sklearn.dummy import DummyRegressor
from sklearn.ensemble import ExtraTreesRegressor, RandomForestRegressor
from sklearn.neighbors import KNeighborsRegressor
from sklearn.neural_network import MLPRegressor
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler


def make_baselines(seed: int = 42) -> dict:
    return {
        "Median": DummyRegressor(strategy="median"),
        "KNN": make_pipeline(StandardScaler(), KNeighborsRegressor()),
        "MLP": make_pipeline(
            StandardScaler(),
            MLPRegressor(hidden_layer_sizes=(64, 32), early_stopping=True, random_state=seed),
        ),
        "RF": RandomForestRegressor(200, n_jobs=-1, random_state=seed),
        "XT": ExtraTreesRegressor(200, n_jobs=-1, random_state=seed),
    }

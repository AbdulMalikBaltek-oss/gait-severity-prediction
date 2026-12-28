"""Repeated subject-level cross-validation of the stride-window models."""

from __future__ import annotations

import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.dummy import DummyRegressor
from sklearn.ensemble import ExtraTreesRegressor, RandomForestRegressor
from sklearn.linear_model import LinearRegression
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVR

from .data import SEVERITY_NAME, load_age, load_cohort
from .metrics import bootstrap_mae, regression_metrics
from .splits import make_folds
from .windows import make_windows, summarise

AGE = "Age only"
COMBINED = "Average of all models"


def summary_models(seed: int) -> dict:
    return {
        "Median": DummyRegressor(strategy="median"),
        "Gait summary + SVR": make_pipeline(StandardScaler(), SVR(C=10)),
        "Gait summary + RF": RandomForestRegressor(
            300, min_samples_leaf=5, max_features=0.33, n_jobs=-1, random_state=seed
        ),
        "Gait summary + XT": ExtraTreesRegressor(
            300, min_samples_leaf=5, max_features=0.33, n_jobs=-1, random_state=seed
        ),
    }


def run_windows(data_dir, cohort: str, config: dict, out_dir, run_folds=None, cnn=True, resnet=True):
    data = load_cohort(data_dir, cohort, config["hd_control"])
    windows, labels = make_windows(data, config["window"], config["step"])
    summary = summarise(windows)
    age = labels["subject"].map(load_age(data_dir)).to_numpy(np.float32).reshape(-1, 1)
    y = labels["severity"].to_numpy(np.float32)
    map_name = f"Gait map + ResNet{config['arch'].removeprefix('resnet')}"
    print(f"{cohort.upper()}: {len(windows)} windows, {labels['subject'].nunique()} people")

    predictions = []
    for repeat in range(config["repeats"]):
        seed = config["seed"] + repeat
        folds = make_folds(labels, "subject", config["folds"], seed)
        for fold, (train, val, test) in enumerate(folds):
            if run_folds is not None and fold >= run_folds:
                break
            print(f"  repeat {repeat + 1}, fold {fold + 1}", flush=True)
            results = {
                name: model.fit(summary[train], y[train]).predict(summary[test])
                for name, model in summary_models(seed).items()
            }
            # Controls are younger than patients, so check what age alone would achieve.
            results[AGE] = LinearRegression().fit(age[train], y[train]).predict(age[test])
            if cnn:
                from .window_models import WindowNet

                networks = {"1D CNN": "cnn"} | ({map_name: "map"} if resnet else {})
                for name, kind in networks.items():
                    net = WindowNet(kind, config, seed)
                    net.fit(windows[train], y[train], windows[val], y[val])
                    results[name] = net.predict(windows[test])
            members = [value for name, value in results.items() if name not in {"Median", AGE}]
            results[COMBINED] = np.mean(members, axis=0)
            for name, y_pred in results.items():
                predictions.append(pd.DataFrame({
                    "model": name, "repeat": repeat + 1, "fold": fold + 1,
                    "subject": labels["subject"].to_numpy()[test],
                    "y_true": y[test], "y_pred": y_pred,
                }))

    table = pd.concat(predictions, ignore_index=True)
    # One prediction per person and repeat, scored within each repeat, then averaged.
    people = table.groupby(["model", "repeat", "subject"], sort=False)[["y_true", "y_pred"]].mean()
    report = {
        "cohort": cohort, "target": SEVERITY_NAME[cohort], "windows": len(windows),
        "people": int(labels["subject"].nunique()), "folds_run": int(table["fold"].nunique()),
        "config": config, "person_level": {}, "patients_only": {},
    }
    for name, part in people.groupby(level="model", sort=False):
        scores = pd.DataFrame([
            regression_metrics(p["y_true"], p["y_pred"])
            for _, p in part.groupby(level="repeat")
        ]).mean()
        error = (part["y_pred"] - part["y_true"]).abs().groupby(level="subject").mean()
        report["person_level"][name] = {**scores.to_dict(), "MAE_95CI": bootstrap_mae(error)}
        patients = part[~part.index.get_level_values("subject").str.startswith("control")]
        report["patients_only"][name] = pd.DataFrame([
            regression_metrics(p["y_true"], p["y_pred"])
            for _, p in patients.groupby(level="repeat")
        ]).mean().to_dict()

    out = Path(out_dir) / "windows"
    out.mkdir(parents=True, exist_ok=True)
    (out / f"{cohort}.json").write_text(json.dumps(report, indent=2))
    people.reset_index().to_csv(out / f"{cohort}_predictions.csv", index=False, float_format="%.4f")
    return report


def plot_people(results_dir) -> None:
    """Draw predicted against true severity, one point per person, for every disease."""
    folder = Path(results_dir) / "windows"
    paths = [p for c in ("als", "hd", "pd") if (p := folder / f"{c}_predictions.csv").exists()]
    if not paths:
        return
    title = {"als": "ALS", "hd": "Huntington's disease", "pd": "Parkinson's disease"}
    ink, muted = "#191919", "#666666"
    fig, axes = plt.subplots(
        1, len(paths), figsize=(4 * len(paths), 5), squeeze=False, constrained_layout=True
    )
    for axis, path in zip(axes[0], paths, strict=True):
        cohort = path.stem.removesuffix("_predictions")
        table = pd.read_csv(path)
        table = table[table["model"] == COMBINED]
        people = table.groupby("subject")[["y_true", "y_pred"]].mean()
        control = people.index.str.startswith("control")
        low = min(0, people.to_numpy().min())
        high = people.to_numpy().max() * 1.06
        axis.plot([low, high], [low, high], color="#b5b5b5", linewidth=1, zorder=1)
        for mask, colour, marker, label in (
            (~control, "#257de0", "o", "Patients"), (control, "#f47230", "^", "Healthy controls")
        ):
            axis.scatter(people["y_true"][mask], people["y_pred"][mask], s=52, color=colour,
                         marker=marker, edgecolor="white", linewidth=1, label=label, zorder=2)
        axis.set(xlim=(low - 0.03 * high, high), ylim=(low - 0.03 * high, high), aspect="equal")
        axis.set_title(title[cohort], color=ink, fontsize=12, loc="left")
        target = SEVERITY_NAME[cohort]
        axis.set_xlabel(f"True {target}", color=muted)
        axis.set_ylabel("Predicted", color=muted)
        axis.tick_params(colors=muted, length=0)
        axis.grid(color="#ececec", linewidth=0.8)
        axis.set_axisbelow(True)
        axis.spines[:].set_visible(False)
    handles, names = axes[0][0].get_legend_handles_labels()
    fig.legend(handles, names, loc="outside lower center", ncols=2, frameon=False, labelcolor=ink)
    fig.savefig(folder / "predictions.png", dpi=160, bbox_inches="tight", pad_inches=0.15)
    plt.close(fig)

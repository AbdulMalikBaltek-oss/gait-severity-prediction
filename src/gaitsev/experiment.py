"""Run one experiment: cross-validate every model on one disease group."""

from __future__ import annotations

import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from .baselines import make_baselines
from .data import FEATURES, SEVERITY_NAME, load_cohort
from .metrics import regression_metrics, subject_metrics
from .qr import encode_all
from .resample import oversample
from .splits import make_folds

ORDER = ["Median", "KNN", "MLP", "RF", "XT", "QR + ResNet18", "QR + ResNet50"]


def run(data_dir, cohort: str, config: dict, out_dir, run_folds=None, cnn: bool = True) -> dict:
    data = load_cohort(data_dir, cohort, config["hd_control"])
    x = data[FEATURES].to_numpy(np.float32)
    y = data["severity"].to_numpy(np.float32)
    images = encode_all(x) if cnn else None
    cnn_name = f"QR + ResNet{config['arch'].removeprefix('resnet')}"
    print(f"{cohort.upper()}: {len(data)} strides, {data['subject'].nunique()} people, "
          f"{config['split']} split")

    predictions, history, done = [], [], 0
    folds = make_folds(data, config["split"], config["folds"], config["seed"])
    for fold, (train, val, test) in enumerate(folds):
        if run_folds is not None and fold >= run_folds:
            break
        done += 1
        print(f"  fold {fold + 1}")
        x_fit, y_fit = oversample(x[train], y[train], config["oversample"], config["seed"])
        results = {}
        for name, model in make_baselines(config["seed"]).items():
            results[name] = model.fit(x_fit, y_fit).predict(x[test])
        if cnn:
            from .model import SeverityNet

            # SMOTE returns the original rows first, so only the new rows need encoding.
            extra = x_fit[len(train):]
            qr_fit = images[train]
            if len(extra):
                qr_fit = np.concatenate([qr_fit, encode_all(extra)])
            net = SeverityNet(config).fit(qr_fit, y_fit, images[val], y[val])
            results[cnn_name] = net.predict(images[test])
            history += [{"fold": fold + 1, **row} for row in net.history]
        for name, y_pred in results.items():
            predictions.append(pd.DataFrame({
                "model": name, "fold": fold + 1, "subject": data["subject"].to_numpy()[test],
                "y_true": y[test], "y_pred": y_pred,
            }))

    table = pd.concat(predictions, ignore_index=True)
    report = {
        "cohort": cohort, "target": SEVERITY_NAME[cohort], "strides": len(data),
        "people": int(data["subject"].nunique()), "folds_run": done, "config": config,
        "stride_level": {}, "subject_level": {},
    }
    for name in [n for n in ORDER if n in set(table["model"])]:
        part = table[table["model"] == name]
        report["stride_level"][name] = regression_metrics(part["y_true"], part["y_pred"])
        report["subject_level"][name] = subject_metrics(part)

    out = Path(out_dir) / config["split"]
    out.mkdir(parents=True, exist_ok=True)
    (out / f"{cohort}.json").write_text(json.dumps(report, indent=2))
    table.to_csv(out / f"{cohort}_predictions.csv", index=False, float_format="%.4f")
    if history:
        _plot(pd.DataFrame(history), table[table["model"] == cnn_name], report, out / f"{cohort}.png")
    return report


def _plot(history: pd.DataFrame, predictions: pd.DataFrame, report: dict, path: Path) -> None:
    fig, (left, right) = plt.subplots(1, 2, figsize=(10, 4), constrained_layout=True)
    curve = history.groupby("epoch")[["train_mae", "val_mae"]].mean()
    left.plot(curve.index, curve["train_mae"], color="#2a6fbb", label="Training")
    left.plot(curve.index, curve["val_mae"], color="#d9662b", label="Validation")
    left.set(xlabel="Epoch", ylabel="MAE", title="Learning curve (mean over folds)")
    left.legend(frameon=False)
    people = predictions.groupby("subject")[["y_true", "y_pred"]].mean()
    right.scatter(people["y_true"], people["y_pred"], color="#2a6fbb", alpha=0.7)
    low, high = people.min().min(), people.max().max()
    right.plot([low, high], [low, high], color="#888888", linestyle="--", linewidth=1)
    right.set(xlabel=f"True {report['target']}", ylabel="Predicted",
              title="Test predictions, averaged per person")
    for axis in (left, right):
        axis.spines[["top", "right"]].set_visible(False)
    fig.suptitle(f"{report['cohort'].upper()} and control, {report['config']['split']} split")
    fig.savefig(path, dpi=150)
    plt.close(fig)

"""Turn each person's walk into windows of consecutive strides."""

from __future__ import annotations

import numpy as np
import pandas as pd

from .data import FEATURES

LEFT = [i for i, name in enumerate(FEATURES) if name.startswith("left")]
RIGHT = [i for i, name in enumerate(FEATURES) if name.startswith("right")]


def clean(walk: np.ndarray, limit: float = 5.0) -> np.ndarray:
    """Clip strides far from the person's own median, such as turns at the end of the hallway."""
    centre = np.median(walk, axis=0)
    spread = 1.4826 * np.median(np.abs(walk - centre), axis=0) + 1e-6
    return np.clip(walk, centre - limit * spread, centre + limit * spread)


def make_windows(data: pd.DataFrame, length: int, step: int) -> tuple[np.ndarray, pd.DataFrame]:
    """Return windows of shape (n, features, length) and one row of labels per window."""
    windows, labels = [], []
    for subject, walk in data.groupby("subject", sort=False):
        values = clean(walk[FEATURES].to_numpy(np.float32))
        if len(values) < length:
            raise ValueError(f"{subject} has {len(values)} strides, fewer than {length}")
        for start in range(0, len(values) - length + 1, step):
            windows.append(values[start : start + length].T)
            labels.append((subject, bool(walk["is_control"].iloc[0]), walk["severity"].iloc[0]))
    return np.stack(windows), pd.DataFrame(labels, columns=["subject", "is_control", "severity"])


def summarise(windows: np.ndarray) -> np.ndarray:
    """Level, variability, stride-to-stride change and left-right asymmetry per window."""
    mean, std = windows.mean(2), windows.std(2)
    change = np.abs(np.diff(windows, axis=2)).mean(2)
    asymmetry = np.abs(windows[:, LEFT] - windows[:, RIGHT]).mean(2)
    variation = std / np.maximum(np.abs(mean), 1e-6)
    return np.concatenate([mean, std, variation, change, asymmetry], axis=1)


def swap_sides(windows):
    """Mirror a walk by exchanging the left and right measurements."""
    order = list(range(len(FEATURES)))
    for left, right in zip(LEFT, RIGHT, strict=True):
        order[left], order[right] = right, left
    return windows[:, order]

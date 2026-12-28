"""Oversampling of rare severity levels, applied to training rows only."""

from __future__ import annotations

import numpy as np
from imblearn.over_sampling import BorderlineSMOTE


def oversample(x: np.ndarray, y: np.ndarray, method: str, seed: int = 42):
    """Raise severity levels of below-average size to the average with Borderline-SMOTE.

    Each level is treated as a class. Matching the average rather than the largest level keeps
    the training set under twice its size; the controls outnumber any single severity level by
    far, so full balancing would leave mostly synthetic rows.
    """
    if method == "none":
        return x, y
    if method != "borderline":
        raise ValueError(f"Unknown oversampling method: {method}")
    levels, classes = np.unique(y, return_inverse=True)
    counts = np.bincount(classes)
    smallest, average = counts.min(), int(counts.mean())
    if len(levels) < 2 or smallest < 3:
        return x, y
    target = {level: average for level, count in enumerate(counts) if count < average}
    neighbours = int(min(5, smallest - 1))
    sampler = BorderlineSMOTE(
        sampling_strategy=target, random_state=seed, k_neighbors=neighbours
    )
    x_new, classes_new = sampler.fit_resample(x, classes)
    return x_new.astype(x.dtype), levels[classes_new].astype(y.dtype)

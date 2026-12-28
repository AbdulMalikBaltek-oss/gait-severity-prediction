"""Cross-validation splits at stride level or at subject level."""

from __future__ import annotations

from collections.abc import Iterator

import numpy as np
import pandas as pd
from sklearn.model_selection import KFold, StratifiedGroupKFold


def make_folds(
    data: pd.DataFrame, split: str, folds: int = 5, seed: int = 42
) -> Iterator[tuple[np.ndarray, np.ndarray, np.ndarray]]:
    """Yield (train, validation, test) row indices. Five folds give a 60/20/20 split."""
    if folds < 3:
        raise ValueError("At least 3 folds are needed for train, validation and test")
    if split == "stride":
        parts = [t for _, t in KFold(folds, shuffle=True, random_state=seed).split(data)]
    elif split == "subject":
        splitter = StratifiedGroupKFold(folds, shuffle=True, random_state=seed)
        parts = [t for _, t in splitter.split(data, data["is_control"], groups=data["subject"])]
    else:
        raise ValueError(f"Unknown split: {split}")
    for i in range(folds):
        j = (i + 1) % folds
        train = np.concatenate([p for k, p in enumerate(parts) if k not in (i, j)])
        yield train, parts[j], parts[i]

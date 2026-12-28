"""Write made-up files in the dataset's layout, for tests and quick demos only.

The numbers are random. Scores from this data say nothing about gait or disease.
"""

from __future__ import annotations

from pathlib import Path

import numpy as np


def write_synthetic(folder, people: int = 6, strides: int = 48, seed: int = 0) -> Path:
    folder = Path(folder)
    folder.mkdir(parents=True, exist_ok=True)
    rng = np.random.default_rng(seed)
    records = []
    description = ["\tGROUP\tAGE(YRS)\tSeverity"]
    ranges = {"als": (1, 54), "control": (0, 0), "hunt": (1, 12), "park": (1, 4)}
    for group, (low, high) in ranges.items():
        for i in range(1, people + 1):
            record = f"{group}{i}"
            level = int(rng.integers(low, high + 1))
            effect = 0.0 if group == "control" else 0.1 + 0.3 * level / high
            stride = 1.1 + effect + rng.normal(0, 0.03, (strides, 2))
            swing_pct = 36 - 20 * effect + rng.normal(0, 1, (strides, 2))
            swing = stride * swing_pct / 100
            support_pct = 100 - swing_pct.sum(1)
            table = np.column_stack([
                np.cumsum(stride[:, 0]), stride, swing, swing_pct, stride - swing,
                100 - swing_pct, stride[:, 0] * support_pct / 100, support_pct,
            ])
            np.savetxt(folder / f"{record}.ts", table, fmt="%.4f", delimiter="\t")
            records.append(record)
            description.append(f"{record}\t{group}\t{rng.integers(40, 80)}\t{level}")
    # The real file breaks one entry over two lines, so the made-up file does too.
    description[-1] = "\n\t".join(description[-1].rsplit("\t", 1))
    (folder / "RECORDS").write_text("\n".join(records) + "\n")
    (folder / "subject-description.txt").write_text("\n".join(description) + "\n")
    return folder

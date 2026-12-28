"""Download, parse and assemble the PhysioNet gaitndd dataset."""

from __future__ import annotations

import hashlib
import re
import urllib.request
from pathlib import Path

import pandas as pd

BASE_URL = "https://physionet.org/files/gaitndd/1.0.0"

COLUMNS = [
    "elapsed_time",
    "left_stride", "right_stride",
    "left_swing", "right_swing",
    "left_swing_pct", "right_swing_pct",
    "left_stance", "right_stance",
    "left_stance_pct", "right_stance_pct",
    "double_support", "double_support_pct",
]
# Elapsed time says when a stride happened, not how the person walks.
FEATURES = COLUMNS[1:]

COHORTS = {"als": "als", "hd": "hunt", "pd": "park"}
SEVERITY_NAME = {
    "als": "months since diagnosis",
    "hd": "UHDRS total functional capacity",
    "pd": "Hoehn and Yahr stage",
}
TFC_NORMAL = 13.0
_RECORD = re.compile(r"^(als|hunt|park|control)\d+$")


def _get(name: str) -> bytes:
    request = urllib.request.Request(f"{BASE_URL}/{name}", headers={"User-Agent": "gaitsev/1.0"})
    with urllib.request.urlopen(request, timeout=60) as response:
        return response.read()


def download(folder: str | Path) -> Path:
    """Fetch the stride files and severity table, checking each against its SHA-256."""
    folder = Path(folder)
    folder.mkdir(parents=True, exist_ok=True)
    checksums = {}
    for line in _get("SHA256SUMS.txt").decode().splitlines():
        if line.strip():
            digest, name = line.split(maxsplit=1)
            checksums[name.strip().lstrip("*")] = digest

    def fetch(name: str) -> bytes:
        target = folder / name
        content = target.read_bytes() if target.exists() else _get(name)
        expected = checksums.get(name)
        if expected and hashlib.sha256(content).hexdigest() != expected:
            raise ValueError(f"Checksum mismatch for {name}; delete it and download again")
        target.write_bytes(content)
        return content

    records = fetch("RECORDS").decode().split()
    fetch("subject-description.txt")
    for record in records:
        fetch(f"{record}.ts")
    return folder


def _load_entries(folder: str | Path) -> dict[str, list[str]]:
    """Read the fields that follow each subject's name: group, age, ..., severity.

    The file is read as one stream of fields because the entry for hunt20 runs over two lines.
    """
    entries: dict[str, list[str]] = {}
    record = None
    text = (Path(folder) / "subject-description.txt").read_text(errors="replace")
    for field in text.split():
        if _RECORD.match(field):
            record = field
            entries[record] = []
        elif record is not None:
            entries[record].append(field)
    if not entries:
        raise ValueError("No subjects found in subject-description.txt")
    return entries


def load_age(folder: str | Path) -> dict[str, float]:
    """Read each subject's age in years."""
    return {record: float(fields[1]) for record, fields in _load_entries(folder).items()}


def load_severity(folder: str | Path) -> dict[str, float]:
    """Read one severity value per subject; it is the last field of each entry."""
    severity = {}
    for record, fields in _load_entries(folder).items():
        try:
            severity[record] = float(fields[-1])
        except (IndexError, ValueError):
            raise ValueError(f"No numeric severity for {record}: {fields}") from None
    return severity


def load_cohort(folder: str | Path, cohort: str, hd_control: str = "clinical") -> pd.DataFrame:
    """Return one row per stride for a disease group plus the healthy controls.

    The dataset stores 0 as a placeholder severity for controls. That suits ALS months and
    Hoehn and Yahr stages, but on the TFC scale 0 is the most severe score and 13 is normal.
    ``hd_control="clinical"`` gives Huntington controls 13; ``"placeholder"`` keeps the 0.
    """
    if hd_control not in {"clinical", "placeholder"}:
        raise ValueError(f"Unknown hd_control: {hd_control}")
    folder = Path(folder)
    severity = load_severity(folder)
    frames = []
    for record in (folder / "RECORDS").read_text().split():
        is_control = record.startswith("control")
        if not is_control and not record.startswith(COHORTS[cohort]):
            continue
        frame = pd.read_csv(folder / f"{record}.ts", sep=r"\s+", header=None, names=COLUMNS)
        frame["subject"] = record
        frame["is_control"] = is_control
        if is_control and cohort == "hd" and hd_control == "clinical":
            frame["severity"] = TFC_NORMAL
        else:
            frame["severity"] = severity[record]
        frames.append(frame)
    data = pd.concat(frames, ignore_index=True)
    return data.dropna(subset=FEATURES).reset_index(drop=True)

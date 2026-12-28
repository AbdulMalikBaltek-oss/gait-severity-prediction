"""Collect the result files into Markdown tables and place them in the README."""

from __future__ import annotations

import json
import math
from pathlib import Path

START, END = "<!-- results:start -->", "<!-- results:end -->"
SPLITS = {
    "stride": "Single strides, random stride split (thesis protocol)",
    "subject": "Single strides, subject split (people the model has never seen)",
}


def build_tables(results_dir) -> str:
    lines = _window_tables(Path(results_dir) / "windows")
    for split, title in SPLITS.items():
        reports = [Path(results_dir) / split / f"{c}.json" for c in ("als", "hd", "pd")]
        reports = [json.loads(p.read_text()) for p in reports if p.exists()]
        if not reports:
            continue
        lines += ["<details>", f"<summary>{title}</summary>", ""]
        for r in reports:
            total = r["config"]["folds"]
            summary = (
                f"**{r['cohort'].upper()} and control**: {r['target']}, {r['strides']} strides, "
                f"{r['people']} people, {r['folds_run']} of {total} folds"
            )
            lines += [
                summary, "",
                "| Model | MAE | R | R² | MSE | RMSE | MAE per person |",
                "|---|---|---|---|---|---|---|",
            ]
            for name, m in r["stride_level"].items():
                cells = [m[k] for k in ("MAE", "R", "R2", "MSE", "RMSE")]
                cells.append(r["subject_level"][name]["MAE"])
                text = " | ".join("n/a" if math.isnan(v) else f"{v:.2f}" for v in cells)
                lines.append(f"| {name} | {text} |")
            lines.append("")
        lines += ["</details>", ""]
    return "\n".join(lines).strip()


def _window_tables(folder: Path) -> list[str]:
    lines = []
    for path in (folder / f"{c}.json" for c in ("als", "hd", "pd")):
        if not path.exists():
            continue
        r = json.loads(path.read_text())
        if not lines:
            lines += ["### Stride windows (unseen people, one score per person)", ""]
        summary = (
            f"**{r['cohort'].upper()} and control**: {r['target']}, {r['people']} people, "
            f"{r['folds_run']} of {r['config']['folds']} folds, {r['config']['repeats']} repeats"
        )
        lines += [
            summary, "",
            "| Model | MAE (95% interval) | R | R² | RMSE | Patients only: MAE | Patients only: R |",
            "|---|---|---|---|---|---|---|",
        ]
        for name, m in r["person_level"].items():
            low, high = m["MAE_95CI"]
            patients = r["patients_only"][name]
            values = [m["R"], m["R2"], m["RMSE"], patients["MAE"], patients["R"]]
            rest = " | ".join("n/a" if math.isnan(v) else f"{v:.2f}" for v in values)
            lines.append(f"| {name} | {m['MAE']:.2f} ({low:.2f} to {high:.2f}) | {rest} |")
        lines.append("")
    return lines


def update_readme(readme, results_dir) -> None:
    readme = Path(readme)
    text, tables = readme.read_text(encoding="utf-8"), build_tables(results_dir)
    if not tables:
        raise SystemExit(f"No results found in {results_dir}")
    head, rest = text.split(START)
    tail = rest.split(END)[1]
    readme.write_text(f"{head}{START}\n{tables}\n{END}{tail}", encoding="utf-8")

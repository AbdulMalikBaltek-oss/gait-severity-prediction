"""Command line interface."""

from __future__ import annotations

import argparse
from pathlib import Path

import yaml

from .data import COHORTS, download


def main(argv=None) -> None:
    parser = argparse.ArgumentParser(prog="gaitsev", description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)

    fetch = commands.add_parser("download", help="download the PhysioNet dataset")
    fetch.add_argument("--data", default="data")

    train = commands.add_parser("run", help="train and evaluate")
    train.add_argument("--config", required=True)
    train.add_argument("--data", default="data")
    train.add_argument("--out", default="results")
    train.add_argument("--cohort", choices=[*COHORTS, "all"], default="all")
    train.add_argument("--arch", choices=["resnet18", "resnet50"])
    train.add_argument("--epochs", type=int)
    train.add_argument("--image-size", type=int)
    train.add_argument("--run-folds", type=int, help="run only the first N folds")
    train.add_argument("--no-cnn", action="store_true", help="classical models only")
    train.add_argument(
        "--no-resnet", action="store_true", help="windows only: train the 1D CNN but no ResNet"
    )
    train.add_argument("--no-pretrained", action="store_true")

    report = commands.add_parser("report", help="write the results tables into the README")
    report.add_argument("--results", default="results")
    report.add_argument("--readme", default="README.md")

    demo = commands.add_parser("demo", help="write made-up data for a quick test run")
    demo.add_argument("--data", default="demo/data")

    args = parser.parse_args(argv)
    if args.command == "download":
        print(f"Dataset ready in {download(args.data)}")
    elif args.command == "demo":
        from .synthetic import write_synthetic

        print(f"Made-up data written to {write_synthetic(args.data)}; scores on it mean nothing")
    elif args.command == "report":
        from .report import update_readme
        from .window_experiment import plot_people

        plot_people(args.results)
        update_readme(args.readme, args.results)
    else:
        config = yaml.safe_load(Path(args.config).read_text())
        for key in ("arch", "epochs", "image_size"):
            if getattr(args, key) is not None:
                config[key] = getattr(args, key)
        if args.no_pretrained:
            config["pretrained"] = False
        if config.get("input") == "window":
            from functools import partial

            from .window_experiment import run_windows

            run = partial(run_windows, resnet=not args.no_resnet)
        else:
            from .experiment import run
        for cohort in COHORTS if args.cohort == "all" else [args.cohort]:
            run(args.data, cohort, config, args.out, args.run_folds, cnn=not args.no_cnn)


if __name__ == "__main__":
    main()

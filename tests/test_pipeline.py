import json

import numpy as np
import pytest
import torch

from gaitsev.cli import main
from gaitsev.data import FEATURES, load_cohort, load_severity
from gaitsev.metrics import regression_metrics
from gaitsev.model import build_model, to_input
from gaitsev.qr import SIDE, encode, payload
from gaitsev.report import END, START, update_readme
from gaitsev.resample import oversample
from gaitsev.splits import make_folds
from gaitsev.synthetic import write_synthetic
from gaitsev.window_experiment import plot_people
from gaitsev.windows import make_windows, summarise, swap_sides


@pytest.fixture(scope="module")
def folder(tmp_path_factory):
    return write_synthetic(tmp_path_factory.mktemp("data"))


def test_cohort_holds_one_disease_and_controls(folder):
    data = load_cohort(folder, "als")
    assert set(data["subject"].str.replace(r"\d", "", regex=True)) == {"als", "control"}
    assert len(FEATURES) == 12
    assert data.loc[data["is_control"], "severity"].eq(0).all()


def test_severity_entry_split_over_two_lines_is_read(folder):
    text = (folder / "subject-description.txt").read_text()
    assert "\n\t" in text
    assert len(load_severity(folder)) == 24


def test_huntington_controls_are_coded_as_healthy(folder):
    clinical = load_cohort(folder, "hd")
    raw = load_cohort(folder, "hd", hd_control="placeholder")
    assert clinical.loc[clinical["is_control"], "severity"].eq(13).all()
    assert raw.loc[raw["is_control"], "severity"].eq(0).all()


def test_folds_cover_every_row_once(folder):
    data = load_cohort(folder, "pd")
    for split in ("stride", "subject"):
        tested = []
        for train, val, test in make_folds(data, split):
            assert sorted(np.concatenate([train, val, test])) == list(range(len(data)))
            tested.extend(test)
        assert sorted(tested) == list(range(len(data)))


def test_subject_split_never_shares_a_person(folder):
    data = load_cohort(folder, "pd")
    for parts in make_folds(data, "subject"):
        train, val, test = (set(data["subject"].iloc[p]) for p in parts)
        assert not (train & val or train & test or val & test)


def test_qr_is_readable_and_has_fixed_size():
    cv2 = pytest.importorskip("cv2")
    row = np.array([1.2, 1.21, 0.4, 0.41, 33.3, 34.1, 0.8, 0.8, 66.7, 65.9, 0.4, 32.6])
    image = encode(row)
    assert image.shape == (SIDE, SIDE)
    text, *_ = cv2.QRCodeDetector().detectAndDecode(np.kron(image, np.ones((8, 8), np.uint8)))
    assert text == payload(row)


def test_oversampling_keeps_original_rows_first():
    rng = np.random.default_rng(0)
    x = rng.normal(size=(120, 3)).astype(np.float32)
    y = np.array([0.0] * 90 + [2.5] * 30, np.float32)
    x_new, y_new = oversample(x, y, "borderline")
    assert np.array_equal(x_new[:120], x) and np.array_equal(y_new[:120], y)
    assert (y_new == 2.5).sum() == 60


def test_metrics():
    perfect = regression_metrics([1, 2, 3], [1, 2, 3])
    assert perfect["MAE"] == 0 and perfect["R2"] == 1
    # Perfectly correlated but offset: R is 1 while R2 is penalised.
    offset = regression_metrics([1, 2, 3], [2, 3, 4])
    assert offset["R"] == pytest.approx(1) and offset["R2"] == pytest.approx(-0.5)


@pytest.mark.parametrize("arch", ["resnet18", "resnet50"])
def test_model_returns_one_value_per_image(arch):
    modules = torch.zeros(2, SIDE, SIDE, dtype=torch.uint8)
    out = build_model(arch, pretrained=False)(to_input(modules, 64, augment=True))
    assert out.shape == (2, 1)


def test_windows_belong_to_one_person_and_mirror_back(folder):
    data = load_cohort(folder, "als")
    windows, labels = make_windows(data, 32, 8)
    assert windows.shape == (12 * 3, 12, 32) and len(labels) == 36
    assert summarise(windows).shape == (36, 12 * 4 + 5)
    assert not np.array_equal(swap_sides(windows), windows)
    assert np.array_equal(swap_sides(swap_sides(windows)), windows)


def test_window_run(folder, tmp_path):
    main(["run", "--config", "configs/windows.yaml", "--data", str(folder), "--out",
          str(tmp_path), "--cohort", "als", "--epochs", "1", "--image-size", "64",
          "--run-folds", "1", "--no-pretrained"])
    report = json.loads((tmp_path / "windows" / "als.json").read_text())
    assert {"Age only", "1D CNN", "Gait map + ResNet18"} <= set(report["person_level"])
    low, high = report["person_level"]["Median"]["MAE_95CI"]
    assert low <= high
    readme = tmp_path / "README.md"
    readme.write_text(f"{START}\n{END}")
    update_readme(readme, tmp_path)
    assert "Stride windows" in readme.read_text()
    plot_people(tmp_path)
    assert (tmp_path / "windows" / "predictions.png").exists()


def test_full_run_and_report(folder, tmp_path):
    main(["run", "--config", "configs/subject_split.yaml", "--data", str(folder),
          "--out", str(tmp_path), "--cohort", "pd", "--arch", "resnet18", "--epochs", "1",
          "--image-size", "64", "--run-folds", "1", "--no-pretrained"])
    report = json.loads((tmp_path / "subject" / "pd.json").read_text())
    assert set(report["stride_level"]) == {"Median", "KNN", "MLP", "RF", "XT", "QR + ResNet18"}
    assert (tmp_path / "subject" / "pd.png").exists()
    readme = tmp_path / "README.md"
    readme.write_text(f"top\n{START}\nSTALE\n{END}\nbottom\n")
    update_readme(readme, tmp_path)
    text = readme.read_text()
    assert "QR + ResNet18" in text and "STALE" not in text and text.endswith("bottom\n")

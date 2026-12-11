import csv
import json

import pytest

from campkit.paths import CLASSES, Workspace
from campkit.photos import add_photos
from campkit.train import train
from conftest import make_image
from test_dataset import five_class_team

TINY = dict(weights=None, size=96, alpha=0.35, epochs=1)


def test_train_writes_model_report_predictions_and_chart(tmp_path):
    ws = five_class_team(tmp_path)
    r = train(ws, **TINY)
    out = ws.results_dir
    for name in ("model.keras", "train_report.json", "test_predictions.csv", "confusion.png", "history.csv"):
        assert (out / name).is_file(), name
    rep = json.loads((out / "train_report.json").read_text())
    assert rep["classes"] == list(CLASSES) and rep["split"] == "figure"
    assert len(rep["confusion"]) == 5 and all(len(row) == 5 for row in rep["confusion"])
    assert sum(map(sum, rep["confusion"])) == r.n_test == rep["n_test"]
    assert 0.0 <= r.accuracy <= 1.0
    with (out / "test_predictions.csv").open() as f:
        rows = list(csv.DictReader(f))
    assert len(rows) == r.n_test
    assert set(rows[0]) == {"photo", "true", "predicted", "confidence", *(f"p_{c}" for c in CLASSES)}


def test_by_photo_writes_to_its_own_folder_and_keeps_the_real_model(tmp_path):
    ws = five_class_team(tmp_path)
    train(ws, **TINY)
    before = (ws.results_dir / "model.keras").stat().st_mtime_ns
    train(ws, by_photo=True, **TINY)
    assert (ws.results_dir / "by_photo" / "train_report.json").is_file()
    assert json.loads((ws.results_dir / "by_photo" / "train_report.json").read_text())["split"] == "photo"
    assert (ws.results_dir / "model.keras").stat().st_mtime_ns == before


def test_train_refuses_when_check_has_problems(tmp_path):
    ws = Workspace(tmp_path / "work")
    add_photos(ws, [make_image(tmp_path / "in" / "a.jpg")], "F001", "droids", "red")
    with pytest.raises(ValueError, match="camp check"):
        train(ws, **TINY)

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


def three_figure_team(tmp_path):
    ws = Workspace(tmp_path / "work")
    for i, cls in enumerate(CLASSES):
        for f in (1, 2, 3):
            add_photos(ws, [make_image(tmp_path / "in" / f"{cls}{f}.jpg")], f"G{i}{f}", cls, "red")
    return ws


def _report(ws):
    return json.loads((ws.results_dir / "train_report.json").read_text())


def test_confusion_rows_are_true_labels_and_columns_are_predictions():
    from campkit.train import _confusion
    m = _confusion([0, 0, 1, 4], [0, 1, 1, 2])
    assert m[0] == [1, 1, 0, 0, 0]
    assert m[1] == [0, 1, 0, 0, 0]
    assert m[4] == [0, 0, 1, 0, 0]
    assert m[2] == [0, 0, 0, 0, 0] and m[3] == [0, 0, 0, 0, 0]


def test_per_class_is_none_for_a_class_with_no_test_photos():
    import numpy as np
    from campkit.train import _per_class
    got = _per_class(np.array([0, 0, 1]), np.array([0, 1, 1]))
    assert got[CLASSES[0]] == 0.5 and got[CLASSES[1]] == 1.0
    assert all(got[c] is None for c in CLASSES[2:])


def test_report_accuracy_matches_the_confusion_matrix(tmp_path):
    ws = five_class_team(tmp_path)
    r = train(ws, **TINY)
    rep = _report(ws)
    trace = sum(rep["confusion"][i][i] for i in range(5))
    assert rep["accuracy"] == pytest.approx(trace / rep["n_test"])
    assert r.accuracy == pytest.approx(trace / r.n_test)


def test_csv_prediction_and_confidence_match_the_probabilities(tmp_path):
    ws = five_class_team(tmp_path)
    train(ws, **TINY)
    with (ws.results_dir / "test_predictions.csv").open() as f:
        rows = list(csv.DictReader(f))
    assert rows
    for row in rows:
        probs = [float(row[f"p_{c}"]) for c in CLASSES]
        best = max(probs)
        assert float(row["confidence"]) == pytest.approx(best, abs=1e-4)
        assert probs[CLASSES.index(row["predicted"])] == pytest.approx(best, abs=1e-4)


def test_history_csv_has_every_key_training_produced(tmp_path):
    ws = three_figure_team(tmp_path)
    train(ws, **TINY)
    with (ws.results_dir / "history.csv").open() as f:
        header = next(csv.reader(f))
    assert header[0] == "epoch"
    assert {"loss", "accuracy"} <= set(header)
    assert _report(ws)["early_stopping"] is True
    assert "val_loss" in header


def test_history_csv_has_no_validation_columns_without_validation(tmp_path):
    ws = five_class_team(tmp_path)
    train(ws, **TINY)
    with (ws.results_dir / "history.csv").open() as f:
        header = next(csv.reader(f))
    assert {"loss", "accuracy"} <= set(header) and "val_loss" not in header


def test_team_with_three_figures_per_class_stops_early_on_training_figures(tmp_path):
    ws = three_figure_team(tmp_path)
    train(ws, **TINY)
    rep = _report(ws)
    assert rep["early_stopping"] is True and rep["n_val"] > 0


def test_team_with_two_figures_per_class_trains_all_epochs(tmp_path):
    ws = five_class_team(tmp_path)
    train(ws, **TINY)
    rep = _report(ws)
    assert rep["early_stopping"] is False and rep["n_val"] == 0


def test_by_photo_uses_no_validation(tmp_path):
    ws = three_figure_team(tmp_path)
    train(ws, by_photo=True, **TINY)
    rep = json.loads((ws.results_dir / "by_photo" / "train_report.json").read_text())
    assert rep["early_stopping"] is False and rep["n_val"] == 0


def test_validation_photos_never_come_from_test_figures(tmp_path, monkeypatch):
    import campkit.train as T
    from campkit.dataset import load_arrays, read_split
    ws = three_figure_team(tmp_path)
    seen = {}
    real = T.load_train_val

    def spy(*a, **k):
        out = real(*a, **k)
        seen["val_photos"] = list(out[5])
        seen["train_photos"] = list(out[2])
        return out

    monkeypatch.setattr(T, "load_train_val", spy)
    train(ws, **TINY)
    _, _, test_photos = load_arrays(ws, "test", size=96)
    assert seen["val_photos"], "expected some validation photos"
    assert not set(seen["val_photos"]) & set(test_photos)
    assert not set(seen["val_photos"]) & set(seen["train_photos"])
    assert len(seen["val_photos"]) == _report(ws)["n_val"]
    by_fig = {r["photo"]: r["figure_id"] for r in read_split(ws)}
    assert not {by_fig[p] for p in seen["val_photos"]} & {by_fig[p] for p in seen["train_photos"]}

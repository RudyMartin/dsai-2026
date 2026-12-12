import csv
import json

import pytest

from campkit.paths import CLASSES, Workspace
from campkit.photos import add_photos
from campkit.train import train
from conftest import make_image
from test_dataset import five_class_team, five_figures_per_class_team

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


def test_csv_pairs_tally_to_the_confusion_matrix(tmp_path):
    ws = five_class_team(tmp_path)
    train(ws, **TINY)
    with (ws.results_dir / "test_predictions.csv").open() as f:
        rows = list(csv.DictReader(f))
    tally = [[0] * 5 for _ in CLASSES]
    for row in rows:
        tally[CLASSES.index(row["true"])][CLASSES.index(row["predicted"])] += 1
    assert tally == _report(ws)["confusion"]


def test_history_csv_has_every_key_training_produced(tmp_path):
    ws = five_figures_per_class_team(tmp_path)
    train(ws, **TINY)
    with (ws.results_dir / "history.csv").open() as f:
        header = next(csv.reader(f))
    assert header[0] == "epoch"
    assert {"loss", "accuracy"} <= set(header)
    assert _report(ws)["validation_used"] is True
    assert "val_loss" in header


def test_history_csv_has_no_validation_columns_without_validation(tmp_path):
    ws = five_class_team(tmp_path)
    train(ws, **TINY)
    with (ws.results_dir / "history.csv").open() as f:
        header = next(csv.reader(f))
    assert {"loss", "accuracy"} <= set(header) and "val_loss" not in header


def test_team_with_five_figures_per_class_uses_validation_from_training_figures(tmp_path):
    ws = five_figures_per_class_team(tmp_path)
    r = train(ws, **TINY)
    rep = _report(ws)
    assert rep["validation_used"] is True and rep["n_val"] > 0
    assert r.validation_used is True and r.n_val == rep["n_val"]
    assert 1 <= rep["epochs_run"] <= TINY["epochs"]


def test_team_with_two_figures_per_class_trains_all_epochs(tmp_path):
    ws = five_class_team(tmp_path)
    r = train(ws, **TINY)
    rep = _report(ws)
    assert rep["validation_used"] is False and rep["n_val"] == 0
    assert rep["epochs_run"] == r.epochs_run == TINY["epochs"]


def test_by_photo_uses_no_validation(tmp_path):
    ws = five_figures_per_class_team(tmp_path)
    r = train(ws, by_photo=True, **TINY)
    rep = json.loads((ws.results_dir / "by_photo" / "train_report.json").read_text())
    assert rep["validation_used"] is False and rep["n_val"] == 0
    assert rep["epochs_run"] == r.epochs_run == TINY["epochs"]


def test_fit_sees_only_training_and_validation_photos_and_test_loads_after_fit(tmp_path, monkeypatch):
    import keras
    import campkit.train as T
    ws = five_figures_per_class_team(tmp_path)
    events, fit_calls, loaded = [], [], {}
    real_tv, real_arrays, real_fit = T.load_train_val, T.load_arrays, keras.Model.fit

    def spy_tv(*a, **k):
        out = real_tv(*a, **k)
        loaded["train_photos"], loaded["val_photos"] = list(out[2]), list(out[5])
        events.append("load_train_val")
        return out

    def spy_arrays(ws_, split, *a, **k):
        out = real_arrays(ws_, split, *a, **k)
        events.append(f"load_{split}")
        if split == "test":
            loaded["test_photos"] = list(out[2])
        return out

    def spy_fit(self, *a, **k):
        x = a[0] if a else k["x"]
        fit_calls.append({"n_x": len(x), "validation_data": k.get("validation_data")})
        events.append("fit_start")
        out = real_fit(self, *a, **k)
        events.append("fit_end")
        return out

    monkeypatch.setattr(T, "load_train_val", spy_tv)
    monkeypatch.setattr(T, "load_arrays", spy_arrays)
    monkeypatch.setattr(keras.Model, "fit", spy_fit)
    r = train(ws, **TINY)

    assert len(fit_calls) == 1
    call = fit_calls[0]
    assert call["n_x"] == r.n_train == len(loaded["train_photos"])
    assert call["validation_data"] is not None
    assert len(call["validation_data"][0]) == r.n_val == len(loaded["val_photos"]) > 0
    test = set(loaded["test_photos"])
    assert test and len(test) == r.n_test
    assert not set(loaded["train_photos"]) & test
    assert not set(loaded["val_photos"]) & test
    assert not set(loaded["train_photos"]) & set(loaded["val_photos"])
    assert events.index("load_train_val") < events.index("fit_start") < events.index("fit_end")
    assert events.index("fit_end") < events.index("load_test")
    assert events.count("load_test") == 1


def test_validation_photos_come_from_different_figures_than_training_photos(tmp_path):
    from campkit.dataset import load_train_val, read_split
    ws = five_figures_per_class_team(tmp_path)
    _, _, p_tr, _, _, p_val = load_train_val(ws, size=32)
    by_fig = {r["photo"]: r["figure_id"] for r in read_split(ws)}
    assert p_val
    assert not {by_fig[p] for p in p_val} & {by_fig[p] for p in p_tr}


def test_train_fails_fast_before_fit_when_a_split_has_no_rows(tmp_path, monkeypatch):
    import keras
    import campkit.train as T
    ws = five_figures_per_class_team(tmp_path)
    fits = []
    real_fit = keras.Model.fit
    monkeypatch.setattr(keras.Model, "fit", lambda self, *a, **k: fits.append(1) or real_fit(self, *a, **k))
    real_read = T.read_split
    monkeypatch.setattr(T, "read_split", lambda w: [dict(r, split="train") for r in real_read(w)])
    with pytest.raises(ValueError, match="need photos in both train and test"):
        train(ws, **TINY)
    assert fits == []

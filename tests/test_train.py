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
    assert "balanced_accuracy" not in rep and "test_set" not in rep     # students: unchanged report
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


# ---- instructor model: the frozen, balanced test set ----

def frozen_test_set_team(tmp_path):
    """Per class: 1 starter + 4 web figures, 2 photos each. The frozen test set takes the
    starter figure and one web figure per class; 3 web figures per class are left to train on."""
    from campkit.setup import setup
    from campkit.testset import build_balanced_test_set, write_test_set
    from campkit.webphotos import add_web_photos
    from test_webphotos import fake_repo
    repo = fake_repo(tmp_path, n_starter=1, n_web=4)
    ws = Workspace(tmp_path / "work")
    setup(ws, repo, "instructor")
    add_web_photos(ws, repo)
    path = tmp_path / "test_set.csv"
    write_test_set(path, build_balanced_test_set(repo, per_class=2))
    return ws, path


def _listed_and_test_figure_photos(ws, path):
    from pathlib import Path
    from campkit.figures import figure_key, read_figures
    from campkit.testset import read_test_set
    listed_rows = read_test_set(path)
    rows = read_figures(ws.figures_csv)
    listed = set()
    for t in listed_rows:
        if t["source"] == "starter":
            want = f"photos/{t['class']}/starter_{Path(t['photo']).name}"
            listed |= {r["photo"] for r in rows if r["photo"] == want}
        else:
            listed |= {r["photo"] for r in rows
                       if r["notes"] == f"from {t['photo']}" and figure_key(r) == t["figure_key"]}
    keys = {t["figure_key"] for t in listed_rows}
    test_figure_photos = {r["photo"] for r in rows if figure_key(r) in keys}
    return listed, test_figure_photos, {r["photo"] for r in rows}


def test_frozen_test_set_tests_exactly_the_listed_photos(tmp_path):
    ws, path = frozen_test_set_team(tmp_path)
    listed, test_figure_photos, _ = _listed_and_test_figure_photos(ws, path)
    assert len(listed) == 10 and len(test_figure_photos) == 20     # 2 photos per test figure
    r = train(ws, test_set=path, **TINY)
    with (ws.results_dir / "test_predictions.csv").open() as f:
        predicted = [row["photo"] for row in csv.DictReader(f)]
    assert sorted(predicted) == sorted(listed)
    assert r.n_test == 10


def test_frozen_test_set_keeps_every_photo_of_a_test_figure_out_of_training(tmp_path, monkeypatch):
    import keras
    import campkit.train as T
    ws, path = frozen_test_set_team(tmp_path)
    listed, test_figure_photos, all_photos = _listed_and_test_figure_photos(ws, path)
    fit_calls, loaded = [], {}
    real_tv, real_arrays, real_fit = T.load_train_val, T.load_arrays, keras.Model.fit

    def spy_tv(*a, **k):
        out = real_tv(*a, **k)
        loaded["train_photos"], loaded["val_photos"] = list(out[2]), list(out[5])
        return out

    def spy_arrays(ws_, split, *a, **k):
        out = real_arrays(ws_, split, *a, **k)
        if split == "test":
            loaded["test_photos"] = list(out[2])
        return out

    def spy_fit(self, *a, **k):
        x = a[0] if a else k["x"]
        fit_calls.append({"n_x": len(x), "validation_data": k.get("validation_data"),
                          "class_weight": k.get("class_weight"), "callbacks": k.get("callbacks", [])})
        return real_fit(self, *a, **k)

    monkeypatch.setattr(T, "load_train_val", spy_tv)
    monkeypatch.setattr(T, "load_arrays", spy_arrays)
    monkeypatch.setattr(keras.Model, "fit", spy_fit)
    r = train(ws, test_set=path, **TINY)

    assert len(fit_calls) == 1
    assert fit_calls[0]["n_x"] == r.n_train == len(loaded["train_photos"])
    assert fit_calls[0]["validation_data"] is not None
    assert len(fit_calls[0]["validation_data"][0]) == r.n_val == len(loaded["val_photos"]) > 0
    seen = set(loaded["train_photos"]) | set(loaded["val_photos"])
    assert not seen & test_figure_photos                      # no photo of a test figure, listed or not
    assert seen == all_photos - test_figure_photos            # everything else trains (or validates)
    assert set(loaded["test_photos"]) == listed
    # balanced class weights reach fit; early stopping waits the default 3 epochs and keeps the best weights
    assert fit_calls[0]["class_weight"] and set(fit_calls[0]["class_weight"]) == set(range(len(CLASSES)))
    stop = next(c for c in fit_calls[0]["callbacks"] if isinstance(c, keras.callbacks.EarlyStopping))
    assert stop.patience == 3 and stop.restore_best_weights is True
    assert _report(ws)["patience"] == 3


def test_patience_is_a_parameter_default_3_and_5_when_passed(tmp_path, monkeypatch):
    import keras
    ws = five_figures_per_class_team(tmp_path)
    stops = []
    real_fit = keras.Model.fit

    def spy_fit(self, *a, **k):
        stops.extend(c for c in k.get("callbacks", []) if isinstance(c, keras.callbacks.EarlyStopping))
        return real_fit(self, *a, **k)

    monkeypatch.setattr(keras.Model, "fit", spy_fit)
    train(ws, **TINY)
    assert [s.patience for s in stops] == [3] and _report(ws)["patience"] == 3
    train(ws, patience=5, **TINY)
    assert [s.patience for s in stops] == [3, 5] and _report(ws)["patience"] == 5


def test_a_listed_test_photo_missing_from_the_work_folder_is_an_error_not_a_smaller_test_set(
        tmp_path, monkeypatch):
    """A workspace with the starter photos but without the web photos: the frozen test set
    lists web photos, so training stops instead of quietly testing on fewer photos."""
    import keras
    from campkit.setup import setup
    from campkit.testset import build_balanced_test_set, write_test_set
    from test_webphotos import fake_repo
    repo = fake_repo(tmp_path, n_starter=3, n_web=2)
    ws = Workspace(tmp_path / "work")
    setup(ws, repo, "instructor")                       # starter photos only, no add_web_photos
    path = tmp_path / "test_set.csv"
    rows = build_balanced_test_set(repo, per_class=2)
    assert any(r["source"] == "web" for r in rows)
    write_test_set(path, rows)
    fits = []
    monkeypatch.setattr(keras.Model, "fit", lambda self, *a, **k: fits.append(1))
    with pytest.raises(ValueError) as e:
        train(ws, test_set=path, **TINY)
    msg = str(e.value)
    assert msg.startswith("test photo missing from your work folder: DATA/web/")
    assert msg.endswith("(run camp add-web-photos?)")
    assert fits == []


def test_balanced_class_weights_give_rare_classes_more_weight():
    import numpy as np
    from campkit.train import balanced_class_weights
    w = balanced_class_weights(np.array([0] * 10 + [1] * 2))
    assert set(w) == {0, 1}
    assert w[0] == pytest.approx(0.6) and w[1] == pytest.approx(3.0)
    w = balanced_class_weights(np.array([0, 1, 2, 3, 4] * 3))
    assert all(v == pytest.approx(1.0) for v in w.values())


def test_report_lists_the_class_weights(tmp_path):
    ws = five_class_team(tmp_path)
    train(ws, **TINY)
    weights = _report(ws)["class_weights"]
    assert set(weights) == set(CLASSES)
    assert all(v == pytest.approx(1.0) for v in weights.values())     # 2 photos per training figure each


def test_frozen_test_set_reports_balanced_accuracy(tmp_path):
    ws, path = frozen_test_set_team(tmp_path)
    r = train(ws, test_set=path, **TINY)
    rep = _report(ws)
    assert rep["test_set"] is True
    assert set(rep["per_class"]) == set(CLASSES)
    scores = [v for v in rep["per_class"].values() if v is not None]
    assert len(scores) == 5
    assert rep["balanced_accuracy"] == pytest.approx(sum(scores) / len(scores))
    assert r.balanced_accuracy == pytest.approx(rep["balanced_accuracy"])
    assert "starter_accuracy" not in rep


def test_a_byte_identical_copy_of_a_test_photo_under_another_figure_never_trains(tmp_path):
    """Belt and braces behind the web-photo de-duplication: a web row whose repo file is a copy
    of a listed test photo (its workspace copy re-encoded differently), and a team photo whose
    workspace file is a copy of a listed starter test photo, are both dropped."""
    import shutil
    from pathlib import Path
    from campkit.check import check
    from campkit.dataset import read_split
    from campkit.figures import append_figures
    from campkit.testset import read_test_set
    from campkit.train import _apply_test_set
    ws, path = frozen_test_set_team(tmp_path)
    repo = tmp_path / "repo"
    listed = read_test_set(path)
    web_t = next(t for t in listed if t["source"] == "web")
    copy = "DATA/web/T2_gem_hunters/images/T2_copy.jpg"
    (repo / copy).parent.mkdir(parents=True, exist_ok=True)
    shutil.copyfile(repo / web_t["photo"], repo / copy)
    res = add_photos(ws, [repo / copy], "FIG-777777", web_t["class"], team="web", source="web",
                     notes=f"from {copy}")
    make_image(ws.root / res.added[0], size=(33, 17))        # workspace bytes differ; repo bytes match
    st = next(t for t in listed if t["source"] == "starter")
    team_rel = f"photos/{st['class']}/red_F999_001.jpg"
    shutil.copyfile(ws.root / f"photos/{st['class']}/starter_{Path(st['photo']).name}", ws.root / team_rel)
    append_figures(ws.figures_csv, [{"photo": team_rel, "figure_id": "F999", "class": st["class"],
                                     "source": "team", "team": "red", "notes": ""}])
    assert check(ws).ok
    n_before = sum(1 for _ in read_split(ws))
    dropped = _apply_test_set(ws, path, repo_root=repo)
    split = {r["photo"]: r["split"] for r in read_split(ws)}
    assert res.added[0] not in split and team_rel not in split
    assert sum(1 for s in split.values() if s == "test") == len(listed)
    assert len(split) + dropped == n_before


def test_frozen_test_set_cannot_be_combined_with_the_leakage_trap(tmp_path):
    ws, path = frozen_test_set_team(tmp_path)
    with pytest.raises(ValueError, match="test set"):
        train(ws, test_set=path, by_photo=True, **TINY)

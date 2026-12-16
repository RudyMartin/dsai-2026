# Plan 2 — Training (Day 2) + Plan 1 carry-overs Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Teams train, read and export their minifigure classifier in Colab (`camp train`, `camp threshold`, `camp export`, `camp use-instructor-model`), through three Day 2 notebooks, on the same pinned environment as Day 1.

**Architecture:** Reuse the 2024 camp's MobileNetV2 transfer-learning recipe (`dsai-2024/MVPS/Camp-Rock-Paper-Scissors/model_tune/tf_transfer_learning_MobileNetV2.ipynb`): pad to a white square, resize to 224, light augmentation, frozen MobileNetV2 base, `GlobalAveragePooling2D → Dense(128, relu) → Dropout(0.5) → softmax`, Adam 1e-3, early stopping, confusion matrix. Modernised for Keras 3 (Colab's Keras 3.15.1 has no `ImageDataGenerator`): augmentation and pixel scaling are layers **inside** the model, so the saved `.keras` file takes raw 0–255 photos and the sorter station needs no preprocessing code. Photos load into NumPy arrays (a few hundred photos fit in memory easily), which keeps the code readable for students. Each new piece is a small `campkit` module behind one `camp` command; notebooks stay 3-cell wrappers.

**Tech Stack:** Python 3.13, TensorFlow 2.21.0 / Keras 3.15.1 (Colab's preinstalled versions), NumPy, Pillow, matplotlib, pytest, GitHub Actions, Colab.

**Spec:** `docs/superpowers/specs/2026-12-08-sorting-legos-challenge-design.md` (Section 4 commands `train`, `threshold`, `export`; Section 5 Day 2 floor/stretch goals and the Day 2 fallback; Section 9 trainer smoke test; Appendix A topics 10–13). Plan 1 deferred items are in Task 1.

## Global Constraints

- Classes, exactly and in this order: `droids`, `helmets`, `jedi_sith`, `aliens`, `humans`.
- Train/test is split **by `figure_id`** (from `results/split.csv` written by `camp check`); the only exception is the explicitly labelled `--by-photo` leakage stretch, which never overwrites the real model.
- Pins match Colab's preinstalled versions (googlecolab/backend-info, 2026-12-11) so `pip install -r requirements.txt` installs nothing in Colab: `requests==2.34.2`, `numpy==2.4.6`, `pandas==2.2.3`, `matplotlib==3.10.0`, `Pillow==13.0.0`, `tensorflow==2.21.0`, `keras==3.15.1`. CI runs Python 3.13.
- Training must work on Colab's **default CPU runtime** (no menu settings): frozen base, ≤ a few hundred photos, default 10 epochs.
- Students see plain-English problems, never tracebacks, for expected mistakes. Students edit only lines marked `# ✏️ change me`. Notebooks: no Google Drive, no Secrets panel; first cell is "Run me first"; step notebooks have exactly 3 code cells.
- Starter figure ids `S001`–`S999` are reserved for the starter set (owner decision 2026-12-11: the camp kit does not contain the starter figures).
- **Tests do not run on the owner's Mac** (never execute Python there). They run in GitHub Actions; "run the test" = commit, push, read CI (`gh run list --branch <b> --commit $(git rev-parse HEAD) --json databaseId,status,conclusion`, `gh run watch <id> --exit-status`, `gh run view <id> --log | grep -E "[0-9]+ (passed|failed)"`).
- No AI attribution in commit messages, PR bodies or files. No credentials. The public repo must not name private repos, tools or local paths. Commits use the repo's local author config. Work on branch `plan2-train`; merge by PR.
- Unit tests use a **tiny** model (`weights=None, size=96, alpha=0.35`, 1 epoch) so CI stays fast; the real pretrained model is exercised by the separate starter smoke job (Task 8).

---

## File structure

| File | Responsibility |
|---|---|
| `requirements.txt` | + `tensorflow==2.21.0`, `keras==3.15.1` |
| `SCRIPTS/campkit/__init__.py` | + `CAMP_TAG` (the release tag the code belongs to) |
| `SCRIPTS/campkit/dataset.py` | `square_and_resize`, `read_split`, `load_arrays` (figure split or `by_photo`) |
| `SCRIPTS/campkit/model.py` | `build_model` (MobileNetV2 recipe, Keras 3 layers) |
| `SCRIPTS/campkit/train.py` | `train` → `TrainResult`; writes model, report, predictions, confusion chart |
| `SCRIPTS/campkit/threshold.py` | `read_predictions`, `threshold_table`, `save_threshold`, `load_config` (no TensorFlow) |
| `SCRIPTS/campkit/export.py` | `export_model` (station zip), `use_instructor_model` (fallback download) |
| `SCRIPTS/camp.py` | + `train`, `threshold`, `export`, `use-instructor-model` commands |
| `INSTRUCTOR/build_notebooks.py` | + 3 Day 2 notebooks; `RELEASE_TAG = CAMP_TAG` |
| `.github/workflows/train-smoke.yml` | real pretrained training on the starter set; uploads the instructor model |
| `tests/test_dataset.py`, `test_model.py`, `test_train.py`, `test_threshold.py`, `test_export.py` | one per module |

---

### Task 1: Plan 1 carry-overs

**Files:**
- Modify: `SCRIPTS/campkit/photos.py`, `SCRIPTS/campkit/figures.py`, `SCRIPTS/campkit/workzip.py`, `INSTRUCTOR/build_notebooks.py`, `NOTEBOOKS/*` (regenerated)
- Test: `tests/test_photos.py`, `tests/test_figures.py`, `tests/test_workzip.py`, `tests/test_notebooks.py`

**Interfaces:**
- Produces: `campkit.photos.RESERVED_STARTER_ID = re.compile(r"^S\d{3}$")`; `add_photos` raises `ValueError` mentioning "starter" for a reserved id; `read_figures` raises `ValueError` (never `csv.Error`) for a damaged file; `load_work` without `replace` on an unreadable `figures.csv` raises `ValueError` mentioning `--replace`; `run_me_first(load_work=True)` has a `REPLACE = False  # ✏️ change me` line and a friendly empty-upload message.

- [ ] **Step 1: Write the failing tests**

Append to `tests/test_photos.py`:
```python
@pytest.mark.parametrize("starter_id", ["S001", "s015", "S999"])
def test_starter_ids_are_reserved(tmp_path, starter_id):
    ws = Workspace(tmp_path / "work")
    a = make_image(tmp_path / "in" / "a.jpg")
    with pytest.raises(ValueError, match="starter"):
        add_photos(ws, [a], starter_id, "droids", "red")
    assert not ws.root.exists()


def test_starter_source_may_use_starter_ids(tmp_path):
    ws = Workspace(tmp_path / "work")
    a = make_image(tmp_path / "in" / "a.jpg")
    res = add_photos(ws, [a], "S015", "droids", "red", source="starter")
    assert res.added == ["photos/droids/red_S015_001.jpg"]


def test_rows_are_recorded_even_if_a_later_save_fails(tmp_path, monkeypatch):
    ws = Workspace(tmp_path / "work")
    srcs = [make_image(tmp_path / "in" / f"{i}.jpg") for i in range(2)]
    import PIL.Image
    real_save = PIL.Image.Image.save
    calls = {"n": 0}

    def flaky_save(self, *a, **k):
        calls["n"] += 1
        if calls["n"] == 2:
            raise OSError("disk full")
        return real_save(self, *a, **k)

    monkeypatch.setattr(PIL.Image.Image, "save", flaky_save)
    res = add_photos(ws, srcs, "F001", "droids", "red")
    assert len(res.added) == 1 and res.skipped == ["1.jpg"]
    assert [r["photo"] for r in read_figures(ws.figures_csv)] == res.added
```

Append to `tests/test_figures.py`:
```python
def test_damaged_csv_is_a_value_error(tmp_path):
    p = tmp_path / "figures.csv"
    # a field over the csv module's size limit always raises csv.Error
    p.write_text('photo,figure_id,class,source,team,sw_id,notes\n"' + "x" * 200_000 + '",F1,droids,team,red,,\n')
    with pytest.raises(ValueError, match="figures.csv"):
        read_figures(p)
```

Append to `tests/test_workzip.py`:
```python
def test_unreadable_figures_csv_points_to_replace(tmp_path):
    ws = Workspace(tmp_path / "w")
    ws.root.mkdir(parents=True)
    ws.figures_csv.write_text("not,a,figures,file\n")
    z = tmp_path / "team_work.zip"
    with zipfile.ZipFile(z, "w") as f:
        f.writestr("team.txt", "red")
    with pytest.raises(ValueError, match="--replace"):
        load_work(ws, z)
    assert load_work(ws, z, replace=True) == 1
```

Append to `tests/test_notebooks.py`:
```python
def test_load_cell_lets_students_replace_and_explains_empty_upload():
    cell = bn.run_me_first(load_work=True)
    assert "REPLACE = False  # ✏️ change me" in cell
    assert "No zip chosen" in cell
    load_line = next(l for l in cell.splitlines() if "camp.py load" in l)
    assert "REPLACE" in load_line or "{flag}" in load_line
```

- [ ] **Step 2: Push and confirm CI fails** on these new tests (behaviour, not collection).

- [ ] **Step 3: Implement**

`photos.py` — after `figure_id = clean_name(...).upper()`:
```python
RESERVED_STARTER_ID = re.compile(r"^S\d{3}$")
...
    if source != "starter" and RESERVED_STARTER_ID.match(figure_id):
        raise ValueError(f"{figure_id} is a starter figure name (S001-S999 are reserved); "
                         "pick another, like F001")
```
(define the constant at module level next to `NAME_PATTERN`; check before `ws.ensure()`). Wrap the per-file loop so rows already saved are always recorded and a failed save skips that file:
```python
    try:
        for src in sorted(Path(s) for s in sources):
            ...                                   # unchanged up to choosing the name
            try:
                img.save(dest / name, "JPEG", quality=95)
            except OSError:                       # e.g. disk full: skip this photo, keep the rest
                result.skipped.append(src.name)
                continue
            ...                                   # unchanged: taken.add, added, rows.append
    finally:
        append_figures(ws.figures_csv, rows)
```
(remove the old trailing `append_figures` call).

`figures.py` — in `read_figures`, wrap reading:
```python
    try:
        ...existing body...
    except csv.Error as e:
        raise ValueError(f"{path.name} is damaged and can't be read ({e})") from None
```

`workzip.py` — at the start of `load_work`:
```python
    if not replace:
        try:
            team_rows = [r for r in read_figures(ws.figures_csv) if r["source"] != "starter"]
        except ValueError:
            raise ValueError("figures.csv here can't be read; use --replace to load your zip over it") from None
        if team_rows:
            raise ValueError("your team's work is already loaded here; use --replace to overwrite it with the zip")
```

`build_notebooks.py` — in `run_me_first(load_work=True)`: add before the upload
`"REPLACE = False  # ✏️ change me: True only if the camp says to use --replace\n"` and `"flag = '--replace' if REPLACE else ''\n"`; the load line becomes `"        !python SCRIPTS/camp.py load {flag} {zip_path}\n"`; add
```
"else:\n"
"    print('No zip chosen — starting with just the starter photos. If you saved work last time, run this cell again and choose team_work.zip.')\n"
```
after the `if uploaded:` block.

- [ ] **Step 4: Regenerate notebooks** via the CI `notebooks` artifact (download to a scratch folder, copy over `NOTEBOOKS/`), commit, push; CI fully passes.

---

### Task 2: Pins, release tag constant, and the dataset module

**Files:**
- Modify: `requirements.txt`, `SCRIPTS/campkit/__init__.py`, `.github/workflows/tests.yml`
- Create: `SCRIPTS/campkit/dataset.py`, `tests/test_dataset.py`

**Interfaces:**
- Produces: `campkit.CAMP_TAG: str = "v2026.1"`; `dataset.IMAGE_SIZE = 224`; `square_and_resize(path: Path, size: int = IMAGE_SIZE) -> np.ndarray` (float32, shape `(size, size, 3)`, values 0–255, white padding); `read_split(ws) -> list[dict]` (rows of `results/split.csv`; `FileNotFoundError("run camp check first")` if missing); `load_arrays(ws, split: str, size: int = IMAGE_SIZE, by_photo: bool = False) -> tuple[np.ndarray, np.ndarray, list[str]]` (x, y as class indices, photo paths).

- [ ] **Step 1: Pins and CI cache**

`requirements.txt` gains:
```
tensorflow==2.21.0
keras==3.15.1
```
`.github/workflows/tests.yml`: `actions/setup-python@v5` gets `cache: pip` and `cache-dependency-path: requirements*.txt`.

`SCRIPTS/campkit/__init__.py`:
```python
"""campkit — the parts behind the `camp` command (dsai_2026 Sorting LEGOs Challenge)."""

__version__ = "0.2.0"
CAMP_TAG = "v2026.1"   # the release tag the notebooks clone; bump with every release
```

- [ ] **Step 2: Write the failing test**

`tests/test_dataset.py`:
```python
import numpy as np
from pathlib import Path
import pytest
from PIL import Image

from campkit.check import check
from campkit.dataset import IMAGE_SIZE, load_arrays, read_split, square_and_resize
from campkit.paths import CLASSES, Workspace
from campkit.photos import add_photos
from conftest import make_image


def test_square_and_resize_pads_with_white_and_keeps_pixels(tmp_path):
    p = tmp_path / "tall.png"
    Image.new("RGB", (20, 40), (10, 20, 30)).save(p)
    x = square_and_resize(p, size=40)
    assert x.shape == (40, 40, 3) and x.dtype == np.float32
    assert x[20, 0].tolist() == [255.0, 255.0, 255.0]       # left padding is white
    assert x[20, 20].tolist() == [10.0, 20.0, 30.0]          # centre keeps the photo


def five_class_team(tmp_path):
    ws = Workspace(tmp_path / "work")
    for i, cls in enumerate(CLASSES):
        for f in (1, 2):
            srcs = [make_image(tmp_path / "in" / f"{cls}{f}{k}.jpg") for k in range(2)]
            add_photos(ws, srcs, f"F{i}{f}", cls, "red")
    assert check(ws).ok
    return ws


def test_read_split_needs_check_first(tmp_path):
    with pytest.raises(FileNotFoundError, match="camp check"):
        read_split(Workspace(tmp_path / "empty"))


def test_load_arrays_by_figure(tmp_path):
    ws = five_class_team(tmp_path)
    x_tr, y_tr, p_tr = load_arrays(ws, "train", size=32)
    x_te, y_te, p_te = load_arrays(ws, "test", size=32)
    assert x_tr.shape[1:] == (32, 32, 3) and len(x_tr) == len(y_tr) == len(p_tr)
    assert len(x_tr) + len(x_te) == 20
    assert set(y_te.tolist()) == set(range(5))               # every class has a test figure
    fig = lambda p: Path(p).name.split("_")[1]           # file name only: jedi_sith has an underscore
    assert not ({fig(p) for p in p_tr} & {fig(p) for p in p_te})   # no figure on both sides


def test_load_arrays_by_photo_mixes_figures(tmp_path):
    ws = five_class_team(tmp_path)
    _, _, p_tr = load_arrays(ws, "train", size=32, by_photo=True)
    _, _, p_te = load_arrays(ws, "test", size=32, by_photo=True)
    assert len(p_tr) + len(p_te) == 20 and len(p_te) == 4    # 20% of photos
```

- [ ] **Step 3: Push and confirm CI fails** (`No module named 'campkit.dataset'`).

- [ ] **Step 4: Implement**

`SCRIPTS/campkit/dataset.py`:
```python
"""Turn the team's photos into numbers the model can learn from.

Every photo is padded to a square with white (so nothing is cut off), then resized
to 224 x 224. Same idea as the 2024 camp's rock-paper-scissors notebook.
"""
import csv
import hashlib
from pathlib import Path

import numpy as np
from PIL import Image

from .paths import CLASSES, Workspace

IMAGE_SIZE = 224


def square_and_resize(path: Path, size: int = IMAGE_SIZE) -> np.ndarray:
    with Image.open(path) as img:
        img = img.convert("RGB")
        w, h = img.size
        side = max(w, h)
        canvas = Image.new("RGB", (side, side), (255, 255, 255))
        canvas.paste(img, ((side - w) // 2, (side - h) // 2))
        canvas = canvas.resize((size, size), Image.Resampling.BILINEAR)
    return np.asarray(canvas, dtype=np.float32)


def read_split(ws: Workspace) -> list:
    path = ws.results_dir / "split.csv"
    if not path.exists():
        raise FileNotFoundError("no train/test split yet: run camp check first")
    with path.open(newline="", encoding="utf-8") as f:
        return list(csv.DictReader(f))


def _photo_split(photos: list, test_share: float = 0.2) -> dict:
    """The LEAKAGE TRAP (Day 2 stretch): split photos, not figures."""
    ranked = sorted(photos, key=lambda p: int(hashlib.sha1(p.encode("utf-8")).hexdigest(), 16))
    n_test = max(1, round(len(ranked) * test_share))
    return {p: ("test" if i < n_test else "train") for i, p in enumerate(ranked)}


def load_arrays(ws: Workspace, split: str, size: int = IMAGE_SIZE, by_photo: bool = False):
    rows = read_split(ws)
    if by_photo:
        which = _photo_split([r["photo"] for r in rows])
        rows = [dict(r, split=which[r["photo"]]) for r in rows]
    rows = [r for r in rows if r["split"] == split]
    x = (np.stack([square_and_resize(ws.root / r["photo"], size) for r in rows])
         if rows else np.zeros((0, size, size, 3), np.float32))
    y = np.array([CLASSES.index(r["class"]) for r in rows], dtype=np.int64)
    return x, y, [r["photo"] for r in rows]
```

- [ ] **Step 5: Push and confirm CI passes** (all tests, TensorFlow now installed).

---

### Task 3: The model

**Files:**
- Create: `SCRIPTS/campkit/model.py`, `tests/test_model.py`

**Interfaces:**
- Consumes: `CLASSES`.
- Produces: `build_model(weights: str | None = "imagenet", size: int = 224, alpha: float = 1.0, seed: int = 42) -> keras.Model` — input raw 0–255 RGB `(size, size, 3)`, output softmax over 5 classes; base frozen; compiled with Adam(1e-3), `sparse_categorical_crossentropy`, `accuracy`.

- [ ] **Step 1: Write the failing test**

`tests/test_model.py`:
```python
import numpy as np

from campkit.model import build_model


def tiny():
    return build_model(weights=None, size=96, alpha=0.35)


def test_outputs_one_probability_per_class():
    m = tiny()
    p = m.predict(np.full((2, 96, 96, 3), 128.0, np.float32), verbose=0)
    assert p.shape == (2, 5)
    assert np.allclose(p.sum(axis=1), 1.0, atol=1e-5)


def test_pretrained_base_is_frozen():
    m = tiny()
    base = next(l for l in m.layers if l.name.startswith("mobilenetv2"))
    assert base.trainable is False
    assert len(m.trainable_weights) == 4        # Dense(128) + Dense(5): kernels and biases


def test_saved_model_reloads_and_predicts_the_same(tmp_path):
    import keras
    m = tiny()
    x = np.random.default_rng(0).uniform(0, 255, (1, 96, 96, 3)).astype(np.float32)
    path = tmp_path / "m.keras"
    m.save(path)
    again = keras.models.load_model(path)
    assert np.allclose(m.predict(x, verbose=0), again.predict(x, verbose=0), atol=1e-5)
```

- [ ] **Step 2: Push and confirm CI fails** (`No module named 'campkit.model'`).

- [ ] **Step 3: Implement**

`SCRIPTS/campkit/model.py`:
```python
"""The minifig classifier: a pretrained MobileNetV2 that already 'knows' shapes and
colours, plus a small new layer that learns our 5 classes (transfer learning).

Recipe from the 2024 camp notebook; augmentation and pixel scaling are layers inside
the model, so the saved model takes plain photos (0-255) everywhere it is used.
"""
import keras
from keras import layers

from .paths import CLASSES


def build_model(weights="imagenet", size: int = 224, alpha: float = 1.0, seed: int = 42) -> keras.Model:
    inputs = keras.Input(shape=(size, size, 3))
    x = layers.RandomFlip("horizontal", seed=seed)(inputs)            # only active while training
    x = layers.RandomRotation(0.05, fill_mode="constant", fill_value=255.0, seed=seed)(x)
    x = layers.RandomZoom(0.1, fill_mode="constant", fill_value=255.0, seed=seed)(x)
    x = layers.Rescaling(1 / 127.5, offset=-1)(x)                     # 0..255 -> -1..1, as MobileNetV2 expects
    base = keras.applications.MobileNetV2(input_shape=(size, size, 3), include_top=False,
                                          weights=weights, alpha=alpha)
    base.trainable = False                                            # keep what it already learned
    x = base(x, training=False)
    x = layers.GlobalAveragePooling2D()(x)
    x = layers.Dense(128, activation="relu")(x)
    x = layers.Dropout(0.5)(x)
    outputs = layers.Dense(len(CLASSES), activation="softmax")(x)
    model = keras.Model(inputs, outputs, name="minifig_sorter")
    model.compile(optimizer=keras.optimizers.Adam(1e-3),
                  loss="sparse_categorical_crossentropy", metrics=["accuracy"])
    return model
```

- [ ] **Step 4: Push and confirm CI passes.** If Keras 3.15 names the base layer differently, fix the test's name lookup to `isinstance(l, keras.Model)` (not a weakening: same assertion) and report it.

---

### Task 4: Training and `camp train`

**Files:**
- Create: `SCRIPTS/campkit/train.py`, `tests/test_train.py`
- Modify: `SCRIPTS/camp.py`, `tests/test_cli.py`

**Interfaces:**
> **Owner decision 2026-12-11:** validation comes from the TRAINING figures, split by figure and never by photo. The test figures are used once, after `fit`, for the final score. (Earlier drafts used the test figures as validation data, which made the reported test accuracy optimistic and contradicted the lesson that test data stays unseen.)

- Consumes: `check`, `check.stable_rank`, `load_arrays`, `load_train_val`, `build_model`, `CLASSES`, `CAMP_TAG`.
- Validation split: `dataset.load_train_val(ws, size, by_photo) -> (x_tr, y_tr, p_tr, x_val, y_val, p_val)`. Per class, the train figure_ids are ranked with `check.stable_rank`; `max(1, round(n * 0.2))` go to validation when the class has 3+ training figures (so at least 2 stay for training), none otherwise. `by_photo` gives no validation set. If there are validation photos, `fit` gets `validation_data` and `EarlyStopping(monitor="val_loss", patience=3, restore_best_weights=True)`; if not, it trains exactly `epochs` with neither.
- Produces: `TrainResult(accuracy: float, per_class: dict[str, float | None], confusion: list[list[int]], n_train: int, n_test: int, epochs_run: int, out_dir: Path, n_val: int = 0, validation_used: bool = False)`; `train(ws, epochs: int = 10, by_photo: bool = False, weights="imagenet", size: int = 224, alpha: float = 1.0, seed: int = 42) -> TrainResult`. Writes into `results/` (or `results/by_photo/` when `by_photo`): `model.keras`, `train_report.json` (keys `accuracy, per_class, confusion, classes, n_train, n_test, n_val, validation_used, epochs_run, split, camp_tag`), `test_predictions.csv` (`photo,true,predicted,confidence,` then one `p_<class>` column per class), `confusion.png`, `history.csv`. Raises `ValueError` with plain words if `check` finds problems or there are no test photos. CLI: `camp train [--epochs N] [--by-photo] [--tiny]` (`--tiny` = `weights=None, size=96, alpha=0.35`, for tests and quick instructor checks).

- [ ] **Step 1: Write the failing tests**

`tests/test_train.py`:
```python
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
```

Append to `tests/test_cli.py`:
```python
def test_train_tiny_from_the_cli(tmp_path):
    work = tmp_path / "work"
    camp(work, "setup", "--team", "red")
    add_all(tmp_path, work)
    r = camp(work, "train", "--tiny", "--epochs", "1")
    assert r.returncode == 0, r.stdout + r.stderr
    assert "Test accuracy" in r.stdout and "Traceback" not in r.stderr
    assert (work / "results" / "model.keras").is_file()


def test_train_with_problems_is_friendly(tmp_path):
    work = tmp_path / "work"
    camp(work, "setup", "--team", "red")
    (work / "figures.csv").write_text("photo,figure_id,class,source,team,sw_id,notes\n")
    r = camp(work, "train", "--tiny", "--epochs", "1")
    assert r.returncode == 1 and "camp check" in r.stdout and "Traceback" not in r.stderr
```
(`add_all` is the existing helper in `tests/test_cli.py`; if its signature differs, call it as it is defined there and say so in the report.)

- [ ] **Step 2: Push and confirm CI fails.**

- [ ] **Step 3: Implement**

`SCRIPTS/campkit/train.py`:
```python
"""camp train — teach the model your 5 classes, then test it on figures it never saw."""
import csv
import json
from dataclasses import dataclass
from pathlib import Path

import numpy as np

from . import CAMP_TAG
from .check import check
from .dataset import load_arrays, load_train_val, read_split
from .paths import CLASSES, Workspace


@dataclass
class TrainResult:
    accuracy: float
    per_class: dict
    confusion: list
    n_train: int
    n_test: int
    epochs_run: int
    out_dir: Path
    n_val: int = 0
    validation_used: bool = False


def _confusion(y_true, y_pred) -> list:
    m = np.zeros((len(CLASSES), len(CLASSES)), dtype=int)
    for t, p in zip(y_true, y_pred):
        m[t, p] += 1
    return m.tolist()


def _per_class(y_true, y_pred) -> dict:
    return {c: (float((y_pred[y_true == i] == i).mean()) if (y_true == i).any() else None)
            for i, c in enumerate(CLASSES)}


def _chart(confusion: list, path: Path, title: str) -> None:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    fig, ax = plt.subplots(figsize=(6, 5))
    try:
        ax.imshow(confusion, cmap="Blues")
        ax.set_xticks(range(len(CLASSES)), CLASSES, rotation=30, ha="right")
        ax.set_yticks(range(len(CLASSES)), CLASSES)
        ax.set_xlabel("model said")
        ax.set_ylabel("really is")
        top = max(max(row) for row in confusion)
        for i, row in enumerate(confusion):
            for j, v in enumerate(row):
                ax.text(j, i, str(v), ha="center", va="center",
                        color="white" if v > top / 2 else "black")
        ax.set_title(title)
        fig.tight_layout()
        fig.savefig(path, dpi=120)
    finally:
        plt.close(fig)


def train(ws: Workspace, epochs: int = 10, by_photo: bool = False, weights="imagenet",
          size: int = 224, alpha: float = 1.0, seed: int = 42) -> TrainResult:
    report = check(ws)
    if not report.ok:
        raise ValueError("fix the problems camp check lists first, then train again "
                         f"(e.g. {'; '.join(report.problems[:2])})")
    no_photos = "need photos in both train and test: add more figures, then run camp check"
    split_names = [r["split"] for r in read_split(ws)]       # fail fast, before any slow loading
    if by_photo:
        if len(split_names) < 2:
            raise ValueError(no_photos)
    elif "train" not in split_names or "test" not in split_names:
        raise ValueError(no_photos)
    # Validation comes from training figures only; the test figures are not loaded until after fit.
    x_tr, y_tr, _, x_val, y_val, _ = load_train_val(ws, size, by_photo)
    if len(x_tr) == 0:
        raise ValueError(no_photos)

    import keras                       # imported here so the other camp commands start fast
    from .model import build_model
    keras.utils.set_random_seed(seed)
    model = build_model(weights=weights, size=size, alpha=alpha, seed=seed)
    n_val = int(len(x_val))
    validation_used = n_val > 0
    fit_args = dict(validation_data=(x_val, y_val),
                    callbacks=[keras.callbacks.EarlyStopping(monitor="val_loss", patience=3,
                                                             restore_best_weights=True)]
                    ) if validation_used else {}
    history = model.fit(x_tr, y_tr, epochs=epochs, batch_size=min(32, len(x_tr)), verbose=2, **fit_args)

    x_te, y_te, p_te = load_arrays(ws, "test", size, by_photo)    # first use of the test figures
    if len(x_te) == 0:
        raise ValueError(no_photos)
    probs = model.predict(x_te, verbose=0)
    pred = probs.argmax(axis=1)
    confusion = _confusion(y_te, pred)
    accuracy = float((pred == y_te).mean())
    per_class = _per_class(y_te, pred)

    out = ws.results_dir / "by_photo" if by_photo else ws.results_dir
    out.mkdir(parents=True, exist_ok=True)
    model.save(out / "model.keras")
    epochs_run = len(history.history["loss"])
    (out / "train_report.json").write_text(json.dumps({
        "accuracy": accuracy, "per_class": per_class, "confusion": confusion,
        "classes": list(CLASSES), "n_train": int(len(x_tr)), "n_test": int(len(x_te)),
        "n_val": n_val, "validation_used": validation_used, "epochs_run": epochs_run,
        "split": "photo" if by_photo else "figure", "camp_tag": CAMP_TAG,
    }, indent=1))
    with (out / "test_predictions.csv").open("w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(["photo", "true", "predicted", "confidence", *(f"p_{c}" for c in CLASSES)])
        for photo, t, p, row in zip(p_te, y_te, pred, probs):
            w.writerow([photo, CLASSES[t], CLASSES[p], f"{row[p]:.4f}", *(f"{v:.4f}" for v in row)])
    with (out / "history.csv").open("w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        keys = list(history.history)
        w.writerow(["epoch", *keys])
        for e in range(epochs_run):
            w.writerow([e + 1, *(f"{history.history[k][e]:.4f}" for k in keys)])
    _chart(confusion, out / "confusion.png",
           f"Test accuracy {accuracy:.0%} ({'split by photo: LEAKAGE TRAP' if by_photo else 'split by figure'})")
    return TrainResult(accuracy, per_class, confusion, int(len(x_tr)), int(len(x_te)), epochs_run, out,
                       n_val, validation_used)
```

`SCRIPTS/camp.py`: docstring gains `train [--epochs N]`; add
```python
def cmd_train(ws, a):
    os.environ.setdefault("TF_CPP_MIN_LOG_LEVEL", "2")     # hide TensorFlow's chatty startup logs
    from campkit.train import train            # TensorFlow loads only for this command
    tiny = dict(weights=None, size=96, alpha=0.35) if a.tiny else {}
    r = train(ws, epochs=a.epochs, by_photo=a.by_photo, **tiny)
    print(f"Test accuracy: {r.accuracy:.0%}  ({r.n_test} test photos, {r.n_train} training photos, "
          f"{r.epochs_run} epochs)")
    if r.validation_used:
        print(f"Used {r.n_val} validation photos from your training figures to pick the best epoch")
        if r.epochs_run < a.epochs:
            print(f"Stopped early at epoch {r.epochs_run} of {a.epochs}")
    elif a.by_photo:
        print(f"Leakage-trap mode: no validation set; trained all {r.epochs_run} epochs")
    else:
        print("Not enough training figures per class for a validation set, "
              f"so it trained all {r.epochs_run} epochs")
    for c, v in r.per_class.items():
        print(f"  {c:<10} {'-' if v is None else f'{v:.0%}'}")
    print(f"Saved: {r.out_dir / 'model.keras'} and {r.out_dir / 'confusion.png'}")
    return 0
```
and the parser:
```python
    s = sub.add_parser("train", help="train your model (takes a few minutes)")
    s.add_argument("--epochs", type=int, default=10)
    s.add_argument("--by-photo", action="store_true", help="Day 2 stretch: the leakage trap")
    s.add_argument("--tiny", action="store_true", help="quick test run without pretrained weights")
    s.set_defaults(run=cmd_train)
```

- [ ] **Step 4: Push and confirm CI passes.**

---

### Task 5: Predictions, the "Not sure" threshold, and `camp threshold`

**Files:**
- Create: `SCRIPTS/campkit/threshold.py`, `tests/test_threshold.py`
- Modify: `SCRIPTS/camp.py`, `tests/test_cli.py`

**Interfaces:**
- Produces (no TensorFlow): `THRESHOLDS = [0.50, 0.55, …, 0.95]`; `read_predictions(ws) -> list[dict]` (`FileNotFoundError("train first")` if missing); `threshold_table(rows: list[dict]) -> list[dict]` with keys `threshold, sorted, not_sure, correct, wrong, coverage, accuracy (None if sorted == 0), score (= correct − wrong)`; `save_threshold(ws, t: float) -> Path` (`results/config.json`, keeps other keys; `ValueError` unless 0 < t < 1); `load_config(ws) -> dict` (default `{"threshold": 0.7}`). CLI: `camp threshold [--set T]` prints the table and marks the best score; `--set` saves.

- [ ] **Step 1: Write the failing test**

`tests/test_threshold.py`:
```python
import pytest

from campkit.paths import Workspace
from campkit.threshold import THRESHOLDS, load_config, save_threshold, threshold_table


def rows(*items):
    return [{"true": t, "predicted": p, "confidence": str(c)} for t, p, c in items]


def test_table_counts_sorted_not_sure_and_score():
    table = threshold_table(rows(("droids", "droids", 0.9), ("aliens", "humans", 0.6), ("humans", "humans", 0.52)))
    first = table[0]
    assert first["threshold"] == 0.5 and first["sorted"] == 3 and first["correct"] == 2 and first["wrong"] == 1
    assert first["score"] == 1 and first["coverage"] == 1.0
    at_065 = next(r for r in table if r["threshold"] == 0.65)
    assert at_065["sorted"] == 1 and at_065["not_sure"] == 2 and at_065["score"] == 1 and at_065["accuracy"] == 1.0
    top = table[-1]
    assert top["threshold"] == 0.95 and top["sorted"] == 0 and top["accuracy"] is None and top["score"] == 0


def test_thresholds_are_the_spec_range():
    assert THRESHOLDS[0] == 0.5 and THRESHOLDS[-1] == 0.95 and len(THRESHOLDS) == 10


def test_save_and_load_threshold(tmp_path):
    ws = Workspace(tmp_path / "w")
    assert load_config(ws)["threshold"] == 0.7
    save_threshold(ws, 0.8)
    assert load_config(ws)["threshold"] == 0.8
    with pytest.raises(ValueError):
        save_threshold(ws, 1.5)
```
Append to `tests/test_cli.py`: after `train --tiny --epochs 1`, `camp threshold` exits 0 and prints "best score"; `camp threshold --set 0.8` writes `results/config.json` with 0.8; `camp threshold` before training exits 1 with "train first" and no Traceback.

- [ ] **Step 2: Push and confirm CI fails.**

- [ ] **Step 3: Implement**

`SCRIPTS/campkit/threshold.py`:
```python
"""The 'Not sure' bin: only sort a figure when the model is confident enough.

Challenge scoring: +1 right bin, -1 wrong bin, 0 for Not sure. A higher threshold
means fewer mistakes but more figures left unsorted. Pick the trade-off.
"""
import csv
import json
from pathlib import Path

from .paths import Workspace

THRESHOLDS = [round(0.50 + 0.05 * i, 2) for i in range(10)]
DEFAULT_THRESHOLD = 0.7


def read_predictions(ws: Workspace) -> list:
    path = ws.results_dir / "test_predictions.csv"
    if not path.exists():
        raise FileNotFoundError("no test predictions yet: train first (camp train)")
    with path.open(newline="", encoding="utf-8") as f:
        return list(csv.DictReader(f))


def threshold_table(rows: list) -> list:
    table = []
    for t in THRESHOLDS:
        kept = [r for r in rows if float(r["confidence"]) >= t]
        correct = sum(r["true"] == r["predicted"] for r in kept)
        wrong = len(kept) - correct
        table.append({"threshold": t, "sorted": len(kept), "not_sure": len(rows) - len(kept),
                      "correct": correct, "wrong": wrong,
                      "coverage": len(kept) / len(rows) if rows else 0.0,
                      "accuracy": correct / len(kept) if kept else None,
                      "score": correct - wrong})
    return table


def load_config(ws: Workspace) -> dict:
    path = ws.results_dir / "config.json"
    config = json.loads(path.read_text()) if path.exists() else {}
    config.setdefault("threshold", DEFAULT_THRESHOLD)
    return config


def save_threshold(ws: Workspace, t: float) -> Path:
    if not 0 < t < 1:
        raise ValueError(f"the threshold must be between 0 and 1 (got {t})")
    config = load_config(ws)
    config["threshold"] = round(float(t), 2)
    ws.results_dir.mkdir(parents=True, exist_ok=True)
    path = ws.results_dir / "config.json"
    path.write_text(json.dumps(config, indent=1))
    return path
```

`SCRIPTS/camp.py`: add `cmd_threshold` (prints `threshold  sorted  not_sure  wrong  accuracy  score`, then `best score: <t>` for the row with the highest score, ties → the higher threshold; with `--set T` calls `save_threshold` and prints `Saved threshold T`), parser `threshold` with `--set` (`type=float`). Docstring gains the command.

- [ ] **Step 4: Push and confirm CI passes.**

---

### Task 6: Export for the station, and the instructor fallback model

**Files:**
- Create: `SCRIPTS/campkit/export.py`, `tests/test_export.py`
- Modify: `SCRIPTS/camp.py`, `tests/test_cli.py`

**Interfaces:**
- Consumes: `load_config`, `CLASSES`, `IMAGE_SIZE`, `CAMP_TAG`.
- Produces: `export_model(ws) -> Path` → `results/model_for_station.zip` containing `model.keras` and `station.json` (`classes, threshold, image_size, camp_tag, team`); `FileNotFoundError("train first")` if no model. `INSTRUCTOR_MODEL_URL = f"https://github.com/RudyMartin/dsai-2026/releases/download/{CAMP_TAG}/instructor_model.keras"`; `use_instructor_model(ws, download=_download) -> Path` copies the instructor model to `results/model.keras` and writes `results/train_report.json` with `"split": "instructor"` and `"accuracy": None`; `_download(url, dest)` uses `requests.get(url, timeout=60)` and raises `ValueError` with plain words on a non-200 status. CLI: `camp export`, `camp use-instructor-model`.

- [ ] **Step 1: Write the failing tests**

`tests/test_export.py`:
```python
import json
import zipfile

import pytest

from campkit.export import export_model, use_instructor_model
from campkit.paths import Workspace


def test_export_needs_a_model(tmp_path):
    with pytest.raises(FileNotFoundError, match="train first"):
        export_model(Workspace(tmp_path / "w"))


def test_export_packs_model_and_settings(tmp_path):
    ws = Workspace(tmp_path / "w").ensure()
    (ws.results_dir / "model.keras").write_bytes(b"model-bytes")
    ws.team_file.write_text("red\n")
    z = export_model(ws)
    with zipfile.ZipFile(z) as f:
        assert sorted(f.namelist()) == ["model.keras", "station.json"]
        s = json.loads(f.read("station.json"))
    assert s["threshold"] == 0.7 and s["image_size"] == 224 and s["team"] == "red" and len(s["classes"]) == 5


def test_instructor_model_is_used_without_training(tmp_path):
    ws = Workspace(tmp_path / "w")

    def fake_download(url, dest):
        assert url.endswith("/instructor_model.keras")
        dest.write_bytes(b"instructor")

    path = use_instructor_model(ws, download=fake_download)
    assert path.read_bytes() == b"instructor"
    assert json.loads((ws.results_dir / "train_report.json").read_text())["split"] == "instructor"
```

- [ ] **Step 2: Push and confirm CI fails.**

- [ ] **Step 3: Implement**

`SCRIPTS/campkit/export.py`:
```python
"""camp export — pack the team's model for the sorter station.
camp use-instructor-model — the Day 2 fallback when training keeps failing."""
import json
import zipfile
from pathlib import Path

from . import CAMP_TAG
from .dataset import IMAGE_SIZE
from .paths import CLASSES, Workspace
from .threshold import load_config

INSTRUCTOR_MODEL_URL = f"https://github.com/RudyMartin/dsai-2026/releases/download/{CAMP_TAG}/instructor_model.keras"


def export_model(ws: Workspace) -> Path:
    model = ws.results_dir / "model.keras"
    if not model.exists():
        raise FileNotFoundError("no model yet: train first (camp train)")
    team = ws.team_file.read_text().strip() if ws.team_file.exists() else ""
    station = {"classes": list(CLASSES), "threshold": load_config(ws)["threshold"],
               "image_size": IMAGE_SIZE, "camp_tag": CAMP_TAG, "team": team}
    out = ws.results_dir / "model_for_station.zip"
    with zipfile.ZipFile(out, "w", zipfile.ZIP_DEFLATED) as z:
        z.write(model, "model.keras")
        z.writestr("station.json", json.dumps(station, indent=1))
    return out


def _download(url: str, dest: Path) -> None:
    import requests
    r = requests.get(url, timeout=60)
    if r.status_code != 200:
        raise ValueError(f"could not download the instructor model (status {r.status_code}); ask an instructor")
    dest.write_bytes(r.content)


def use_instructor_model(ws: Workspace, download=_download) -> Path:
    ws.ensure()
    dest = ws.results_dir / "model.keras"
    download(INSTRUCTOR_MODEL_URL, dest)
    (ws.results_dir / "train_report.json").write_text(json.dumps(
        {"accuracy": None, "split": "instructor", "classes": list(CLASSES), "camp_tag": CAMP_TAG}, indent=1))
    return dest
```
`SCRIPTS/camp.py`: `cmd_export` prints `Saved: <zip> — give this file to your instructor for the sorter station`; `cmd_use_instructor_model` prints `Using the instructor's model. Next: camp export (the station uses threshold 0.7; camp threshold needs a model you trained yourself)` (the threshold shown is the saved one, 0.7 by default); both parsers; docstring updated. CLI test: `camp export` before training exits 1 with "train first", no Traceback; after `train --tiny`, `camp export` exits 0 and the zip exists.

- [ ] **Step 4: Push and confirm CI passes.**

---

### Task 7: The Day 2 notebooks

**Files:**
- Modify: `INSTRUCTOR/build_notebooks.py`, `tests/test_notebooks.py`
- Create (generated): `NOTEBOOKS/day2_train.ipynb`, `NOTEBOOKS/day2_stretch_leakage.ipynb`, `NOTEBOOKS/day2_python101_part2.ipynb`

**Interfaces:**
- Consumes: `campkit.CAMP_TAG`; commands from Tasks 4–6.
- Produces: `RELEASE_TAG = CAMP_TAG` (builder imports it from `SCRIPTS/campkit/__init__.py` by reading the file with a regex, so the builder needs no `sys.path` tricks); three notebooks registered in `NOTEBOOKS`.

- [ ] **Step 1: Write the failing tests** (append to `tests/test_notebooks.py`):
```python
STEP_NOTEBOOKS = ["day1_photos_and_check.ipynb", "day2_train.ipynb", "day2_stretch_leakage.ipynb"]


def test_release_tag_matches_campkit():
    import re
    text = (ROOT / "SCRIPTS" / "campkit" / "__init__.py").read_text()
    assert bn.RELEASE_TAG == re.search(r'CAMP_TAG = "([^"]+)"', text).group(1)


def test_step_notebooks_have_three_code_cells(tmp_path):
    bn.main(tmp_path)
    for name in STEP_NOTEBOOKS:
        code = [c for c in json.loads((tmp_path / name).read_text())["cells"] if c["cell_type"] == "code"]
        assert len(code) == 3, name


def test_day2_notebooks_load_yesterdays_work(tmp_path):
    bn.main(tmp_path)
    for name in ["day2_train.ipynb", "day2_stretch_leakage.ipynb", "day2_python101_part2.ipynb"]:
        first = "".join(json.loads((tmp_path / name).read_text())["cells"][0]["source"])
        assert "camp.py load" in first and "REPLACE = False" in first, name


def test_day2_train_offers_the_instructor_fallback(tmp_path):
    bn.main(tmp_path)
    step = "".join(json.loads((tmp_path / "day2_train.ipynb").read_text())["cells"][2]["source"])
    assert "USE_INSTRUCTOR_MODEL = False  # ✏️ change me" in step
    assert "camp.py use-instructor-model" in step and "camp.py train" in step
```
(`json`, `ROOT` and `bn` already exist in that file; the existing per-notebook rules — first cell is Run me first, no Drive/Secrets, change-me markers on code lines — apply to the new notebooks automatically because those tests loop over every notebook. Adjust the existing 3-cell test to use `STEP_NOTEBOOKS` rather than duplicating it.)

- [ ] **Step 2: Push and confirm CI fails.**

- [ ] **Step 3: Implement** in `INSTRUCTOR/build_notebooks.py`:

```python
import re
RELEASE_TAG = re.search(r'CAMP_TAG = "([^"]+)"',
                        (Path(__file__).resolve().parent.parent / "SCRIPTS" / "campkit" / "__init__.py")
                        .read_text()).group(1)
```

`day2_train.ipynb`:
```python
DAY2_TRAIN = [
    ("code", run_me_first(load_work=True)),
    ("markdown", "# Day 2 — Train your model\n"
                 "Cell 2 trains for a few minutes on the normal (CPU) runtime — no settings to change. "
                 "Cell 3 shows how it did on figures it has **never seen**."),
    ("code",
     "# 🧠 Run this step — check the data, then train\n"
     "EPOCHS = 10  # ✏️ change me: more epochs = longer training (it stops early if it stops improving)\n"
     "USE_INSTRUCTOR_MODEL = False  # ✏️ change me: True only if your training keeps failing\n"
     "if USE_INSTRUCTOR_MODEL:\n"
     "    !python SCRIPTS/camp.py use-instructor-model\n"
     "else:\n"
     "    !python SCRIPTS/camp.py check && python SCRIPTS/camp.py train --epochs {EPOCHS}\n"),
    ("code",
     "# 📊 See the result — the confusion matrix, then save your work\n"
     "import os\n"
     "from IPython.display import Image, display\n"
     "chart = '/content/work/results/confusion.png'\n"
     "if os.path.exists(chart):\n"
     "    display(Image(chart))\n"
     "else:\n"
     "    print('No chart yet: run cell 2 first.')\n"
     + SAVE_CELL),
]
```

`day2_stretch_leakage.ipynb` (Stretch goal: the leakage trap):
```python
DAY2_LEAKAGE = [
    ("code", run_me_first(load_work=True)),
    ("markdown", "# Day 2 stretch — the leakage trap\n"
                 "Train once more, but split by **photo** instead of by figure. The same figure can then be in "
                 "training AND test. Compare the two scores and explain the gap."),
    ("code",
     "# 🧪 Run this step — train with the wrong (photo) split\n"
     "EPOCHS = 10  # ✏️ change me\n"
     "!python SCRIPTS/camp.py train --epochs {EPOCHS} --by-photo\n"),
    ("code",
     "# 🔍 See the result — figure split vs photo split\n"
     "import json, os\n"
     "def score(path):\n"
     "    return json.load(open(path))['accuracy'] if os.path.exists(path) else None\n"
     "fair = score('/content/work/results/train_report.json')\n"
     "leaky = score('/content/work/results/by_photo/train_report.json')\n"
     "print('Split by figure (fair):', 'train first in day2_train' if fair is None else f'{fair:.0%}')\n"
     "print('Split by photo (leaky):', 'run cell 2' if leaky is None else f'{leaky:.0%}')\n"
     "# 👉 try it: why is the photo split's score higher? Which number would you trust on Day 5?\n"
     + SAVE_CELL),
]
```

`day2_python101_part2.ipynb` (Appendix A topics 10–13; lesson notebook, not a 3-cell step notebook):
```python
PY101_PART2 = [
    ("code", run_me_first(load_work=True)),
    ("markdown", "# Day 2 — Python 101, part 2\nRun each cell, read what it prints, then do the 👉 try it."),
    ("markdown", "## 10. NumPy arrays and shapes — a photo is a grid of numbers"),
    ("code",
     "import sys; sys.path.insert(0, 'SCRIPTS')\n"
     "import glob\n"
     "from campkit.dataset import square_and_resize\n"
     "photo = sorted(glob.glob('/content/work/photos/*/*.jpg'))[0]\n"
     "pixels = square_and_resize(photo)\n"
     "print(photo)\n"
     "print('shape:', pixels.shape)   # (height, width, red/green/blue)\n"
     "print('top-left pixel:', pixels[0, 0])\n"
     "# 👉 try it: print the pixel in the middle, pixels[112, 112]\n"),
    ("markdown", "## 11. Plotting with matplotlib"),
    ("code",
     "import pandas as pd\n"
     "import matplotlib.pyplot as plt\n"
     "figs = pd.read_csv('/content/work/figures.csv')\n"
     "counts = figs['class'].value_counts()\n"
     "counts.plot(kind='bar', title='Photos per class')\n"
     "plt.show()\n"
     "# 👉 try it: count figures instead of photos with figs.groupby('class')['figure_id'].nunique()\n"),
    ("markdown", "## 12. Using a library: model.predict"),
    ("code",
     "import os\n"
     "import keras\n"
     "from campkit.paths import CLASSES\n"
     "model_path = '/content/work/results/model.keras'\n"
     "if os.path.exists(model_path):\n"
     "    model = keras.models.load_model(model_path)\n"
     "    probs = model.predict(pixels[None], verbose=0)[0]\n"
     "    for name, p in zip(CLASSES, probs):\n"
     "        print(f'{name:<10} {p:.0%}')\n"
     "else:\n"
     "    print('No model yet: run day2_train first and load its team_work.zip here.')\n"),
    ("markdown", "## 13. Reading errors (tracebacks) — read the LAST line first"),
    ("code",
     "for broken in ['bins[9]', 'prices[\"sw9999\"]', 'int(\"ten\")']:\n"
     "    bins = ['droids', 'helmets']; prices = {'sw1244': 6.0}\n"
     "    try:\n"
     "        eval(broken)\n"
     "    except Exception as e:\n"
     "        print(f'{broken:<20} -> {type(e).__name__}: {e}')\n"
     "# 👉 try it: which error means 'that key is not in the dictionary'?\n"),
]
```
Register: `"day2_train.ipynb": DAY2_TRAIN, "day2_stretch_leakage.ipynb": DAY2_LEAKAGE, "day2_python101_part2.ipynb": PY101_PART2`.

- [ ] **Step 4: Regenerate notebooks** via the CI `notebooks` artifact (copy over `NOTEBOOKS/`, including the Day 1 notebooks, whose `TAG` now reads `v2026.1`); push; CI fully passes.

---

### Task 8: Starter smoke training, instructor model, release v2026.1

**Files:**
- Create: `.github/workflows/train-smoke.yml`, `docs/superpowers/plans/plan2-colab-smoke.md` (result record)

- [ ] **Step 1: Smoke workflow** (spec §9: the trainer on the starter set finishes on Colab-like hardware in under 10 minutes and beats chance, 20%):
```yaml
name: train-smoke
permissions:
  contents: read
on:
  workflow_dispatch:
  push:
    branches: [main]
    tags: ["v*"]
jobs:
  instructor-model:
    runs-on: ubuntu-latest
    timeout-minutes: 20
    steps:
      - uses: actions/checkout@v4
      - uses: actions/setup-python@v5
        with:
          python-version: "3.13"
          cache: pip
          cache-dependency-path: requirements*.txt
      - run: pip install -r requirements.txt
      - name: Train the instructor model (starter + web photos), scored on the frozen test set
        run: |
          set -o pipefail
          python SCRIPTS/camp.py --work /tmp/w setup --team instructor
          python SCRIPTS/camp.py --work /tmp/w add-web-photos
          python SCRIPTS/camp.py --work /tmp/w check
          start=$SECONDS
          python SCRIPTS/camp.py --work /tmp/w train --epochs 40 --patience 5 --test-set DATA/test_set.csv 2>&1 | tee /tmp/train.log
          echo $((SECONDS - start)) > /tmp/train_seconds
      - name: Must beat chance (20%) on balanced accuracy, test all 20 photos, and finish within 10 minutes
        run: |
          python -c "
          import json
          r = json.load(open('/tmp/w/results/train_report.json'))
          print('balanced_accuracy', r['balanced_accuracy'])
          for c, v in r['per_class'].items():
              print(f'  {c} accuracy', v)
          print('n_train', r['n_train'], 'n_val', r['n_val'], 'n_test', r['n_test'], 'n_dropped', r['n_dropped'])
          print('epochs_run', r['epochs_run'], 'patience', r['patience'], 'class_weights', r['class_weights'])
          print('last epoch', open('/tmp/w/results/history.csv').read().splitlines()[-1])
          assert r['test_set'] is True
          assert r['balanced_accuracy'] > 0.2
          assert r['n_test'] == 20, r['n_test']
          "
          echo "seconds: $(cat /tmp/train_seconds)"
          test "$(cat /tmp/train_seconds)" -lt 600
      - run: cp /tmp/w/results/model.keras /tmp/instructor_model.keras
      - uses: actions/upload-artifact@v4
        with:
          name: instructor_model
          path: |
            /tmp/instructor_model.keras
            /tmp/w/results/train_report.json
            /tmp/w/results/confusion.png
            /tmp/w/results/test_predictions.csv
            /tmp/w/results/history.csv
            /tmp/train.log
```
The instructor model trains on the starter set plus the open-licensed web photos (`add-web-photos`, de-duplicated by image content) and is scored on the frozen, balanced test set (`DATA/test_set.csv`, 4 figures per class, built by the `tests` workflow's `test_set` artifact). The artifact `instructor_model` holds `instructor_model.keras` and `w/results/` (`train_report.json`, `confusion.png`, `test_predictions.csv`, `history.csv`) and `train.log`.

`workflow_dispatch` only works once the file is on the default branch, so to smoke-test on a branch before merging: add the branch to `push: branches:` in a separate commit ("ci: temporary <branch> trigger for the final smoke"), push, confirm success and record balanced accuracy, per-class accuracy, n_test and seconds, then remove it in its own commit ("ci: remove the temporary <branch> trigger").

- [ ] **Step 2: Release checklist** (after review and the owner's go)
1. Merge the PR (`gh pr merge <n> --merge`).
2. Wait for `tests` and `train-smoke` to pass on the merge SHA:
   `git switch main && git pull --ff-only && SHA=$(git rev-parse HEAD)`, then `gh run list --commit "$SHA" --json databaseId,workflowName,event,status,conclusion` and `gh run watch <id> --exit-status` for each.
3. Read that run's `train_report.json` (`gh run download <id> -n instructor_model -D /tmp/im`, then `/tmp/im/w/results/train_report.json`): `n_test` must be 20; note `balanced_accuracy` and `per_class`.
4. Re-check the pins in `requirements.txt` against [googlecolab/backend-info](https://github.com/googlecolab/backend-info) (`pip-freeze.gpu.txt`); a mismatch means a new pin PR first, not a tag.
5. Tag that SHA: `git tag -a v2026.1 "$SHA" -m "Plan 2: training (Day 2)" && git push origin v2026.1`.
6. Pick the instructor-model run by commit, event push and status success (not "the latest run on main"):
   `RUN=$(gh run list --workflow train-smoke.yml --commit "$SHA" --event push --status success --limit 1 --json databaseId --jq '.[0].databaseId')`, then `gh run download "$RUN" -n instructor_model -D /tmp/im && cd /tmp/im && cp w/results/train_report.json .`
7. `gh release create v2026.1 instructor_model.keras train_report.json --verify-tag --title "v2026.1 — Day 2 training" --notes "<honest notes>"`. The notes say what it was trained on (the starter set plus the open-licensed web photos, de-duplicated by image content; the frozen test set's 20 photos held out by figure), its balanced accuracy and per-class accuracy on the frozen test set, and that droids is the weak class (a team should not expect the fallback to sort droids well).

Then confirm `INSTRUCTOR_MODEL_URL` resolves: `curl -sIL https://github.com/RudyMartin/dsai-2026/releases/download/v2026.1/instructor_model.keras | grep -m1 -E "^HTTP/.* 200"`.

- [ ] **Step 3: Colab smoke test (owner or instructor)** — open each Day 2 notebook from the tag, load a Day 1 `team_work.zip`:
1. `day2_train`: cell 1 shows no pip `ERROR` and no restart prompt; cell 2 trains on the default CPU runtime in under 10 minutes and prints a test accuracy; cell 3 shows the confusion matrix and downloads the zip.
2. `USE_INSTRUCTOR_MODEL = True` path: cell 2 prints "Using the instructor's model".
3. `day2_stretch_leakage`: prints both scores.
4. `day2_python101_part2`: every cell runs.
5. Re-run cell 1 after a runtime restart: works; with `REPLACE = False` it refuses politely when work is loaded.
Record results in `docs/superpowers/plans/plan2-colab-smoke.md`.

---

## Self-review against the spec

| Spec requirement | Task |
|---|---|
| `camp train` → model, accuracy, confusion matrix (Day 2 floor) | 4 |
| Leakage trap: split-by-photo vs split-by-figure (Day 2 stretch) | 2, 4, 7 |
| `camp threshold`: coverage vs accuracy for 0.5–0.95, chosen threshold saved (Day 3 floor uses it) | 5 |
| `camp export` → station zip | 6 |
| Day 2 fallback: pre-trained instructor model | 6, 8 |
| Trainer smoke test: starter set, < 10 min, beats chance | 8 |
| Pinned environment, Colab CPU runtime, no menu settings | 2, 7 |
| 3-cell notebooks, no Drive/Secrets, change-me discipline | 7 (existing tests) |
| Python 101 topics 10–13 | 7 |
| Plan 1 deferred items; starter ids reserved (owner decision) | 1 |
| Day 3 threshold notebook, prices, tracks, station, scoring | later plans (3–6) |

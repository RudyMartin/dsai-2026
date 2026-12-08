# Plan 1 — Camp Foundation + Day 1 Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Build the `camp` program's foundation (workspace, `figures.csv`, adding photos, checking + by-figure split, saving/loading team work, setup with the starter set) and the two Day 1 Colab notebooks, so a team can go from phone photos to a clean, split dataset in Colab.

**Architecture:** One command-line program, `SCRIPTS/camp.py`, built on a small package `SCRIPTS/campkit/` (one module per responsibility). Students never run it directly on their machines: thin 3-cell Colab notebooks clone the repo at a release tag, install pinned packages and call `camp` commands. Notebooks are generated from one builder so the shared "Run me first" cell never drifts.

**Tech Stack:** Python 3.12 (Colab runtime), Pillow, pandas-free stdlib CSV, pytest, GitHub Actions, Colab.

**Spec:** `docs/superpowers/specs/2026-12-08-sorting-legos-challenge-design.md` (rev 3). This plan covers Section 2 (classes, `figures.csv`, split rule, image rules), Section 4 (environment; commands `setup`, `add-photos`, `check`, plus work save/load), Section 6b (first API lesson) and Appendix A (Python 101). Later plans: (2) train/threshold/export, (3) sorter station + `live`/`sort`, (4) prices + tracks T1–T4, (5) score/leaderboard/charts, (6) instructor tools (Rebrickable, eBay).

## Global Constraints

- Classes, exactly and in this order: `droids`, `helmets`, `jedi_sith`, `aliens`, `humans`.
- `figures.csv` columns, exactly: `photo, figure_id, class, source, team, sw_id, notes`; `source` is one of `starter|team|lot|gem`.
- Train/test is split **by `figure_id`, never by photo**; no figure may appear on both sides.
- Images are stored as upright (EXIF rotation applied), RGB `.jpg`, full resolution.
- Only Rudy's and students' own photos are committed. BrickLink/eBay images are never copied.
- Students install nothing and handle no keys, tokens or secrets. Notebooks: no Google Drive mounting, no Secrets panel, no menu settings. Students edit only lines marked `# ✏️ change me`.
- Every notebook's first cell clones the repo **at a fixed release tag** and installs `requirements.txt` with **exact** versions (`==`).
- Python dependencies for students: standard library, requests, pandas, NumPy, matplotlib, Pillow (Keras arrives in Plan 2).
- **Tests do not run on Rudy's Mac** (standing rule: never execute Python on this machine). They run in GitHub Actions. "Run the test" in each task means: commit, push the task branch, and read the CI result (`gh run watch`, `gh run view --log-failed`). Never run `python`/`pytest` locally.
- Commits: `git -c user.name="Rudy Martin" -c user.email=realrudymartin@gmail.com commit ...`, message ending with the `Co-Authored-By` line. Work on branch `plan1-foundation`; merge by PR.

**Prerequisite (Rudy's decision, before Task 1):** the repo must exist on GitHub for CI, and must be **public** (or the release zip public) for Colab to clone it without credentials. Until then, tasks can be written but not tested.

---

## File structure

| File | Responsibility |
|---|---|
| `requirements.txt` | exact student/station package pins |
| `requirements-dev.txt` | `-r requirements.txt` + pytest |
| `.github/workflows/tests.yml` | CI: install pins, run pytest |
| `SCRIPTS/campkit/__init__.py` | package marker, version string |
| `SCRIPTS/campkit/paths.py` | `CLASSES`, `Workspace` (folder layout of a team's work) |
| `SCRIPTS/campkit/figures.py` | read/write/append `figures.csv` |
| `SCRIPTS/campkit/photos.py` | `add_photos`: normalise images, name them, record rows |
| `SCRIPTS/campkit/check.py` | `check`: problems, counts, by-figure split, `results/split.csv` |
| `SCRIPTS/campkit/workzip.py` | `save_work` / `load_work` (one team zip) |
| `SCRIPTS/campkit/setup.py` | `setup`: workspace, starter set, team name, version check |
| `SCRIPTS/camp.py` | the command-line front end |
| `INSTRUCTOR/build_notebooks.py` | generates every notebook from one shared first cell |
| `NOTEBOOKS/day1_python101_and_api.ipynb` | Python 101 + first API lesson (generated) |
| `NOTEBOOKS/day1_photos_and_check.ipynb` | 3-cell: add photos, check (generated) |
| `DATA/starter/<class>/*.jpg`, `DATA/starter/figures.csv` | the starter set |
| `tests/conftest.py` | puts `SCRIPTS` on the path; image-making helper |
| `tests/test_*.py` | one test file per module |

---

### Task 1: Scaffold, pins, CI and the workspace

**Files:**
- Create: `requirements.txt`, `requirements-dev.txt`, `.github/workflows/tests.yml`, `SCRIPTS/campkit/__init__.py`, `SCRIPTS/campkit/paths.py`, `tests/conftest.py`, `tests/test_paths.py`

**Interfaces:**
- Produces: `campkit.paths.CLASSES: tuple[str, ...]`; `campkit.paths.Workspace(root: Path)` with properties `photos_dir`, `figures_csv`, `results_dir`, `team_file`, methods `class_dir(cls: str) -> Path` (raises `ValueError` on unknown class) and `ensure() -> Workspace`. Test helper `tests.conftest.make_image(path: Path, size=(40, 20), orientation: int | None = None) -> Path`.

- [ ] **Step 1: Create the branch and the pins**

```bash
git switch -c plan1-foundation
```

`requirements.txt`:
```
requests==2.32.3
numpy==1.26.4
pandas==2.2.2
matplotlib==3.9.2
Pillow==10.4.0
```

`requirements-dev.txt`:
```
-r requirements.txt
pytest==8.3.3
```

`.github/workflows/tests.yml`:
```yaml
name: tests
on:
  push:
  pull_request:
jobs:
  test:
    runs-on: ubuntu-latest
    steps:
      - uses: actions/checkout@v4
      - uses: actions/setup-python@v5
        with:
          python-version: "3.12"
      - run: pip install -r requirements-dev.txt
      - run: pytest -q
```

- [ ] **Step 2: Write the failing test**

`tests/conftest.py`:
```python
import sys
from pathlib import Path

from PIL import Image

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "SCRIPTS"))


def make_image(path: Path, size=(40, 20), orientation=None, fmt="JPEG") -> Path:
    """Write a small solid image; optionally tag it with an EXIF orientation."""
    path.parent.mkdir(parents=True, exist_ok=True)
    img = Image.new("RGB", size, (200, 30, 30))
    if orientation is None:
        img.save(path, fmt)
    else:
        exif = img.getexif()
        exif[0x0112] = orientation
        img.save(path, fmt, exif=exif)
    return path
```

`tests/test_paths.py`:
```python
import pytest

from campkit.paths import CLASSES, Workspace


def test_classes_are_the_five_in_spec_order():
    assert CLASSES == ("droids", "helmets", "jedi_sith", "aliens", "humans")


def test_ensure_creates_class_folders_and_results(tmp_path):
    ws = Workspace(tmp_path / "work").ensure()
    for cls in CLASSES:
        assert ws.class_dir(cls).is_dir()
    assert ws.results_dir.is_dir()
    assert ws.figures_csv == tmp_path / "work" / "figures.csv"
    assert ws.team_file == tmp_path / "work" / "team.txt"


def test_unknown_class_is_rejected_with_the_valid_list(tmp_path):
    with pytest.raises(ValueError, match="droids, helmets, jedi_sith, aliens, humans"):
        Workspace(tmp_path).class_dir("wookiees")
```

- [ ] **Step 3: Push and confirm CI fails**

```bash
git add requirements.txt requirements-dev.txt .github tests
git -c user.name="Rudy Martin" -c user.email=realrudymartin@gmail.com commit -m "test: workspace layout"
git push -u origin plan1-foundation && gh run watch --exit-status
```
Expected: FAIL — `ModuleNotFoundError: No module named 'campkit'`.

- [ ] **Step 4: Implement**

`SCRIPTS/campkit/__init__.py`:
```python
"""campkit — the parts behind the `camp` command (dsai_2026 Sorting LEGOs Challenge)."""

__version__ = "0.1.0"
```

`SCRIPTS/campkit/paths.py`:
```python
"""Where a team's work lives. One folder (the workspace) holds everything:

    work/
      photos/<class>/*.jpg   the team's photos, one folder per class
      figures.csv            one row per photo
      results/               anything the camp commands produce
      team.txt               the team name
"""
from dataclasses import dataclass
from pathlib import Path

CLASSES = ("droids", "helmets", "jedi_sith", "aliens", "humans")


@dataclass(frozen=True)
class Workspace:
    root: Path

    @property
    def photos_dir(self) -> Path:
        return self.root / "photos"

    @property
    def figures_csv(self) -> Path:
        return self.root / "figures.csv"

    @property
    def results_dir(self) -> Path:
        return self.root / "results"

    @property
    def team_file(self) -> Path:
        return self.root / "team.txt"

    def class_dir(self, cls: str) -> Path:
        if cls not in CLASSES:
            raise ValueError(f"unknown class {cls!r}; use one of: {', '.join(CLASSES)}")
        return self.photos_dir / cls

    def ensure(self) -> "Workspace":
        for cls in CLASSES:
            self.class_dir(cls).mkdir(parents=True, exist_ok=True)
        self.results_dir.mkdir(parents=True, exist_ok=True)
        return self
```

- [ ] **Step 5: Push and confirm CI passes**

```bash
git add SCRIPTS
git -c user.name="Rudy Martin" -c user.email=realrudymartin@gmail.com commit -m "feat: workspace layout and pinned requirements

Co-Authored-By: Claude Opus 5.5 <noreply@anthropic.com>"
git push && gh run watch --exit-status
```
Expected: PASS (3 tests).

---

### Task 2: `figures.csv` read / write / append

**Files:**
- Create: `SCRIPTS/campkit/figures.py`, `tests/test_figures.py`

**Interfaces:**
- Produces: `COLUMNS: list[str]`; `SOURCES: tuple[str, ...]`; `read_figures(path: Path) -> list[dict[str, str]]` (missing file → `[]`; missing columns → `ValueError` naming them); `write_figures(path: Path, rows: list[dict]) -> None`; `append_figures(path: Path, rows: list[dict]) -> None`.

- [ ] **Step 1: Write the failing test**

`tests/test_figures.py`:
```python
import pytest

from campkit.figures import COLUMNS, SOURCES, append_figures, read_figures, write_figures


def row(photo, fid="F001", cls="droids"):
    return {"photo": photo, "figure_id": fid, "class": cls, "source": "team", "team": "red"}


def test_columns_match_spec():
    assert COLUMNS == ["photo", "figure_id", "class", "source", "team", "sw_id", "notes"]
    assert SOURCES == ("starter", "team", "lot", "gem")


def test_missing_file_reads_as_empty(tmp_path):
    assert read_figures(tmp_path / "figures.csv") == []


def test_round_trip_fills_missing_columns_with_blank(tmp_path):
    p = tmp_path / "figures.csv"
    write_figures(p, [row("photos/droids/a.jpg")])
    rows = read_figures(p)
    assert rows == [{"photo": "photos/droids/a.jpg", "figure_id": "F001", "class": "droids",
                     "source": "team", "team": "red", "sw_id": "", "notes": ""}]


def test_append_keeps_existing_rows(tmp_path):
    p = tmp_path / "figures.csv"
    write_figures(p, [row("a.jpg")])
    append_figures(p, [row("b.jpg", "F002")])
    assert [r["photo"] for r in read_figures(p)] == ["a.jpg", "b.jpg"]


def test_missing_columns_are_named(tmp_path):
    p = tmp_path / "figures.csv"
    p.write_text("photo,class\na.jpg,droids\n")
    with pytest.raises(ValueError, match="figure_id"):
        read_figures(p)
```

- [ ] **Step 2: Push and confirm CI fails**

```bash
git add tests/test_figures.py
git -c user.name="Rudy Martin" -c user.email=realrudymartin@gmail.com commit -m "test: figures.csv"
git push && gh run watch --exit-status
```
Expected: FAIL — `No module named 'campkit.figures'`.

- [ ] **Step 3: Implement**

`SCRIPTS/campkit/figures.py`:
```python
"""figures.csv — one row per photo: which physical figure it shows and its class.

figure_id names a physical figure (e.g. F017). Every photo of the same figure
shares one figure_id, which is what keeps the train/test split honest.
"""
import csv
from pathlib import Path

COLUMNS = ["photo", "figure_id", "class", "source", "team", "sw_id", "notes"]
SOURCES = ("starter", "team", "lot", "gem")


def read_figures(path: Path) -> list[dict]:
    if not path.exists():
        return []
    with path.open(newline="", encoding="utf-8") as f:
        reader = csv.DictReader(f)
        missing = [c for c in COLUMNS if c not in (reader.fieldnames or [])]
        if missing:
            raise ValueError(f"{path.name} is missing columns: {', '.join(missing)}")
        return [{c: (r.get(c) or "").strip() for c in COLUMNS} for r in reader]


def write_figures(path: Path, rows: list[dict]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=COLUMNS)
        writer.writeheader()
        for r in rows:
            writer.writerow({c: r.get(c, "") for c in COLUMNS})


def append_figures(path: Path, rows: list[dict]) -> None:
    write_figures(path, read_figures(path) + list(rows))
```

- [ ] **Step 4: Push and confirm CI passes**

```bash
git add SCRIPTS/campkit/figures.py
git -c user.name="Rudy Martin" -c user.email=realrudymartin@gmail.com commit -m "feat: figures.csv read/write/append

Co-Authored-By: Claude Opus 5.5 <noreply@anthropic.com>"
git push && gh run watch --exit-status
```
Expected: PASS.

---

### Task 3: Adding photos

**Files:**
- Create: `SCRIPTS/campkit/photos.py`, `tests/test_photos.py`

**Interfaces:**
- Consumes: `Workspace`, `CLASSES` (Task 1); `read_figures`, `append_figures` (Task 2).
- Produces: `IMAGE_SUFFIXES: set[str]`; `AddResult(added: list[str], skipped: list[str])`; `add_photos(ws: Workspace, sources: list[Path], figure_id: str, cls: str, team: str, source: str = "team") -> AddResult`. Saved names are `{team}_{figure_id}_{n:03d}.jpg`; `photo` column holds `photos/<class>/<name>`.

- [ ] **Step 1: Write the failing test**

`tests/test_photos.py`:
```python
import pytest
from PIL import Image

from campkit.figures import read_figures
from campkit.paths import Workspace
from campkit.photos import add_photos
from conftest import make_image


def test_adds_upright_rgb_jpgs_and_records_rows(tmp_path):
    ws = Workspace(tmp_path / "work")
    src = make_image(tmp_path / "in" / "IMG_1.jpg", size=(40, 20), orientation=6)  # stored sideways
    res = add_photos(ws, [src], figure_id="F017", cls="droids", team="red")
    assert res.added == ["photos/droids/red_F017_001.jpg"]
    with Image.open(ws.root / res.added[0]) as img:
        assert img.size == (20, 40)          # rotation baked in
        assert img.mode == "RGB"
        assert img.getexif().get(0x0112) in (None, 1)
    (r,) = read_figures(ws.figures_csv)
    assert (r["figure_id"], r["class"], r["source"], r["team"]) == ("F017", "droids", "team", "red")


def test_png_with_transparency_becomes_rgb_jpg(tmp_path):
    ws = Workspace(tmp_path / "work")
    p = tmp_path / "in" / "a.png"
    p.parent.mkdir(parents=True)
    Image.new("RGBA", (10, 10), (0, 0, 0, 0)).save(p)
    res = add_photos(ws, [p], "F001", "humans", "blue")
    with Image.open(ws.root / res.added[0]) as img:
        assert img.mode == "RGB"


def test_numbering_continues_and_never_overwrites(tmp_path):
    ws = Workspace(tmp_path / "work")
    a = make_image(tmp_path / "in" / "a.jpg")
    b = make_image(tmp_path / "in" / "b.jpg")
    add_photos(ws, [a], "F001", "aliens", "red")
    res = add_photos(ws, [b], "F001", "aliens", "red")
    assert res.added == ["photos/aliens/red_F001_002.jpg"]
    assert len(read_figures(ws.figures_csv)) == 2


def test_non_images_are_skipped_not_fatal(tmp_path):
    ws = Workspace(tmp_path / "work")
    bad = tmp_path / "in" / "notes.txt"
    bad.parent.mkdir(parents=True)
    bad.write_text("hello")
    broken = tmp_path / "in" / "broken.jpg"
    broken.write_bytes(b"not a jpeg")
    res = add_photos(ws, [bad, broken], "F001", "droids", "red")
    assert res.added == []
    assert sorted(res.skipped) == ["broken.jpg", "notes.txt"]


def test_bad_class_or_empty_figure_id_is_rejected(tmp_path):
    ws = Workspace(tmp_path / "work")
    a = make_image(tmp_path / "in" / "a.jpg")
    with pytest.raises(ValueError):
        add_photos(ws, [a], "F001", "wookiees", "red")
    with pytest.raises(ValueError, match="figure_id"):
        add_photos(ws, [a], "  ", "droids", "red")
```

- [ ] **Step 2: Push and confirm CI fails**

```bash
git add tests/test_photos.py
git -c user.name="Rudy Martin" -c user.email=realrudymartin@gmail.com commit -m "test: add photos"
git push && gh run watch --exit-status
```
Expected: FAIL — `No module named 'campkit.photos'`.

- [ ] **Step 3: Implement**

`SCRIPTS/campkit/photos.py`:
```python
"""Add photos of ONE physical figure to the team's work.

Every photo is turned upright (phone rotation applied), converted to RGB and
saved as a .jpg named <team>_<figure_id>_<nnn>.jpg in photos/<class>/.
"""
from dataclasses import dataclass, field
from pathlib import Path

from PIL import Image, ImageOps, UnidentifiedImageError

from .figures import append_figures, read_figures
from .paths import Workspace

IMAGE_SUFFIXES = {".jpg", ".jpeg", ".png", ".webp"}


@dataclass
class AddResult:
    added: list[str] = field(default_factory=list)
    skipped: list[str] = field(default_factory=list)


def _load_upright_rgb(path: Path) -> Image.Image:
    with Image.open(path) as img:
        img = ImageOps.exif_transpose(img)
        if img.mode in ("RGBA", "LA", "P"):
            img = img.convert("RGBA")
            background = Image.new("RGB", img.size, (255, 255, 255))
            background.paste(img, mask=img.split()[-1])
            return background
        return img.convert("RGB")


def add_photos(ws: Workspace, sources: list[Path], figure_id: str, cls: str,
               team: str, source: str = "team") -> AddResult:
    figure_id = figure_id.strip()
    if not figure_id:
        raise ValueError("figure_id is empty: give every physical figure a name like F017")
    dest = ws.ensure().class_dir(cls)          # raises ValueError for an unknown class
    taken = {r["photo"] for r in read_figures(ws.figures_csv)}
    result, rows, n = AddResult(), [], 1
    for src in sorted(Path(s) for s in sources):
        if src.suffix.lower() not in IMAGE_SUFFIXES:
            result.skipped.append(src.name)
            continue
        try:
            img = _load_upright_rgb(src)
        except (UnidentifiedImageError, OSError):
            result.skipped.append(src.name)
            continue
        while True:
            name = f"{team}_{figure_id}_{n:03d}.jpg"
            rel = f"photos/{cls}/{name}"
            n += 1
            if rel not in taken and not (dest / name).exists():
                break
        img.save(dest / name, "JPEG", quality=95)
        taken.add(rel)
        result.added.append(rel)
        rows.append({"photo": rel, "figure_id": figure_id, "class": cls,
                     "source": source, "team": team})
    append_figures(ws.figures_csv, rows)
    return result
```

- [ ] **Step 4: Push and confirm CI passes**

```bash
git add SCRIPTS/campkit/photos.py
git -c user.name="Rudy Martin" -c user.email=realrudymartin@gmail.com commit -m "feat: add photos (upright RGB jpg, safe numbering)

Co-Authored-By: Claude Opus 5.5 <noreply@anthropic.com>"
git push && gh run watch --exit-status
```
Expected: PASS.

---

### Task 4: Check and the by-figure split

**Files:**
- Create: `SCRIPTS/campkit/check.py`, `tests/test_check.py`

**Interfaces:**
- Consumes: `Workspace`, `CLASSES`; `read_figures`.
- Produces: `CheckReport(photos_per_class: dict[str, int], figures_per_class: dict[str, int], problems: list[str], split: dict[str, str])` with property `ok: bool`; `assign_split(figures_by_class: dict[str, list[str]], test_share: float = 0.2) -> dict[str, str]`; `check(ws: Workspace) -> CheckReport`, which also writes `results/split.csv` (columns `photo, figure_id, class, split`).

- [ ] **Step 1: Write the failing test**

`tests/test_check.py`:
```python
import csv

from campkit.check import assign_split, check
from campkit.figures import write_figures
from campkit.paths import Workspace
from campkit.photos import add_photos
from conftest import make_image


def team_with(tmp_path, plan):
    """plan: {class: {figure_id: photo_count}}"""
    ws = Workspace(tmp_path / "work")
    i = 0
    for cls, figs in plan.items():
        for fid, n in figs.items():
            srcs = [make_image(tmp_path / "in" / f"{(i := i + 1)}.jpg") for _ in range(n)]
            add_photos(ws, srcs, fid, cls, "red")
    return ws


def test_split_is_by_figure_and_every_class_gets_a_test_figure():
    split = assign_split({"droids": ["F1", "F2", "F3", "F4", "F5"], "aliens": ["A1", "A2"]})
    assert set(split) == {"F1", "F2", "F3", "F4", "F5", "A1", "A2"}
    assert [split[f] for f in ["A1", "A2"]].count("test") == 1
    assert [split[f] for f in ["F1", "F2", "F3", "F4", "F5"]].count("test") == 1


def test_split_is_stable():
    figs = {"droids": [f"F{i}" for i in range(20)]}
    assert assign_split(figs) == assign_split(figs)


def test_clean_team_passes_and_writes_split_csv(tmp_path):
    ws = team_with(tmp_path, {"droids": {"F1": 2, "F2": 2}, "aliens": {"A1": 1, "A2": 1}})
    report = check(ws)
    assert report.ok, report.problems
    assert report.photos_per_class["droids"] == 4
    assert report.figures_per_class["aliens"] == 2
    with (ws.results_dir / "split.csv").open() as f:
        rows = list(csv.DictReader(f))
    assert len(rows) == 6
    by_fig = {}
    for r in rows:
        by_fig.setdefault(r["figure_id"], set()).add(r["split"])
    assert all(len(s) == 1 for s in by_fig.values())   # no figure on both sides


def test_problems_are_reported_in_plain_words(tmp_path):
    ws = team_with(tmp_path, {"droids": {"F1": 1}})
    stray = make_image(ws.class_dir("humans") / "stray.jpg")
    rows = [
        {"photo": "photos/droids/red_F1_001.jpg", "figure_id": "F1", "class": "droids", "source": "team"},
        {"photo": "photos/droids/missing.jpg", "figure_id": "F9", "class": "droids", "source": "team"},
        {"photo": "photos/aliens/x.jpg", "figure_id": "F1", "class": "aliens", "source": "team"},
        {"photo": "photos/droids/y.jpg", "figure_id": "F5", "class": "wookiees", "source": "team"},
    ]
    write_figures(ws.figures_csv, rows)
    problems = "\n".join(check(ws).problems)
    assert "photo not found: photos/droids/missing.jpg" in problems
    assert "unknown class 'wookiees'" in problems
    assert "figure F1 is labelled as more than one class" in problems
    assert "not in figures.csv: photos/humans/stray.jpg" in problems
    assert "helmets has fewer than 2 figures" in problems
```

- [ ] **Step 2: Push and confirm CI fails**

```bash
git add tests/test_check.py
git -c user.name="Rudy Martin" -c user.email=realrudymartin@gmail.com commit -m "test: check and by-figure split"
git push && gh run watch --exit-status
```
Expected: FAIL — `No module named 'campkit.check'`.

- [ ] **Step 3: Implement**

`SCRIPTS/campkit/check.py`:
```python
"""camp check — is the team's data ready to train on?

Lists problems in plain words, counts photos and figures per class, and splits
the data into train and test BY FIGURE (all photos of one figure stay together).
The split is written to results/split.csv.
"""
import csv
import hashlib
from dataclasses import dataclass, field

from PIL import Image, UnidentifiedImageError

from .figures import read_figures
from .paths import CLASSES, Workspace


@dataclass
class CheckReport:
    photos_per_class: dict = field(default_factory=dict)
    figures_per_class: dict = field(default_factory=dict)
    problems: list = field(default_factory=list)
    split: dict = field(default_factory=dict)

    @property
    def ok(self) -> bool:
        return not self.problems


def _stable_rank(figure_id: str) -> int:
    return int(hashlib.sha1(figure_id.encode("utf-8")).hexdigest(), 16)


def assign_split(figures_by_class: dict, test_share: float = 0.2) -> dict:
    """Same input -> same split. Each class with 2+ figures gets at least one test figure."""
    split = {}
    for figs in figures_by_class.values():
        ordered = sorted(set(figs), key=_stable_rank)
        n_test = max(1, round(len(ordered) * test_share)) if len(ordered) >= 2 else 0
        for i, fid in enumerate(ordered):
            split[fid] = "test" if i < n_test else "train"
    return split


def check(ws: Workspace) -> CheckReport:
    report = CheckReport()
    rows = read_figures(ws.figures_csv)
    good, seen, classes_of = [], set(), {}
    for n, r in enumerate(rows, start=2):           # row 1 is the header
        where = f"figures.csv row {n}"
        if r["class"] not in CLASSES:
            report.problems.append(f"{where}: unknown class {r['class']!r}")
            continue
        if not r["figure_id"]:
            report.problems.append(f"{where}: figure_id is empty")
            continue
        if r["photo"] in seen:
            report.problems.append(f"{where}: photo listed twice: {r['photo']}")
            continue
        seen.add(r["photo"])
        classes_of.setdefault(r["figure_id"], set()).add(r["class"])
        path = ws.root / r["photo"]
        if not path.is_file():
            report.problems.append(f"{where}: photo not found: {r['photo']}")
            continue
        try:
            with Image.open(path) as img:
                img.verify()
        except (UnidentifiedImageError, OSError):
            report.problems.append(f"{where}: photo cannot be opened: {r['photo']}")
            continue
        good.append(r)

    for fid, classes in sorted(classes_of.items()):
        if len(classes) > 1:
            report.problems.append(
                f"figure {fid} is labelled as more than one class ({', '.join(sorted(classes))})")

    on_disk = {p.relative_to(ws.root).as_posix()
               for p in ws.photos_dir.rglob("*") if p.is_file()} if ws.photos_dir.exists() else set()
    for stray in sorted(on_disk - seen):
        report.problems.append(f"not in figures.csv: {stray}")

    figures_by_class = {c: sorted({r["figure_id"] for r in good if r["class"] == c}) for c in CLASSES}
    for c in CLASSES:
        report.photos_per_class[c] = sum(1 for r in good if r["class"] == c)
        report.figures_per_class[c] = len(figures_by_class[c])
        if report.figures_per_class[c] < 2:
            report.problems.append(f"{c} has fewer than 2 figures (needs 2+ so one can be tested)")

    report.split = assign_split(figures_by_class)
    ws.results_dir.mkdir(parents=True, exist_ok=True)
    with (ws.results_dir / "split.csv").open("w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(["photo", "figure_id", "class", "split"])
        for r in good:
            w.writerow([r["photo"], r["figure_id"], r["class"], report.split.get(r["figure_id"], "train")])
    return report
```

- [ ] **Step 4: Push and confirm CI passes**

```bash
git add SCRIPTS/campkit/check.py
git -c user.name="Rudy Martin" -c user.email=realrudymartin@gmail.com commit -m "feat: camp check with by-figure split

Co-Authored-By: Claude Opus 5.5 <noreply@anthropic.com>"
git push && gh run watch --exit-status
```
Expected: PASS.

---

### Task 5: Saving and loading team work (one zip)

**Files:**
- Create: `SCRIPTS/campkit/workzip.py`, `tests/test_workzip.py`

**Interfaces:**
- Consumes: `Workspace`.
- Produces: `save_work(ws: Workspace, out: Path) -> Path` (includes `photos/`, `figures.csv`, `results/`, `team.txt`; **excludes** files whose name starts with `starter_`, which `setup` restores); `load_work(ws: Workspace, zip_path: Path) -> int` (files restored; refuses absolute paths, `..`, and anything outside those items with `ValueError`).

- [ ] **Step 1: Write the failing test**

`tests/test_workzip.py`:
```python
import zipfile

import pytest

from campkit.paths import Workspace
from campkit.photos import add_photos
from campkit.workzip import load_work, save_work
from conftest import make_image


def test_round_trip_restores_team_work_but_not_starter(tmp_path):
    ws = Workspace(tmp_path / "a")
    add_photos(ws, [make_image(tmp_path / "in" / "1.jpg")], "F1", "droids", "red")
    make_image(ws.class_dir("droids") / "starter_sw_001.jpg")
    ws.team_file.write_text("red")
    z = save_work(ws, tmp_path / "team_work.zip")
    names = zipfile.ZipFile(z).namelist()
    assert "figures.csv" in names and "team.txt" in names
    assert "photos/droids/red_F1_001.jpg" in names
    assert not any("starter_" in n for n in names)

    fresh = Workspace(tmp_path / "b")
    assert load_work(fresh, z) == len(names)
    assert (fresh.root / "photos/droids/red_F1_001.jpg").is_file()


def test_load_refuses_paths_outside_the_workspace(tmp_path):
    z = tmp_path / "evil.zip"
    with zipfile.ZipFile(z, "w") as f:
        f.writestr("../escape.txt", "x")
    with pytest.raises(ValueError, match="escape.txt"):
        load_work(Workspace(tmp_path / "w"), z)
```

- [ ] **Step 2: Push and confirm CI fails**

```bash
git add tests/test_workzip.py
git -c user.name="Rudy Martin" -c user.email=realrudymartin@gmail.com commit -m "test: team work zip"
git push && gh run watch --exit-status
```
Expected: FAIL — `No module named 'campkit.workzip'`.

- [ ] **Step 3: Implement**

`SCRIPTS/campkit/workzip.py`:
```python
"""The team's work travels as ONE zip: saved at the end of a session,
loaded at the start of the next. Starter photos are left out (setup restores them)."""
import zipfile
from pathlib import Path, PurePosixPath

from .paths import Workspace

WORK_ITEMS = ("photos", "figures.csv", "results", "team.txt")


def save_work(ws: Workspace, out: Path) -> Path:
    out = Path(out)
    out.parent.mkdir(parents=True, exist_ok=True)
    with zipfile.ZipFile(out, "w", zipfile.ZIP_DEFLATED) as z:
        for item in WORK_ITEMS:
            p = ws.root / item
            files = [p] if p.is_file() else sorted(q for q in p.rglob("*") if q.is_file()) if p.exists() else []
            for f in files:
                if f.name.startswith("starter_"):
                    continue
                z.write(f, f.relative_to(ws.root).as_posix())
    return out


def load_work(ws: Workspace, zip_path: Path) -> int:
    with zipfile.ZipFile(zip_path) as z:
        names = [n for n in z.namelist() if not n.endswith("/")]
        for n in names:
            parts = PurePosixPath(n).parts
            if PurePosixPath(n).is_absolute() or ".." in parts or not parts or parts[0] not in WORK_ITEMS:
                raise ValueError(f"not a team work file, refusing to load: {n}")
        ws.root.mkdir(parents=True, exist_ok=True)
        for n in names:
            z.extract(n, ws.root)
    return len(names)
```

- [ ] **Step 4: Push and confirm CI passes**

```bash
git add SCRIPTS/campkit/workzip.py
git -c user.name="Rudy Martin" -c user.email=realrudymartin@gmail.com commit -m "feat: save and load team work as one zip

Co-Authored-By: Claude Opus 5.5 <noreply@anthropic.com>"
git push && gh run watch --exit-status
```
Expected: PASS.

---

### Task 6: Setup and the `camp` command

**Files:**
- Create: `SCRIPTS/campkit/setup.py`, `SCRIPTS/camp.py`, `tests/test_setup.py`, `tests/test_cli.py`, `DATA/starter/figures.csv` (empty header only; filled in Task 8)

**Interfaces:**
- Consumes: Tasks 1–5.
- Produces: `setup(ws: Workspace, repo_root: Path, team: str) -> list[str]` (messages; copies each starter photo listed in `DATA/starter/figures.csv` — whose `photo` values are relative to `DATA/starter`, e.g. `droids/sw_010.jpg` — to `photos/<class>/starter_<name>`, adds rows with `source=starter`, `team=""`, skips ones already present; writes `team.txt`; reports any installed package whose version differs from `requirements.txt`); `version_mismatches(requirements: Path) -> list[str]`. CLI: `python SCRIPTS/camp.py [--work DIR] <command>` with commands `setup --team NAME`, `add-photos --figure ID --class CLASS FILE...`, `check`, `save [--out FILE]`, `load FILE`. `--work` defaults to env `CAMP_WORK`, else `./work`. Exit code 0 on success, 1 when `check` finds problems or an input is invalid.

- [ ] **Step 1: Write the failing tests**

`tests/test_setup.py`:
```python
from campkit.figures import read_figures, write_figures
from campkit.paths import Workspace
from campkit.setup import setup, version_mismatches
from conftest import make_image


def fake_repo(tmp_path):
    repo = tmp_path / "repo"
    make_image(repo / "DATA/starter/droids/sw_010.jpg")
    write_figures(repo / "DATA/starter/figures.csv",
                  [{"photo": "droids/sw_010.jpg", "figure_id": "S010", "class": "droids", "source": "starter"}])
    return repo


def test_setup_copies_starter_once_and_records_team(tmp_path):
    repo, ws = fake_repo(tmp_path), Workspace(tmp_path / "work")
    setup(ws, repo, "red")
    setup(ws, repo, "red")                                   # running twice is safe
    rows = read_figures(ws.figures_csv)
    assert [r["photo"] for r in rows] == ["photos/droids/starter_sw_010.jpg"]
    assert rows[0]["source"] == "starter"
    assert (ws.root / rows[0]["photo"]).is_file()
    assert ws.team_file.read_text().strip() == "red"


def test_version_mismatch_is_reported(tmp_path):
    req = tmp_path / "requirements.txt"
    req.write_text("pytest==0.0.1\n")
    assert version_mismatches(req) == ["pytest: installed " + __import__("pytest").__version__ + ", camp needs 0.0.1"]
```

`tests/test_cli.py`:
```python
import subprocess
import sys
from pathlib import Path

from conftest import make_image

CAMP = Path(__file__).resolve().parent.parent / "SCRIPTS" / "camp.py"


def camp(work, *args):
    return subprocess.run([sys.executable, str(CAMP), "--work", str(work), *args],
                          capture_output=True, text=True)


def test_full_day1_flow(tmp_path):
    work = tmp_path / "work"
    assert camp(work, "setup", "--team", "red").returncode == 0
    for cls, figs in {"droids": ["F1", "F2"], "helmets": ["H1", "H2"], "jedi_sith": ["J1", "J2"],
                      "aliens": ["A1", "A2"], "humans": ["U1", "U2"]}.items():
        for fid in figs:
            img = make_image(tmp_path / "in" / f"{fid}.jpg")
            r = camp(work, "add-photos", "--figure", fid, "--class", cls, str(img))
            assert r.returncode == 0, r.stderr
    r = camp(work, "check")
    assert r.returncode == 0, r.stdout + r.stderr
    assert "Ready to train" in r.stdout
    r = camp(work, "save", "--out", str(tmp_path / "team_work.zip"))
    assert r.returncode == 0 and (tmp_path / "team_work.zip").is_file()


def test_check_problems_give_exit_code_1(tmp_path):
    work = tmp_path / "work"
    camp(work, "setup", "--team", "red")
    r = camp(work, "check")
    assert r.returncode == 1
    assert "fewer than 2 figures" in r.stdout


def test_bad_class_is_a_friendly_error(tmp_path):
    work = tmp_path / "work"
    img = make_image(tmp_path / "a.jpg")
    r = camp(work, "add-photos", "--figure", "F1", "--class", "wookiees", str(img))
    assert r.returncode == 1
    assert "use one of: droids" in r.stdout
    assert "Traceback" not in r.stderr
```

`DATA/starter/figures.csv`:
```
photo,figure_id,class,source,team,sw_id,notes
```

- [ ] **Step 2: Push and confirm CI fails**

```bash
git add tests/test_setup.py tests/test_cli.py DATA/starter/figures.csv
git -c user.name="Rudy Martin" -c user.email=realrudymartin@gmail.com commit -m "test: setup and camp CLI"
git push && gh run watch --exit-status
```
Expected: FAIL — `No module named 'campkit.setup'`, and `camp.py` not found.

- [ ] **Step 3: Implement**

`SCRIPTS/campkit/setup.py`:
```python
"""camp setup — get a team's workspace ready: folders, starter photos, team name,
and a check that the installed packages are the camp's pinned versions."""
import shutil
from importlib import metadata
from pathlib import Path

from .figures import append_figures, read_figures
from .paths import Workspace


def version_mismatches(requirements: Path) -> list[str]:
    out = []
    for line in requirements.read_text().splitlines():
        line = line.split("#")[0].strip()
        if "==" not in line or line.startswith("-"):
            continue
        name, want = (s.strip() for s in line.split("==", 1))
        try:
            have = metadata.version(name)
        except metadata.PackageNotFoundError:
            out.append(f"{name}: not installed, camp needs {want}")
            continue
        if have != want:
            out.append(f"{name}: installed {have}, camp needs {want}")
    return out


def setup(ws: Workspace, repo_root: Path, team: str) -> list[str]:
    ws.ensure()
    ws.team_file.write_text(team.strip() + "\n")
    starter_dir = repo_root / "DATA" / "starter"
    have = {r["photo"] for r in read_figures(ws.figures_csv)}
    new = []
    for r in read_figures(starter_dir / "figures.csv"):
        rel = f"photos/{r['class']}/starter_{Path(r['photo']).name}"
        if rel in have:
            continue
        shutil.copy2(starter_dir / r["photo"], ws.root / rel)
        new.append({**r, "photo": rel, "source": "starter", "team": ""})
    append_figures(ws.figures_csv, new)
    messages = [f"Team: {team.strip()}", f"Starter photos added: {len(new)}"]
    req = repo_root / "requirements.txt"
    if req.exists():
        mismatches = version_mismatches(req)
        messages += [f"WARNING {m}" for m in mismatches] or ["Packages: all camp versions OK"]
    return messages
```

`SCRIPTS/camp.py`:
```python
#!/usr/bin/env python3
"""camp — every step of the Sorting LEGOs Challenge is one command.

    python SCRIPTS/camp.py setup --team red
    python SCRIPTS/camp.py add-photos --figure F017 --class droids photo1.jpg photo2.jpg
    python SCRIPTS/camp.py check
    python SCRIPTS/camp.py save --out team_work.zip
    python SCRIPTS/camp.py load team_work.zip

Your work lives in one folder (default ./work, or set CAMP_WORK).
"""
import argparse
import os
import sys
from pathlib import Path

REPO = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO / "SCRIPTS"))

from campkit.check import check                      # noqa: E402
from campkit.paths import CLASSES, Workspace         # noqa: E402
from campkit.photos import add_photos                # noqa: E402
from campkit.setup import setup                      # noqa: E402
from campkit.workzip import load_work, save_work     # noqa: E402


def cmd_setup(ws, a):
    for m in setup(ws, REPO, a.team):
        print(m)
    return 0


def cmd_add_photos(ws, a):
    team = ws.team_file.read_text().strip() if ws.team_file.exists() else "team"
    res = add_photos(ws, [Path(f) for f in a.files], a.figure, a.cls, team)
    print(f"Added {len(res.added)} photo(s) of {a.figure} to {a.cls}.")
    for s in res.skipped:
        print(f"  skipped (not a photo we can read): {s}")
    return 0 if res.added else 1


def cmd_check(ws, a):
    r = check(ws)
    print(f"{'class':<10} {'figures':>7} {'photos':>7}")
    for c in CLASSES:
        print(f"{c:<10} {r.figures_per_class[c]:>7} {r.photos_per_class[c]:>7}")
    tests = sorted(f for f, s in r.split.items() if s == "test")
    print(f"Test figures (kept out of training): {', '.join(tests) or 'none'}")
    if r.ok:
        print("Ready to train.")
        return 0
    print(f"{len(r.problems)} problem(s) to fix:")
    for p in r.problems:
        print(f"  - {p}")
    return 1


def cmd_save(ws, a):
    print(f"Saved: {save_work(ws, Path(a.out))}")
    return 0


def cmd_load(ws, a):
    print(f"Loaded {load_work(ws, Path(a.file))} file(s).")
    return 0


def main(argv=None) -> int:
    p = argparse.ArgumentParser(prog="camp", description=__doc__,
                                formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--work", default=os.environ.get("CAMP_WORK", "work"), help="your work folder")
    sub = p.add_subparsers(dest="command", required=True)
    s = sub.add_parser("setup", help="get your work folder ready")
    s.add_argument("--team", required=True)
    s.set_defaults(run=cmd_setup)
    s = sub.add_parser("add-photos", help="add photos of ONE figure")
    s.add_argument("--figure", required=True, help="name of the physical figure, e.g. F017")
    s.add_argument("--class", dest="cls", required=True, help=", ".join(CLASSES))
    s.add_argument("files", nargs="+")
    s.set_defaults(run=cmd_add_photos)
    sub.add_parser("check", help="is the data ready to train?").set_defaults(run=cmd_check)
    s = sub.add_parser("save", help="save your work as one zip")
    s.add_argument("--out", default="team_work.zip")
    s.set_defaults(run=cmd_save)
    s = sub.add_parser("load", help="load your work zip")
    s.add_argument("file")
    s.set_defaults(run=cmd_load)
    a = p.parse_args(argv)
    try:
        return a.run(Workspace(Path(a.work)), a)
    except (ValueError, FileNotFoundError) as e:
        print(f"Problem: {e}")
        return 1


if __name__ == "__main__":
    sys.exit(main())
```

- [ ] **Step 4: Push and confirm CI passes**

```bash
git add SCRIPTS/campkit/setup.py SCRIPTS/camp.py
git -c user.name="Rudy Martin" -c user.email=realrudymartin@gmail.com commit -m "feat: camp setup and command-line front end

Co-Authored-By: Claude Opus 5.5 <noreply@anthropic.com>"
git push && gh run watch --exit-status
```
Expected: PASS (all tests).

---

### Task 7: Notebook builder and the two Day 1 notebooks

**Files:**
- Create: `INSTRUCTOR/build_notebooks.py`, `NOTEBOOKS/day1_python101_and_api.ipynb`, `NOTEBOOKS/day1_photos_and_check.ipynb` (both generated), `tests/test_notebooks.py`

**Interfaces:**
- Consumes: the `camp` CLI (Task 6).
- Produces: `build_notebooks.RELEASE_TAG: str` (`"v2026.0"`, bumped per release); `run_me_first(load_work: bool) -> str` (the shared first cell); `NOTEBOOKS: dict[str, list[tuple[str, str]]]` (file name → cells as `("markdown"|"code", source)`); `to_ipynb(cells) -> dict`; `main(out_dir: Path) -> list[Path]`. Running `python INSTRUCTOR/build_notebooks.py` (in CI or by the instructor's tooling, not on the Mac) regenerates `NOTEBOOKS/`.

- [ ] **Step 1: Write the failing test**

`tests/test_notebooks.py`:
```python
import importlib.util
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
spec = importlib.util.spec_from_file_location("build_notebooks", ROOT / "INSTRUCTOR" / "build_notebooks.py")
bn = importlib.util.module_from_spec(spec)
spec.loader.exec_module(bn)


def test_committed_notebooks_match_the_builder(tmp_path):
    for path in bn.main(tmp_path):
        committed = ROOT / "NOTEBOOKS" / path.name
        assert committed.exists(), f"run build_notebooks.py: {path.name} missing"
        assert json.loads(committed.read_text()) == json.loads(path.read_text()), f"{path.name} is stale"


def test_every_notebook_starts_with_the_pinned_run_me_first_cell(tmp_path):
    for path in bn.main(tmp_path):
        first = "".join(json.loads(path.read_text())["cells"][0]["source"])
        assert first.startswith("# ▶️ Run me first")
        assert f'TAG = "{bn.RELEASE_TAG}"' in first
        assert "pip -q install -r requirements.txt" in first
        assert "drive.mount" not in first and "userdata" not in first


def test_three_cell_shape_for_step_notebooks(tmp_path):
    nb = json.loads((bn.main(tmp_path) and (tmp_path / "day1_photos_and_check.ipynb")).read_text())
    code = [c for c in nb["cells"] if c["cell_type"] == "code"]
    assert len(code) == 3
    assert "# ✏️ change me" in "".join(code[1]["source"])
```

- [ ] **Step 2: Push and confirm CI fails**

```bash
git add tests/test_notebooks.py
git -c user.name="Rudy Martin" -c user.email=realrudymartin@gmail.com commit -m "test: generated notebooks"
git push && gh run watch --exit-status
```
Expected: FAIL — `build_notebooks.py` not found.

- [ ] **Step 3: Implement the builder**

`INSTRUCTOR/build_notebooks.py`:
```python
"""Generate every camp notebook from one place, so the shared first cell never drifts.

Usage (CI or instructor tooling): python INSTRUCTOR/build_notebooks.py [out_dir]
"""
import json
import sys
from pathlib import Path

RELEASE_TAG = "v2026.0"
REPO_URL = "https://github.com/rudymartin/dsai-2026.git"


def run_me_first(load_work: bool) -> str:
    load = ("from google.colab import files\n"
            "print('Choose your team_work.zip from last time')\n"
            "for name in files.upload():\n"
            "    !python SCRIPTS/camp.py load \"$name\"\n") if load_work else ""
    return (
        "# ▶️ Run me first — sets everything up. Only change TEAM.\n"
        "TEAM = \"red\"  # ✏️ change me: your team name\n"
        f"TAG = \"{RELEASE_TAG}\"  # camp version, do not change\n"
        "%cd /content\n"
        "!rm -rf camp && git clone -q --depth 1 --branch $TAG " + REPO_URL + " camp\n"
        "%cd /content/camp\n"
        "!pip -q install -r requirements.txt\n"
        "import os; os.environ['CAMP_WORK'] = '/content/work'\n"
        + load +
        "!python SCRIPTS/camp.py setup --team \"$TEAM\"\n"
    )


SAVE_CELL = (
    "# 💾 Save your work — downloads team_work.zip. Keep it for next time!\n"
    "!python SCRIPTS/camp.py save --out /content/team_work.zip\n"
    "from google.colab import files\n"
    "files.download('/content/team_work.zip')\n"
)

PHOTOS_AND_CHECK = [
    ("markdown", "# Day 1 — Add your photos and check them\n"
                 "Run the 3 cells in order. Run cell 2 once **per figure**."),
    ("code", run_me_first(load_work=False)),
    ("code",
     "# 📸 Run this step — add photos of ONE figure, then check everything\n"
     "FIGURE = \"F001\"   # ✏️ change me: a new name for each physical figure\n"
     "CLASS = \"droids\"  # ✏️ change me: droids, helmets, jedi_sith, aliens or humans\n"
     "from google.colab import files\n"
     "uploaded = files.upload()\n"
     "names = ' '.join(f'\"{n}\"' for n in uploaded)\n"
     "!python SCRIPTS/camp.py add-photos --figure \"$FIGURE\" --class \"$CLASS\" {names}\n"
     "!rm -f {names}\n"
     "!python SCRIPTS/camp.py check\n"),
    ("code", SAVE_CELL),
]

PY101_AND_API = [
    ("markdown", "# Day 1 — Python 101 and your first API\n"
                 "Run each cell, read what it prints, then try the ✏️ change."),
    ("code", run_me_first(load_work=False)),
    ("markdown", "## 1–2. print, variables and types"),
    ("code", "name = \"Kuiil\"     # str\ncount = 12          # int\nprice = 4.50        # float\n"
             "is_droid = False    # bool\nprint(name, count, price, is_droid)\n"
             "# ✏️ change me: set name to your favourite figure and run again\n"),
    ("markdown", "## 3. Lists"),
    ("code", "bins = [\"droids\", \"helmets\", \"jedi_sith\", \"aliens\", \"humans\"]\n"
             "print(bins[0], len(bins))\n# ✏️ change me: print the last bin\n"),
    ("markdown", "## 4. Dictionaries"),
    ("code", "prices = {\"sw1244\": 6.0, \"sw0107\": 450.0}\nprint(prices[\"sw1244\"])\n"
             "prices[\"sw0001\"] = 2.0\nprint(prices)\n"),
    ("markdown", "## 5–6. if and for"),
    ("code", "confidence = 0.62\nthreshold = 0.70  # ✏️ change me\n"
             "for c in [0.95, 0.62, 0.40]:\n    if c < threshold:\n        print(c, \"-> Not sure bin\")\n"
             "    else:\n        print(c, \"-> sort it\")\n"),
    ("markdown", "## 7. Functions"),
    ("code", "def choose_bin(cls, conf, threshold):\n    if conf < threshold:\n        return 6\n"
             "    return bins.index(cls) + 1\n\nprint(choose_bin(\"aliens\", 0.9, 0.7))\n"),
    ("markdown", "## 8–9. Files and CSVs"),
    ("code", "import pandas as pd\nlookup = pd.read_csv(\"LOOKUP/all_sw_minifigs.csv\")\n"
             "print(len(lookup), \"Star Wars minifigs\")\nlookup.head()\n"),
    ("markdown", "## Your first API — ask a website for data\n"
                 "An **API** is a web address that answers with data instead of a page."),
    ("code", "import requests\n\nurl = \"https://api.openverse.org/v1/images/\"\n"
             "params = {\"q\": \"lego boba fett\", \"license\": \"cc0,by\", \"page_size\": 5}  # ✏️ change me\n\n"
             "response = requests.get(url, params=params)\nprint(response.status_code)  # 200 means OK\n\n"
             "data = response.json()  # the reply becomes a Python dictionary\n"
             "print(data[\"result_count\"], \"photos found\")\n"
             "for photo in data[\"results\"]:\n    print(photo[\"title\"], \"|\", photo[\"license\"], \"|\", photo[\"url\"])\n"),
    ("markdown", "### Exercise: keep only photos whose title contains the figure's name"),
    ("code", "figure = \"boba fett\"  # ✏️ change me\n"
             "matches = [p for p in data[\"results\"] if figure in p[\"title\"].lower()]\n"
             "print(len(matches), \"of\", len(data[\"results\"]), \"titles mention\", figure)\n"),
]

NOTEBOOKS = {
    "day1_python101_and_api.ipynb": PY101_AND_API,
    "day1_photos_and_check.ipynb": PHOTOS_AND_CHECK,
}


def to_ipynb(cells) -> dict:
    out = []
    for kind, src in cells:
        cell = {"cell_type": kind, "metadata": {}, "source": src.splitlines(keepends=True)}
        if kind == "code":
            cell.update(execution_count=None, outputs=[])
        out.append(cell)
    return {"cells": out, "nbformat": 4, "nbformat_minor": 5,
            "metadata": {"colab": {"provenance": []},
                         "kernelspec": {"name": "python3", "display_name": "Python 3"},
                         "language_info": {"name": "python"}}}


def main(out_dir: Path) -> list:
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    written = []
    for name, cells in NOTEBOOKS.items():
        path = out_dir / name
        path.write_text(json.dumps(to_ipynb(cells), indent=1, ensure_ascii=False) + "\n", encoding="utf-8")
        written.append(path)
    return written


if __name__ == "__main__":
    for p in main(Path(sys.argv[1]) if len(sys.argv) > 1 else Path(__file__).resolve().parent.parent / "NOTEBOOKS"):
        print(p)
```

- [ ] **Step 4: Generate the notebooks in CI and commit them**

The notebooks must be generated by running the builder, which is Python, so it runs in CI, not on the Mac. Add a one-off workflow step, push, download the artifact, commit:

Append to `.github/workflows/tests.yml` under `steps:` (before `pytest`):
```yaml
      - run: python INSTRUCTOR/build_notebooks.py /tmp/nb
      - uses: actions/upload-artifact@v4
        with:
          name: notebooks
          path: /tmp/nb
```
```bash
git add INSTRUCTOR/build_notebooks.py .github/workflows/tests.yml
git -c user.name="Rudy Martin" -c user.email=realrudymartin@gmail.com commit -m "feat: notebook builder

Co-Authored-By: Claude Opus 5.5 <noreply@anthropic.com>"
git push && gh run watch --exit-status || true
RUN=$(gh run list --branch plan1-foundation --limit 1 --json databaseId --jq '.[0].databaseId')
gh run download "$RUN" -n notebooks -D NOTEBOOKS
git add NOTEBOOKS
git -c user.name="Rudy Martin" -c user.email=realrudymartin@gmail.com commit -m "feat: Day 1 notebooks (generated)

Co-Authored-By: Claude Opus 5.5 <noreply@anthropic.com>"
git push && gh run watch --exit-status
```
Expected: the first run fails only `test_committed_notebooks_match_the_builder` (notebooks not committed yet); after committing the downloaded notebooks, PASS.

---

### Task 8: The starter set

**Files:**
- Create: `DATA/starter/<class>/sw_NNN.jpg` (from `~/Downloads/StarWars`), `DATA/starter/figures.csv`, `DATA/disputes.csv`
- Test: `tests/test_starter.py`

**Interfaces:**
- Consumes: `check` (Task 4), `setup` (Task 6).
- Produces: a starter set that `camp setup` + `camp check` accept.

This task is labelling, not code. The implementer views each of the 58 photos (`sw_001.jpg`–`sw_066.jpg`, already upright RGB JPEGs), and:
- assigns a class by the spec's top-to-bottom rule (Section 2), plus Rudy's pending decision on Jawas (hood alone ≠ `jedi_sith`);
- gives photos of the **same physical figure** the same `figure_id` (`S001`, `S002`, …);
- leaves out photos showing **more than one figure** (e.g. `sw_010`, six battle droids) — they go to `DATA/piles/` in Plan 4 — and lists them in `DATA/starter/excluded.txt` with the reason;
- records doubtful labels in `DATA/disputes.csv` (`photo, figure_id, chosen_class, other_class, reason`).

- [ ] **Step 1: Write the failing test**

`tests/test_starter.py`:
```python
from pathlib import Path

from campkit.check import check
from campkit.paths import CLASSES, Workspace
from campkit.setup import setup

ROOT = Path(__file__).resolve().parent.parent


def test_starter_set_alone_is_ready_to_train(tmp_path):
    ws = Workspace(tmp_path / "work")
    setup(ws, ROOT, "starter")
    report = check(ws)
    assert report.ok, report.problems
    assert all(report.figures_per_class[c] >= 2 for c in CLASSES)
```

- [ ] **Step 2: Push and confirm CI fails** (starter `figures.csv` is header-only)

```bash
git add tests/test_starter.py
git -c user.name="Rudy Martin" -c user.email=realrudymartin@gmail.com commit -m "test: starter set is trainable"
git push && gh run watch --exit-status
```
Expected: FAIL — `droids has fewer than 2 figures` (and the other classes).

- [ ] **Step 3: Label (first pass) and copy the photos**

```bash
for c in droids helmets jedi_sith aliens humans; do mkdir -p DATA/starter/$c; done
# for each photo, after viewing it: cp ~/Downloads/StarWars/sw_NNN.jpg DATA/starter/<class>/
```
Write one `DATA/starter/figures.csv` row per kept photo: `photo` = `<class>/sw_NNN.jpg`, `figure_id`, `class`, `source` = `starter`, `team` blank, `sw_id` blank unless certain, `notes` (e.g. "first-pass label, Rudy to confirm").

- [ ] **Step 4: Rudy reviews the labels**

Show Rudy the table (photo, class, figure_id, doubtful ones from `disputes.csv`) and the excluded list; apply his corrections. If a class ends up with fewer than 2 figures, say which, and either add photos or accept a failing `test_starter_set_alone_is_ready_to_train` until team photos exist (Rudy decides).

- [ ] **Step 5: Push and confirm CI passes**

```bash
git add DATA/starter DATA/disputes.csv
git -c user.name="Rudy Martin" -c user.email=realrudymartin@gmail.com commit -m "data: starter set (labelled, reviewed)

Co-Authored-By: Claude Opus 5.5 <noreply@anthropic.com>"
git push && gh run watch --exit-status
```
Expected: PASS.

---

### Task 9: Release tag and the Colab smoke test

**Files:**
- Modify: `INSTRUCTOR/build_notebooks.py` (only if the tag name changes)
- Create: `docs/superpowers/plans/plan1-colab-smoke.md` (the result record)

- [ ] **Step 1: Merge the PR and tag the release**

```bash
gh pr create --base main --head plan1-foundation --title "Plan 1: camp foundation + Day 1" --body "Implements docs/superpowers/plans/2026-12-08-plan1-camp-foundation-day1.md. CI green."
# after review/merge:
git switch main && git pull
git tag -a v2026.0 -m "Plan 1: camp foundation + Day 1" && git push origin v2026.0
```

- [ ] **Step 2: Smoke test in a real Colab session (Rudy or an instructor)**

Open each notebook from GitHub in Colab (`https://colab.research.google.com/github/rudymartin/dsai-2026/blob/v2026.0/NOTEBOOKS/<name>`), and:
1. `day1_photos_and_check`: run cell 1 → expect "Packages: all camp versions OK" (any `WARNING` line means a pin must change to Colab's version: update `requirements.txt`, re-tag). Run cell 2 twice with 2–3 phone photos each (one figure per run) → expect "Added N photo(s)". Run cell 3 → `team_work.zip` downloads.
2. Restart the runtime, run cell 1 of the same notebook again → still works (spec: re-running cell 1 is safe).
3. `day1_python101_and_api`: run all → the API cell prints `200` and up to 5 titles.

- [ ] **Step 3: Record the result**

Write `docs/superpowers/plans/plan1-colab-smoke.md`: date, tag, Colab Python version, each check above PASS/FAIL, any pin changed. Commit it.

---

## Self-review against the spec

| Spec requirement | Task |
|---|---|
| 5 classes, exact order | 1 |
| `figures.csv` columns + sources | 2 |
| Upright RGB jpg, full resolution | 3 |
| Split by figure; no figure on both sides; every class tested | 4 |
| Data checker reports broken sample (missing label, figure in two classes, stray file) — spec §9 | 4 |
| Team work as one zip; starter restored by setup | 5, 6 |
| `camp setup` / `add-photos` / `check` commands; readable, commented | 6 |
| Pinned versions; version check in cell 1 | 1, 6, 9 |
| 3-cell notebooks; shared "Run me first"; no Drive/Secrets; `# ✏️ change me` | 7 |
| Python 101 (topics 1–9, 12 partially via pandas) + first API lesson (keyless, title filter) | 7 |
| Starter set; disputes logged; multi-figure photos excluded | 8 |
| Reproducible environment test (restart-safe cell 1) — spec §9 | 9 |
| Python 101 topics 10–13 (NumPy shapes, plotting, `model.predict`, tracebacks) | **Plan 2** (they need the model) |

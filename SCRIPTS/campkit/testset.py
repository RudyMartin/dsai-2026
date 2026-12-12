"""Instructor only: the frozen, balanced test set (DATA/test_set.csv).

Candidates are every starter photo and every usable web photo. Per class, the test
figures mix sources: up to per_class // 2 starter figures and the rest web figures, each
ranked by stable_rank of the figure key within its source; if one source has too few,
the other fills in. One photo per test figure (the path with the lowest stable_rank).
Same repo data -> same test set, whatever order the rows come in.
"""
import csv
from pathlib import Path

from .check import stable_rank
from .figures import figure_key, read_figures
from .paths import CLASSES
from .webphotos import web_photo_rows

TEST_SET_COLUMNS = ["photo", "class", "figure_key", "source"]


def candidate_photos(repo_root: Path) -> list[dict]:
    repo_root = Path(repo_root)
    out = [{"photo": f"DATA/starter/{r['photo']}", "class": r["class"],
            "figure_key": figure_key({**r, "source": "starter"}), "source": "starter"}
           for r in read_figures(repo_root / "DATA" / "starter" / "figures.csv")]
    rows, _ = web_photo_rows(repo_root)
    out += [{"photo": r["photo"], "class": r["class"], "figure_key": r["figure_key"], "source": "web"}
            for r in rows]
    return out


def select_balanced(candidates: list[dict], per_class: int = 4) -> list[dict]:
    chosen = []
    for cls in CLASSES:
        photos_of = {}
        for c in candidates:
            if c["class"] == cls:
                photos_of.setdefault(c["figure_key"], []).append(c)
        if len(photos_of) < per_class + 2:
            raise ValueError(f"{cls} has {len(photos_of)} figures; a test set of {per_class} per class "
                             f"needs {per_class + 2}, so at least 2 stay for training")

        def ranked(starter: bool):
            keys = [k for k in photos_of if any(p["source"] == "starter" for p in photos_of[k]) == starter]
            return sorted(keys, key=lambda k: (stable_rank(k), k))

        starter, web = ranked(True), ranked(False)
        n_starter = min(per_class // 2, len(starter))
        n_web = min(per_class - n_starter, len(web))
        n_starter = min(per_class - n_web, len(starter))      # fill from starter if web is short
        for key in starter[:n_starter] + web[:n_web]:
            best = min(photos_of[key], key=lambda p: (stable_rank(p["photo"]), p["photo"]))
            chosen.append({"photo": best["photo"], "class": cls, "figure_key": key, "source": best["source"]})
    return chosen


def build_balanced_test_set(repo_root: Path, per_class: int = 4) -> list[dict]:
    return select_balanced(candidate_photos(repo_root), per_class)


def write_test_set(path: Path, rows: list[dict]) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=TEST_SET_COLUMNS, lineterminator="\n")
        w.writeheader()
        for r in rows:
            w.writerow({c: r[c] for c in TEST_SET_COLUMNS})


def read_test_set(path: Path) -> list[dict]:
    path = Path(path)
    if not path.is_file():
        raise FileNotFoundError(f"no test set at {path}")
    with path.open(newline="", encoding="utf-8") as f:
        reader = csv.DictReader(f)
        missing = [c for c in TEST_SET_COLUMNS if c not in (reader.fieldnames or [])]
        if missing:
            raise ValueError(f"{path.name} is missing columns: {', '.join(missing)}")
        return [{c: (r.get(c) or "").strip() for c in TEST_SET_COLUMNS} for r in reader]

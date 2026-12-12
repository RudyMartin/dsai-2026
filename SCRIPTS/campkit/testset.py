"""Instructor only: the frozen, balanced test set (DATA/test_set.csv).

Candidates are every starter photo and every usable web photo. Per class, the test
figures mix sources: up to per_class // 2 starter figures and the rest web figures, each
ranked by stable_rank of the figure key within its source; if one source has too few,
the other fills in. One photo per test figure (the path with the lowest stable_rank).
Same repo data -> same test set, whatever order the rows come in.

Test figures must be well identified: exact or likely (for starter photos, the confidence
at the end of the notes; for web photos, the manifest's match column). The mix above is
chosen from those figures only. A character-only, generic or unknown figure is used only
to fill a class that would otherwise be short, and its row says so in the note column
(e.g. "filled: character-level identification").

Why: the frozen test set keeps every photo of a test figure out of training by figure key
(the fig_num). A character-only starter figure ("this is some R2-D2") carries a fig_num
that may not be the exact catalogue figure, so the same catalogue figure could also sit in
the web photos under another fig_num and train while it is tested. That residual risk is
why the test set prefers well-identified figures and marks every fill.
"""
import csv
import re
from pathlib import Path

from .check import stable_rank
from .figures import figure_key, read_figures
from .paths import CLASSES
from .webphotos import web_photo_rows

TEST_SET_COLUMNS = ["photo", "class", "figure_key", "source", "note"]
REQUIRED_COLUMNS = ["photo", "class", "figure_key", "source"]
WELL_IDENTIFIED = ("exact", "likely")
LEVELS = ("exact", "likely", "character-only", "generic")
FILL_WORDS = {"character-only": "character-level", "generic": "generic"}
_CONFIDENCE = re.compile(r"\(([^()]*)\)\s*$")


def starter_identification(notes: str) -> str:
    """The confidence at the end of a starter row's notes, e.g. "... (likely)" -> likely."""
    m = _CONFIDENCE.search(notes or "")
    level = m.group(1).strip().lower() if m else ""
    return level if level in LEVELS else "unknown"


def web_identification(match: str) -> str:
    level = (match or "").strip().lower()
    return level if level in LEVELS else "unknown"


def candidate_photos(repo_root: Path) -> list[dict]:
    repo_root = Path(repo_root)
    out = [{"photo": f"DATA/starter/{r['photo']}", "class": r["class"],
            "figure_key": figure_key({**r, "source": "starter"}), "source": "starter",
            "identification": starter_identification(r["notes"])}
           for r in read_figures(repo_root / "DATA" / "starter" / "figures.csv")]
    rows, _ = web_photo_rows(repo_root)
    out += [{"photo": r["photo"], "class": r["class"], "figure_key": r["figure_key"], "source": "web",
             "identification": web_identification(r.get("match", ""))}
            for r in rows]
    return out


def _well(photo: dict) -> bool:
    return photo.get("identification") in WELL_IDENTIFIED


def _best(photos: list) -> dict:
    return min(photos, key=lambda p: (stable_rank(p["photo"]), p["photo"]))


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

        def ranked(starter: bool, well: bool):
            keys = [k for k in photos_of
                    if any(p["source"] == "starter" for p in photos_of[k]) == starter
                    and any(_well(p) for p in photos_of[k]) == well]
            return sorted(keys, key=lambda k: (stable_rank(k), k))

        # the 2 starter + 2 web mix, and its fill rules, inside the well-identified pool
        starter, web = ranked(True, True), ranked(False, True)
        n_starter = min(per_class // 2, len(starter))
        n_web = min(per_class - n_starter, len(web))
        n_starter = min(per_class - n_web, len(starter))      # fill from starter if web is short
        for key in starter[:n_starter] + web[:n_web]:
            best = _best([p for p in photos_of[key] if _well(p)])
            chosen.append({"photo": best["photo"], "class": cls, "figure_key": key,
                           "source": best["source"], "note": ""})

        # only a class that would be short takes weakly identified figures, toward the 2 + 2 mix
        short = per_class - n_starter - n_web
        if short:
            weak = {"starter": ranked(True, False), "web": ranked(False, False)}
            want = {"starter": max(0, per_class // 2 - n_starter),
                    "web": max(0, per_class - per_class // 2 - n_web)}
            fills = []
            for src in ("starter", "web"):
                fills += weak[src][:min(want[src], short - len(fills))]
            for src in ("starter", "web"):
                fills += [k for k in weak[src] if k not in fills][:short - len(fills)]
            for key in fills:
                best = _best(photos_of[key])
                word = FILL_WORDS.get(best["identification"], "unknown")
                chosen.append({"photo": best["photo"], "class": cls, "figure_key": key,
                               "source": best["source"], "note": f"filled: {word} identification"})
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
            w.writerow({c: r.get(c, "") for c in TEST_SET_COLUMNS})


def read_test_set(path: Path) -> list[dict]:
    """The note column is optional, so a test set written before it existed still reads."""
    path = Path(path)
    if not path.is_file():
        raise FileNotFoundError(f"no test set at {path}")
    with path.open(newline="", encoding="utf-8") as f:
        reader = csv.DictReader(f)
        missing = [c for c in REQUIRED_COLUMNS if c not in (reader.fieldnames or [])]
        if missing:
            raise ValueError(f"{path.name} is missing columns: {', '.join(missing)}")
        return [{c: (r.get(c) or "").strip() for c in TEST_SET_COLUMNS} for r in reader]

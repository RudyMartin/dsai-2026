"""Instructor only: the open-licensed web photos in DATA/web, for the instructor model.

Each copied manifest row with a class and a fig_num is one photo of figure
FIG-NNNNNN, so every photo with the same fig_num is one figure. A row whose fig_num
is also a starter figure's is skipped: one figure never sits in two sources.
"""
import csv
from pathlib import Path, PurePosixPath

from .figures import FIG_NUM, figure_key, read_figures
from .paths import CLASSES, Workspace
from .photos import IMAGE_SUFFIXES, _load_upright_rgb, add_photos

WEB_TRACKS = ("T1_bin_builders", "T4_value_predictors", "T2_gem_hunters")
SKIPS = ("skipped_not_copied", "skipped_no_class", "skipped_no_fig_num",
         "skipped_starter_fig_num", "skipped_excluded", "skipped_unreadable")


def starter_fig_nums(repo_root: Path) -> set:
    rows = read_figures(Path(repo_root) / "DATA" / "starter" / "figures.csv")
    return {m.group(0).lower() for r in rows for m in [FIG_NUM.search(r["notes"])] if m}


def _readable(path: Path) -> bool:
    if path.suffix.lower() not in IMAGE_SUFFIXES or not path.is_file():
        return False
    try:
        _load_upright_rgb(path)
    except Exception:   # never crash on a strange photo
        return False
    return True


def web_photo_rows(repo_root: Path, exclude_keys=frozenset()) -> tuple[list, dict]:
    """The usable web photos, in manifest order, and a count of every skipped row.
    Each photo: photo (repo-relative path), class, figure_id (FIG-NNNNNN), figure_key."""
    repo_root = Path(repo_root)
    starter = starter_fig_nums(repo_root)
    counts = dict.fromkeys(SKIPS, 0)
    usable = []
    for track in WEB_TRACKS:
        manifest = repo_root / "DATA" / "web" / track / "manifest.csv"
        if not manifest.is_file():
            continue
        with manifest.open(newline="", encoding="utf-8") as f:
            for r in csv.DictReader(f):
                file = (r.get("file") or "").strip()
                cls = (r.get("class") or "").strip()
                fig_num = (r.get("fig_num") or "").strip().lower()
                if (r.get("copied") or "").strip().lower() != "yes" or not file:
                    counts["skipped_not_copied"] += 1
                    continue
                if cls not in CLASSES:
                    counts["skipped_no_class"] += 1
                    continue
                if not FIG_NUM.fullmatch(fig_num):
                    counts["skipped_no_fig_num"] += 1
                    continue
                if fig_num in starter:
                    counts["skipped_starter_fig_num"] += 1
                    continue
                row = {"class": cls, "figure_id": fig_num.upper()}
                key = figure_key({**row, "source": "web"})
                if key in exclude_keys:
                    counts["skipped_excluded"] += 1
                    continue
                rel = f"DATA/web/{track}/images/{PurePosixPath(file).name}"   # with or without images/
                if not _readable(repo_root / rel):
                    counts["skipped_unreadable"] += 1
                    continue
                usable.append({"photo": rel, **row, "figure_key": key})
    return usable, counts


def add_web_photos(ws: Workspace, repo_root: Path, exclude_keys=frozenset()) -> dict:
    """Add every usable web photo to the workspace (team and source "web"); the repo
    path goes in notes as "from DATA/web/<track>/images/<file>". Returns the counts."""
    rows, skips = web_photo_rows(repo_root, exclude_keys)
    counts = {"added": 0, **skips}
    for r in rows:
        res = add_photos(ws, [Path(repo_root) / r["photo"]], r["figure_id"], r["class"],
                         team="web", source="web", notes=f"from {r['photo']}")
        counts["added"] += len(res.added)
        counts["skipped_unreadable"] += len(res.skipped)
    return counts

"""Instructor only: the open-licensed web photos in DATA/web, for the instructor model.

Each copied manifest row with a class and a fig_num is one photo of figure
FIG-NNNNNN, so every photo with the same fig_num is one figure. A row whose fig_num
is also a starter figure's is skipped: one figure never sits in two sources. A photo
listed for more than one figure (a group shot) is skipped entirely: one image, one label.

The same image file can sit in more than one track under different rows (and sometimes
different fig_nums). Rows are de-duplicated by content (sha1 of the file's bytes): one row
per image is kept, the best match first (exact > likely > generic), then track order
(T1, T4, T2), then path; the others count as skipped_duplicate_image. This happens before
the starter and exclude checks, so a duplicate never survives under a second label.
"""
import csv
import hashlib
from collections import Counter
from pathlib import Path, PurePosixPath

from .figures import FIG_NUM, figure_key, read_figures
from .paths import CLASSES, Workspace
from .photos import IMAGE_SUFFIXES, _load_upright_rgb, add_photos

WEB_TRACKS = ("T1_bin_builders", "T4_value_predictors", "T2_gem_hunters")
SKIPS = ("skipped_not_copied", "skipped_multi_figure", "skipped_no_class", "skipped_no_fig_num",
         "skipped_starter_fig_num", "skipped_excluded", "skipped_unreadable", "skipped_duplicate_image")
MATCH_ORDER = ("exact", "likely", "generic")


def file_sha1(path: Path) -> str:
    return hashlib.sha1(Path(path).read_bytes()).hexdigest()


def _preference(row: dict) -> tuple:
    """Lower is better: best match, then track order, then path."""
    match = MATCH_ORDER.index(row["match"]) if row["match"] in MATCH_ORDER else len(MATCH_ORDER)
    return (match, WEB_TRACKS.index(row["track"]), row["photo"])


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
    Each photo: photo (repo-relative path), class, figure_id (FIG-NNNNNN), figure_key, and
    match (the manifest's exact / likely / generic, lower case)."""
    repo_root = Path(repo_root)
    starter = starter_fig_nums(repo_root)
    counts = dict.fromkeys(SKIPS, 0)
    readable = []
    for track in WEB_TRACKS:
        manifest = repo_root / "DATA" / "web" / track / "manifest.csv"
        if not manifest.is_file():
            continue
        with manifest.open(newline="", encoding="utf-8") as f:
            rows = list(csv.DictReader(f))
        copied = [r for r in rows
                  if (r.get("copied") or "").strip().lower() == "yes" and (r.get("file") or "").strip()]
        counts["skipped_not_copied"] += len(rows) - len(copied)
        rows_of_file = Counter(PurePosixPath(r["file"].strip()).name for r in copied)
        for r in copied:
            file = r["file"].strip()
            cls = (r.get("class") or "").strip()
            fig_num = (r.get("fig_num") or "").strip().lower()
            if rows_of_file[PurePosixPath(file).name] > 1:      # one photo showing several figures
                counts["skipped_multi_figure"] += 1
                continue
            if cls not in CLASSES:
                counts["skipped_no_class"] += 1
                continue
            if not FIG_NUM.fullmatch(fig_num):
                counts["skipped_no_fig_num"] += 1
                continue
            rel = f"DATA/web/{track}/images/{PurePosixPath(file).name}"   # with or without images/
            if not _readable(repo_root / rel):
                counts["skipped_unreadable"] += 1
                continue
            readable.append({"photo": rel, "class": cls, "fig_num": fig_num, "track": track,
                             "match": (r.get("match") or "").strip().lower(),
                             "sha1": file_sha1(repo_root / rel)})

    best = {}                                       # one row per image content
    for r in readable:
        if r["sha1"] not in best or _preference(r) < _preference(best[r["sha1"]]):
            best[r["sha1"]] = r
    usable = []
    for r in readable:                              # manifest order
        if best[r["sha1"]] is not r:
            counts["skipped_duplicate_image"] += 1
            continue
        if r["fig_num"] in starter:
            counts["skipped_starter_fig_num"] += 1
            continue
        row = {"class": r["class"], "figure_id": r["fig_num"].upper()}
        key = figure_key({**row, "source": "web"})
        if key in exclude_keys:
            counts["skipped_excluded"] += 1
            continue
        usable.append({"photo": r["photo"], **row, "figure_key": key, "match": r["match"]})
    return usable, counts


def add_web_photos(ws: Workspace, repo_root: Path, exclude_keys=frozenset()) -> dict:
    """Add every usable web photo to the workspace (team and source "web"); the repo
    path goes in notes as "from DATA/web/<track>/images/<file>". A photo already added
    (same note) is skipped, so running it again adds nothing. Returns the counts."""
    rows, skips = web_photo_rows(repo_root, exclude_keys)
    counts = {"added": 0, **skips, "skipped_already_added": 0}
    have = {r["notes"] for r in read_figures(ws.figures_csv) if r["source"] == "web"}
    for r in rows:
        if f"from {r['photo']}" in have:
            counts["skipped_already_added"] += 1
            continue
        res = add_photos(ws, [Path(repo_root) / r["photo"]], r["figure_id"], r["class"],
                         team="web", source="web", notes=f"from {r['photo']}")
        counts["added"] += len(res.added)
        counts["skipped_unreadable"] += len(res.skipped)
    return counts

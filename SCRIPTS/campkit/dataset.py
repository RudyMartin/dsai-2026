"""Turn the team's photos into numbers the model can learn from.

Every photo is padded to a square with white (so nothing is cut off), then resized
to 224 x 224. Same idea as the 2024 camp's rock-paper-scissors notebook.
"""
import csv
import hashlib
from pathlib import Path

import numpy as np
from PIL import Image

from .check import stable_rank
from .figures import figure_key, read_figures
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


def _arrays(ws: Workspace, rows: list, size: int):
    x = (np.stack([square_and_resize(ws.root / r["photo"], size) for r in rows])
         if rows else np.zeros((0, size, size, 3), np.float32))
    y = np.array([CLASSES.index(r["class"]) for r in rows], dtype=np.int64)
    return x, y, [r["photo"] for r in rows]


def _rows_for(ws: Workspace, split: str, by_photo: bool) -> list:
    rows = read_split(ws)
    if by_photo:
        which = _photo_split([r["photo"] for r in rows])
        rows = [dict(r, split=which[r["photo"]]) for r in rows]
    return [r for r in rows if r["split"] == split]


def load_arrays(ws: Workspace, split: str, size: int = IMAGE_SIZE, by_photo: bool = False):
    return _arrays(ws, _rows_for(ws, split, by_photo), size)


def load_train_val(ws: Workspace, size: int = IMAGE_SIZE, by_photo: bool = False,
                   val_share: float = 0.2):
    """Training photos, with some whole figures held back as a validation set.

    Validation figures come from the TRAIN rows only (the test figures are never touched),
    grouped by figure key, so one catalogue figure is never in both training and validation;
    chosen per class with the same stable rank camp check uses. Only a class with 3+ training
    figures gives validation figures, so at least 2 stay for training; a class with fewer gives
    none. With by_photo there is no validation set.
    Returns (x_tr, y_tr, p_tr, x_val, y_val, p_val).
    """
    rows = _rows_for(ws, "train", by_photo)
    info = {r["photo"]: r for r in read_figures(ws.figures_csv)}

    def key(r):          # one catalogue figure (e.g. two starter figure_ids with one fig_num) = one key
        return figure_key(info[r["photo"]]) if r["photo"] in info else f"split:{r['figure_id']}"

    val_figs = set()
    if not by_photo:
        for cls in CLASSES:
            figs = sorted({key(r) for r in rows if r["class"] == cls}, key=lambda k: (stable_rank(k), k))
            if len(figs) >= 3:
                val_figs.update(figs[:max(1, round(len(figs) * val_share))])
    x_tr, y_tr, p_tr = _arrays(ws, [r for r in rows if key(r) not in val_figs], size)
    x_val, y_val, p_val = _arrays(ws, [r for r in rows if key(r) in val_figs], size)
    return x_tr, y_tr, p_tr, x_val, y_val, p_val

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

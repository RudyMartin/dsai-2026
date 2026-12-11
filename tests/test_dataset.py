from pathlib import Path

import numpy as np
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
    fig = lambda p: Path(p).name.split("_")[1]
    assert not ({fig(p) for p in p_tr} & {fig(p) for p in p_te})   # no figure on both sides


def test_load_arrays_by_photo_mixes_figures(tmp_path):
    ws = five_class_team(tmp_path)
    _, _, p_tr = load_arrays(ws, "train", size=32, by_photo=True)
    _, _, p_te = load_arrays(ws, "test", size=32, by_photo=True)
    assert len(p_tr) + len(p_te) == 20 and len(p_te) == 4    # 20% of photos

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


def team_with_figures_per_class(tmp_path, n_figures):
    ws = Workspace(tmp_path / "work")
    for i, cls in enumerate(CLASSES):
        for f in range(1, n_figures + 1):
            srcs = [make_image(tmp_path / "in" / f"{cls}{f}{k}.jpg") for k in range(2)]
            add_photos(ws, srcs, f"V{i}{f}", cls, "red")
    assert check(ws).ok
    return ws


def five_figures_per_class_team(tmp_path):
    return team_with_figures_per_class(tmp_path, 5)


def _figure_of(ws, photos):
    by_fig = {r["photo"]: r["figure_id"] for r in read_split(ws)}
    return {by_fig[p] for p in photos}


def test_validation_figures_come_from_classes_with_three_or_more_training_figures(tmp_path):
    from campkit.dataset import load_train_val
    ws = five_figures_per_class_team(tmp_path)          # 1 test + 4 train figures per class
    _, y_tr, p_tr, _, y_val, p_val = load_train_val(ws, size=32)
    assert sorted(set(y_val.tolist())) == list(range(5))      # one validation figure per class
    assert len(_figure_of(ws, p_val)) == 5
    assert len(_figure_of(ws, p_tr)) == 15                    # 3 per class stay for training
    assert not _figure_of(ws, p_val) & _figure_of(ws, p_tr)


def test_validation_leaves_at_least_two_training_figures(tmp_path):
    from campkit.dataset import load_train_val
    ws = team_with_figures_per_class(tmp_path, 4)       # 1 test + 3 train figures per class
    _, _, p_tr, _, _, p_val = load_train_val(ws, size=32)
    assert len(_figure_of(ws, p_val)) == 5 and len(_figure_of(ws, p_tr)) == 10


def test_no_validation_when_a_class_has_only_two_training_figures(tmp_path):
    from campkit.dataset import load_train_val
    ws = team_with_figures_per_class(tmp_path, 3)       # 1 test + 2 train figures per class
    x_tr, _, p_tr, x_val, _, p_val = load_train_val(ws, size=32)
    assert len(x_val) == 0 and p_val == []
    assert len(_figure_of(ws, p_tr)) == 10 and len(x_tr) == 20


def test_no_validation_for_two_figures_per_class(tmp_path):
    from campkit.dataset import load_train_val
    ws = five_class_team(tmp_path)
    x_tr, _, _, x_val, _, _ = load_train_val(ws, size=32)
    assert len(x_val) == 0 and len(x_tr) == 10


def test_validation_groups_by_figure_key_so_one_catalogue_figure_never_spans_train_and_validation(tmp_path):
    """Two starter figure_ids that share one fig_num are one catalogue figure: their photos all
    go to training or all go to validation. The pair is the two lowest-ranked droids figure_ids,
    so grouping by figure_id would put the first in validation and the second in training."""
    import csv
    from campkit.check import stable_rank
    from campkit.dataset import load_train_val
    from campkit.figures import read_figures, write_figures
    ws = five_figures_per_class_team(tmp_path)
    rows = read_figures(ws.figures_csv)
    droid_ids = sorted({r["figure_id"] for r in rows if r["class"] == "droids"}, key=stable_rank)
    pair = set(droid_ids[:2])
    for r in rows:
        if r["figure_id"] in pair:
            r.update(source="starter", notes=f"Droid {r['figure_id']} — fig_num fig-999999 (likely)")
    write_figures(ws.figures_csv, rows)
    with (ws.results_dir / "split.csv").open("w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)                                   # every photo trains, so the pair is in train
        w.writerow(["photo", "figure_id", "class", "split"])
        for r in rows:
            w.writerow([r["photo"], r["figure_id"], r["class"], "train"])
    _, _, p_tr, _, _, p_val = load_train_val(ws, size=32)
    pair_photos = {r["photo"] for r in rows if r["figure_id"] in pair}
    assert p_val and len(pair_photos) == 4
    assert pair_photos <= set(p_tr) or pair_photos <= set(p_val)


def test_load_train_val_is_deterministic(tmp_path):
    from campkit.dataset import load_train_val
    ws = five_figures_per_class_team(tmp_path)
    first = load_train_val(ws, size=32)
    second = load_train_val(ws, size=32)
    assert first[2] == second[2] and first[5] == second[5]
    assert first[2] and first[5]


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

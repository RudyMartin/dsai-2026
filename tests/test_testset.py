import random
from collections import Counter
from pathlib import Path

import pytest

from campkit.check import stable_rank
from campkit.paths import CLASSES
from campkit.testset import (TEST_SET_COLUMNS, build_balanced_test_set, read_test_set,
                             select_balanced, candidate_photos, write_test_set)
from test_webphotos import fake_repo, starter_fig_num

ROOT = Path(__file__).resolve().parent.parent


def test_exactly_per_class_rows_per_class_and_one_per_figure(tmp_path):
    repo = fake_repo(tmp_path, n_starter=2, n_web=2)
    rows = build_balanced_test_set(repo, per_class=2)
    assert all(list(r) == TEST_SET_COLUMNS == ["photo", "class", "figure_key", "source"] for r in rows)
    assert Counter(r["class"] for r in rows) == {c: 2 for c in CLASSES}
    assert len({r["figure_key"] for r in rows}) == len(rows) == 10
    for r in rows:
        assert (repo / r["photo"]).is_file()


def test_starter_figures_are_preferred(tmp_path):
    repo = fake_repo(tmp_path, n_starter=1, n_web=4)
    rows = build_balanced_test_set(repo, per_class=2)
    for i, cls in enumerate(CLASSES):
        mine = [r for r in rows if r["class"] == cls]
        assert sorted(r["source"] for r in mine) == ["starter", "web"]
        starter = next(r for r in mine if r["source"] == "starter")
        assert starter["figure_key"] == starter_fig_num(i, 0)
        options = [f"DATA/starter/{cls}/s0_{k}.jpg" for k in range(2)]
        assert starter["photo"] == min(options, key=stable_rank)       # lowest-ranked photo of the figure


def test_web_rows_use_repo_paths_and_their_lowest_ranked_photo(tmp_path):
    repo = fake_repo(tmp_path, n_starter=0, n_web=3)
    rows = build_balanced_test_set(repo, per_class=1)
    for r in rows:
        assert r["source"] == "web" and r["photo"].startswith("DATA/web/")
        same_fig = [c["photo"] for c in candidate_photos(repo) if c["figure_key"] == r["figure_key"]]
        assert same_fig and r["photo"] == min(same_fig, key=stable_rank)


def test_skipped_web_rows_are_never_candidates(tmp_path):
    repo = fake_repo(tmp_path)
    photos = {c["photo"] for c in candidate_photos(repo)}
    for bad in ("T1_noclass.jpg", "T1_nofig.jpg", "T1_dup.jpg", "T1_broken.jpg"):
        assert not [p for p in photos if p.endswith(bad)]
    assert len(photos) == 20 + 20                                 # 20 starter + 20 web photos


def test_builder_is_deterministic(tmp_path):
    repo = fake_repo(tmp_path, n_starter=1, n_web=4)
    assert build_balanced_test_set(repo, per_class=3) == build_balanced_test_set(repo, per_class=3)


def test_selection_does_not_depend_on_input_order(tmp_path):
    repo = fake_repo(tmp_path, n_starter=1, n_web=4)
    candidates = candidate_photos(repo)
    want = select_balanced(candidates, per_class=3)
    for seed in range(5):
        shuffled = list(candidates)
        random.Random(seed).shuffle(shuffled)
        assert select_balanced(shuffled, per_class=3) == want


def test_builder_does_not_depend_on_manifest_row_order(tmp_path):
    repo = fake_repo(tmp_path, n_starter=1, n_web=4)
    want = build_balanced_test_set(repo, per_class=3)
    for manifest in (repo / "DATA" / "web").glob("*/manifest.csv"):
        header, *lines = manifest.read_text(encoding="utf-8").splitlines(keepends=True)
        manifest.write_text(header + "".join(reversed(lines)), encoding="utf-8")
    assert build_balanced_test_set(repo, per_class=3) == want


def test_too_few_figures_in_a_class_is_a_value_error(tmp_path):
    repo = fake_repo(tmp_path, n_starter=2, n_web=1)              # 3 figures per class
    assert len(build_balanced_test_set(repo, per_class=1)) == 5  # 1 test + 2 left for training
    with pytest.raises(ValueError, match="droids"):
        build_balanced_test_set(repo, per_class=2)               # would leave only 1 for training


def test_write_then_read_round_trips(tmp_path):
    repo = fake_repo(tmp_path)
    rows = build_balanced_test_set(repo, per_class=2)
    path = tmp_path / "out" / "test_set.csv"
    write_test_set(path, rows)
    assert path.read_text(encoding="utf-8").splitlines()[0] == "photo,class,figure_key,source"
    assert read_test_set(path) == rows


# ---- the real repo data ----

def test_builder_on_the_repo_gives_4_figures_per_class_each_once_and_every_photo_exists():
    rows = build_balanced_test_set(ROOT)
    assert len(rows) == 20
    assert Counter(r["class"] for r in rows) == {c: 4 for c in CLASSES}
    keys = [r["figure_key"] for r in rows]
    assert len(set(keys)) == len(keys)
    for r in rows:
        assert (ROOT / r["photo"]).is_file(), r["photo"]


def test_committed_test_set_matches_the_builder():
    committed = read_test_set(ROOT / "DATA" / "test_set.csv")
    assert committed == build_balanced_test_set(ROOT)
    assert len(committed) == 20
    assert Counter(r["class"] for r in committed) == {c: 4 for c in CLASSES}

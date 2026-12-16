import hashlib
import random
from collections import Counter
from pathlib import Path

import pytest

from campkit.check import stable_rank
from campkit.paths import CLASSES
from campkit.testset import (TEST_SET_COLUMNS, build_balanced_test_set, read_test_set,
                             select_balanced, candidate_photos, write_test_set)
from campkit.webphotos import web_photo_rows
from test_webphotos import fake_repo, starter_fig_num, web_fig_num

ROOT = Path(__file__).resolve().parent.parent


def test_exactly_per_class_rows_per_class_and_one_per_figure(tmp_path):
    repo = fake_repo(tmp_path, n_starter=2, n_web=2)
    rows = build_balanced_test_set(repo, per_class=2)
    assert all(list(r) == TEST_SET_COLUMNS == ["photo", "class", "figure_key", "source", "note"] for r in rows)
    assert all(r["note"] == "" for r in rows)                     # every fake figure is exact: no fills
    assert Counter(r["class"] for r in rows) == {c: 2 for c in CLASSES}
    assert len({r["figure_key"] for r in rows}) == len(rows) == 10
    for r in rows:
        assert (repo / r["photo"]).is_file()


def _sources(rows, cls):
    return Counter(r["source"] for r in rows if r["class"] == cls)


def test_sources_are_mixed_two_starter_and_two_web_figures_ranked_within_each_source(tmp_path):
    repo = fake_repo(tmp_path, n_starter=3, n_web=3)
    rows = build_balanced_test_set(repo, per_class=4)
    for i, cls in enumerate(CLASSES):
        assert _sources(rows, cls) == {"starter": 2, "web": 2}
        keys = {r["figure_key"] for r in rows if r["class"] == cls}
        starter_keys = sorted((starter_fig_num(i, f) for f in range(3)), key=stable_rank)[:2]
        web_keys = sorted((web_fig_num(i, f) for f in range(3)), key=stable_rank)[:2]
        assert keys == set(starter_keys) | set(web_keys)


def test_a_source_with_too_few_figures_is_filled_from_the_other(tmp_path):
    rows = build_balanced_test_set(fake_repo(tmp_path / "a", n_starter=1, n_web=5), per_class=4)
    assert all(_sources(rows, c) == {"starter": 1, "web": 3} for c in CLASSES)
    rows = build_balanced_test_set(fake_repo(tmp_path / "b", n_starter=5, n_web=1), per_class=4)
    assert all(_sources(rows, c) == {"starter": 3, "web": 1} for c in CLASSES)


def test_a_test_starter_figure_uses_its_lowest_ranked_photo(tmp_path):
    repo = fake_repo(tmp_path, n_starter=1, n_web=4)
    rows = build_balanced_test_set(repo, per_class=2)
    for i, cls in enumerate(CLASSES):
        starter = [r for r in rows if r["class"] == cls and r["source"] == "starter"]
        assert len(starter) == 1 and starter[0]["figure_key"] == starter_fig_num(i, 0)
        options = [f"DATA/starter/{cls}/s0_{k}.jpg" for k in range(2)]
        assert starter[0]["photo"] == min(options, key=stable_rank)    # lowest-ranked photo of the figure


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
    for bad in ("T1_noclass.jpg", "T1_nofig.jpg", "T1_dup.jpg", "T1_broken.jpg", "T1_group.jpg"):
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
    assert path.read_text(encoding="utf-8").splitlines()[0] == "photo,class,figure_key,source,note"
    assert read_test_set(path) == rows


# ---- well-identified test figures ----

def _figure_keys(rows, cls, source=None):
    return {r["figure_key"] for r in rows if r["class"] == cls and source in (None, r["source"])}


def test_candidates_carry_their_identification(tmp_path):
    repo = fake_repo(tmp_path, n_starter=2, n_web=2, weak_starter=1, weak_web=1)
    ids = {(c["source"], c["figure_key"]): c["identification"] for c in candidate_photos(repo)}
    for i in range(len(CLASSES)):
        assert ids[("starter", starter_fig_num(i, 0))] == "character-only"
        assert ids[("starter", starter_fig_num(i, 1))] == "exact"
        assert ids[("web", web_fig_num(i, 0))] == "generic"
        assert ids[("web", web_fig_num(i, 1))] == "exact"


def test_weakly_identified_figures_are_not_test_figures_when_enough_are_well_identified(tmp_path):
    repo = fake_repo(tmp_path, n_starter=3, n_web=3, weak_starter=1, weak_web=1)
    rows = build_balanced_test_set(repo, per_class=4)
    for i, cls in enumerate(CLASSES):
        assert _sources(rows, cls) == {"starter": 2, "web": 2}
        assert _figure_keys(rows, cls) == {starter_fig_num(i, 1), starter_fig_num(i, 2),
                                           web_fig_num(i, 1), web_fig_num(i, 2)}
    assert all(r["note"] == "" for r in rows)


def test_the_mix_rebalances_inside_the_well_identified_pool_before_any_fill(tmp_path):
    repo = fake_repo(tmp_path, n_starter=3, n_web=4, weak_starter=2)   # 1 good starter, 4 good web
    rows = build_balanced_test_set(repo, per_class=4)
    for i, cls in enumerate(CLASSES):
        assert _sources(rows, cls) == {"starter": 1, "web": 3}
        assert _figure_keys(rows, cls, "starter") == {starter_fig_num(i, 2)}
    assert all(r["note"] == "" for r in rows)


def test_weak_figures_only_fill_a_class_that_would_be_short_and_each_fill_is_noted(tmp_path):
    repo = fake_repo(tmp_path, n_starter=3, n_web=3, weak_starter=2, weak_web=2)   # 1 + 1 good
    rows = build_balanced_test_set(repo, per_class=4)
    for i, cls in enumerate(CLASSES):
        mine = [r for r in rows if r["class"] == cls]
        assert len(mine) == 4 and _sources(rows, cls) == {"starter": 2, "web": 2}
        good = [r for r in mine if r["note"] == ""]
        assert {r["figure_key"] for r in good} == {starter_fig_num(i, 2), web_fig_num(i, 2)}
        fills = {r["source"]: r for r in mine if r["note"]}
        assert fills["starter"]["note"] == "filled: character-level identification"
        assert fills["web"]["note"] == "filled: generic identification"
        weak_starter = sorted((starter_fig_num(i, f) for f in range(2)), key=stable_rank)
        weak_web = sorted((web_fig_num(i, f) for f in range(2)), key=stable_rank)
        assert fills["starter"]["figure_key"] == weak_starter[0]     # ranked, like every other pick
        assert fills["web"]["figure_key"] == weak_web[0]


def test_unknown_identifications_fill_too_and_are_noted_as_unknown(tmp_path):
    repo = fake_repo(tmp_path, n_starter=3, n_web=3, weak_starter=3, weak_web=3,
                     weak_starter_label="unknown", weak_web_label="")
    rows = build_balanced_test_set(repo, per_class=4)
    assert len(rows) == 20
    assert all(r["note"] == "filled: unknown identification" for r in rows)
    assert all(_sources(rows, c) == {"starter": 2, "web": 2} for c in CLASSES)


def test_write_then_read_keeps_the_fill_notes(tmp_path):
    repo = fake_repo(tmp_path, n_starter=3, n_web=3, weak_starter=2, weak_web=2)
    rows = build_balanced_test_set(repo, per_class=4)
    path = tmp_path / "out" / "test_set.csv"
    write_test_set(path, rows)
    assert read_test_set(path) == rows
    assert sum(1 for r in read_test_set(path) if r["note"]) == 10


def test_a_test_set_without_a_note_column_still_reads(tmp_path):
    path = tmp_path / "old.csv"
    path.write_text("photo,class,figure_key,source\nDATA/starter/droids/a.jpg,droids,fig-000001,starter\n",
                    encoding="utf-8")
    assert read_test_set(path) == [{"photo": "DATA/starter/droids/a.jpg", "class": "droids",
                                    "figure_key": "fig-000001", "source": "starter", "note": ""}]


# ---- the real repo data ----

def test_builder_on_the_repo_gives_4_figures_per_class_each_once_and_every_photo_exists():
    rows = build_balanced_test_set(ROOT)
    assert len(rows) == 20
    assert Counter(r["class"] for r in rows) == {c: 4 for c in CLASSES}
    candidates = candidate_photos(ROOT)
    ident = {c["photo"]: c["identification"] for c in candidates}
    for r in rows:
        if r["note"] == "":
            assert ident[r["photo"]] in ("exact", "likely"), r
        else:
            assert r["note"].startswith("filled: ") and ident[r["photo"]] not in ("exact", "likely"), r
    for cls in CLASSES:
        good = {(c["source"], c["figure_key"]) for c in candidates
                if c["class"] == cls and c["identification"] in ("exact", "likely")}
        n_fills = sum(1 for r in rows if r["class"] == cls and r["note"])
        assert n_fills == max(0, 4 - len({k for _, k in good})), cls
        if sum(s == "starter" for s, _ in good) >= 2 and sum(s == "web" for s, _ in good) >= 2:
            assert _sources(rows, cls) == {"starter": 2, "web": 2}, cls
    assert not [r for r in rows if r["photo"].endswith("T2_group_001.jpg")]
    keys = [r["figure_key"] for r in rows]
    assert len(set(keys)) == len(keys)
    for r in rows:
        assert (ROOT / r["photo"]).is_file(), r["photo"]


def _sha1(path):
    return hashlib.sha1(Path(path).read_bytes()).hexdigest()


def test_no_two_kept_web_photos_in_the_repo_are_byte_identical():
    rows, _ = web_photo_rows(ROOT)
    seen = {}
    for r in rows:
        seen.setdefault(_sha1(ROOT / r["photo"]), []).append(r["photo"])
    assert [v for v in seen.values() if len(v) > 1] == []


def test_no_training_candidate_photo_is_byte_identical_to_a_test_photo():
    listed = read_test_set(ROOT / "DATA" / "test_set.csv")
    test_hashes = {_sha1(ROOT / t["photo"]): t["photo"] for t in listed}
    in_test = {t["photo"] for t in listed}
    leaks = [(c["photo"], test_hashes[h]) for c in candidate_photos(ROOT)
             if c["photo"] not in in_test and (h := _sha1(ROOT / c["photo"])) in test_hashes]
    assert leaks == []


def test_committed_test_set_matches_the_builder():
    committed = read_test_set(ROOT / "DATA" / "test_set.csv")
    assert committed == build_balanced_test_set(ROOT)
    assert len(committed) == 20
    assert Counter(r["class"] for r in committed) == {c: 4 for c in CLASSES}

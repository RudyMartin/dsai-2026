import csv

from campkit.check import assign_split, check
from campkit.figures import write_figures
from campkit.paths import Workspace
from campkit.photos import add_photos
from conftest import make_image


def team_with(tmp_path, plan):
    """plan: {class: {figure_id: photo_count}}"""
    ws = Workspace(tmp_path / "work")
    i = 0
    for cls, figs in plan.items():
        for fid, n in figs.items():
            srcs = [make_image(tmp_path / "in" / f"{(i := i + 1)}.jpg") for _ in range(n)]
            add_photos(ws, srcs, fid, cls, "red")
    return ws


def test_split_is_by_figure_and_every_class_gets_a_test_figure():
    split = assign_split({"droids": ["F1", "F2", "F3", "F4", "F5"], "aliens": ["A1", "A2"]})
    assert set(split) == {"F1", "F2", "F3", "F4", "F5", "A1", "A2"}
    assert [split[f] for f in ["A1", "A2"]].count("test") == 1
    assert [split[f] for f in ["F1", "F2", "F3", "F4", "F5"]].count("test") == 1


def test_split_is_stable():
    figs = {"droids": [f"F{i}" for i in range(20)]}
    assert assign_split(figs) == assign_split(figs)


def test_clean_team_passes_and_writes_split_csv(tmp_path):
    ws = team_with(tmp_path, {"droids": {"F1": 2, "F2": 2}, "helmets": {"H1": 1, "H2": 1},
                              "jedi_sith": {"J1": 1, "J2": 1}, "aliens": {"A1": 1, "A2": 1},
                              "humans": {"U1": 1, "U2": 1}})
    report = check(ws)
    assert report.ok, report.problems
    assert report.photos_per_class["droids"] == 4
    assert report.figures_per_class["aliens"] == 2
    with (ws.results_dir / "split.csv").open() as f:
        rows = list(csv.DictReader(f))
    assert len(rows) == 12
    by_fig = {}
    for r in rows:
        by_fig.setdefault(r["figure_id"], set()).add(r["split"])
    assert all(len(s) == 1 for s in by_fig.values())   # no figure on both sides


def test_problems_are_reported_in_plain_words(tmp_path):
    ws = team_with(tmp_path, {"droids": {"F1": 1}})
    stray = make_image(ws.class_dir("humans") / "stray.jpg")
    rows = [
        {"photo": "photos/droids/red_F1_001.jpg", "figure_id": "F1", "class": "droids", "source": "team"},
        {"photo": "photos/droids/missing.jpg", "figure_id": "F9", "class": "droids", "source": "team"},
        {"photo": "photos/aliens/x.jpg", "figure_id": "F1", "class": "aliens", "source": "team"},
        {"photo": "photos/droids/y.jpg", "figure_id": "F5", "class": "wookiees", "source": "team"},
    ]
    write_figures(ws.figures_csv, rows)
    problems = "\n".join(check(ws).problems)
    assert "photo not found: photos/droids/missing.jpg" in problems
    assert "unknown class 'wookiees'" in problems
    assert "figure F1 is labelled as more than one class" in problems
    assert "not in figures.csv: photos/humans/stray.jpg" in problems
    assert "helmets has fewer than 2 figures" in problems


def row(photo, figure_id="F1", cls="droids"):
    return {"photo": photo, "figure_id": figure_id, "class": cls, "source": "team"}


def test_sideways_photo_is_reported_and_left_out_of_the_split(tmp_path):
    ws = Workspace(tmp_path / "work")
    make_image(ws.class_dir("droids") / "sideways.jpg", orientation=6)
    make_image(ws.class_dir("droids") / "fine.jpg")
    write_figures(ws.figures_csv, [row("photos/droids/sideways.jpg"),
                                   row("photos/droids/fine.jpg", "F2")])
    report = check(ws)
    problems = "\n".join(report.problems)
    assert report.photos_per_class["droids"] == 1     # only fine.jpg counts
    assert report.figures_per_class["droids"] == 1    # F1 (sideways) is excluded, F2 remains
    assert "stored sideways" in problems
    assert "photos/droids/sideways.jpg" in problems
    with (ws.results_dir / "split.csv").open() as f:
        photos = [r["photo"] for r in csv.DictReader(f)]
    assert "photos/droids/sideways.jpg" not in photos
    assert "photos/droids/fine.jpg" in photos


def test_corrupt_photo_is_reported_and_does_not_crash(tmp_path):
    ws = Workspace(tmp_path / "work")
    bad = ws.class_dir("droids") / "bad.jpg"
    bad.parent.mkdir(parents=True, exist_ok=True)
    bad.write_bytes(b"\xff\xd8\xff\xe0 not really a jpeg")
    write_figures(ws.figures_csv, [row("photos/droids/bad.jpg")])
    problems = "\n".join(check(ws).problems)
    assert "cannot be opened" in problems


def test_hidden_files_are_not_reported_as_strays(tmp_path):
    ws = Workspace(tmp_path / "work")
    make_image(ws.class_dir("droids") / "a.jpg")
    (ws.class_dir("droids") / ".DS_Store").write_bytes(b"x")
    (ws.class_dir("droids") / "Thumbs.db").write_bytes(b"x")
    make_image(ws.class_dir("droids") / "stray.jpg")   # positive control: a real unlisted photo IS reported
    write_figures(ws.figures_csv, [row("photos/droids/a.jpg")])
    problems = "\n".join(check(ws).problems)
    assert "not in figures.csv: photos/droids/stray.jpg" in problems
    assert ".DS_Store" not in problems
    assert "Thumbs.db" not in problems


def test_empty_figure_id_and_repeated_photo_are_reported(tmp_path):
    ws = Workspace(tmp_path / "work")
    make_image(ws.class_dir("droids") / "a.jpg")
    write_figures(ws.figures_csv, [row("photos/droids/a.jpg", ""),
                                   row("photos/droids/a.jpg", "F1"),
                                   row("photos/droids/a.jpg", "F1")])
    problems = "\n".join(check(ws).problems)
    assert "figure_id is empty" in problems
    assert "photo listed twice" in problems


def test_split_has_pinned_size_and_ignores_input_order():
    figs = [f"F{i}" for i in range(20)]
    split = assign_split({"droids": figs})
    assert list(split.values()).count("test") == 4
    assert assign_split({"droids": list(reversed(figs))}) == split
    # golden set comes from sha1 ranking and must never change: changing it silently moves figures between train and test
    assert {f for f, s in split.items() if s == "test"} == {"F0", "F8", "F17", "F19"}


def test_stable_rank_is_public_and_shared_with_the_dataset_module():
    from campkit import check as check_mod, dataset
    assert check_mod.stable_rank("F1") == check_mod.stable_rank("F1")
    assert check_mod.stable_rank("F1") != check_mod.stable_rank("F2")
    assert dataset.stable_rank is check_mod.stable_rank

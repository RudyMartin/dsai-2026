import os
import zipfile

import pytest

from campkit.figures import read_figures, write_figures
from campkit.paths import Workspace
from campkit.photos import add_photos
from campkit.workzip import load_work, save_work
from conftest import make_image


def test_round_trip_restores_team_work_but_not_starter(tmp_path):
    ws = Workspace(tmp_path / "a")
    add_photos(ws, [make_image(tmp_path / "in" / "1.jpg")], "F1", "droids", "red")
    make_image(ws.class_dir("droids") / "starter_sw_001.jpg")
    ws.team_file.write_text("red")
    z = save_work(ws, tmp_path / "team_work.zip")
    with zipfile.ZipFile(z) as f:
        names = f.namelist()
    assert "figures.csv" in names and "team.txt" in names
    assert "photos/droids/red_F1_001.jpg" in names
    assert not any("starter_" in n for n in names)

    fresh = Workspace(tmp_path / "b")
    assert load_work(fresh, z) == len(names)
    assert (fresh.root / "photos/droids/red_F1_001.jpg").is_file()


def test_round_trip_keeps_file_contents(tmp_path):
    ws = Workspace(tmp_path / "a")
    add_photos(ws, [make_image(tmp_path / "in" / "1.jpg")], "F1", "droids", "red")
    ws.team_file.write_text("red")
    z = save_work(ws, tmp_path / "team_work.zip")

    fresh = Workspace(tmp_path / "b")
    load_work(fresh, z)
    assert fresh.figures_csv.read_bytes() == ws.figures_csv.read_bytes()
    assert fresh.team_file.read_text() == "red"


@pytest.mark.parametrize("bad", ["../escape.txt", "/abs.txt", "other.txt", "photos/../../x.txt"])
def test_load_refuses_paths_outside_the_workspace(tmp_path, bad):
    z = tmp_path / "evil.zip"
    with zipfile.ZipFile(z, "w") as f:
        f.writestr("team.txt", "fine")
        f.writestr(bad, "x")
    target = Workspace(tmp_path / "w")
    with pytest.raises(ValueError, match="refusing to load"):
        load_work(target, z)
    leftovers = [p for p in target.root.rglob("*") if p.is_file()] if target.root.exists() else []
    assert leftovers == []


def test_load_skips_starter_photos(tmp_path):
    z = tmp_path / "t.zip"
    with zipfile.ZipFile(z, "w") as f:
        f.writestr("photos/droids/starter_sw_001.jpg", "starter")
        f.writestr("photos/droids/red_F1_001.jpg", "mine")
    ws = Workspace(tmp_path / "w")
    assert load_work(ws, z) == 1
    assert not (ws.root / "photos/droids/starter_sw_001.jpg").exists()
    assert (ws.root / "photos/droids/red_F1_001.jpg").is_file()


def test_load_refuses_to_overwrite_existing_work(tmp_path):
    src = Workspace(tmp_path / "a")
    add_photos(src, [make_image(tmp_path / "in" / "1.jpg")], "F1", "droids", "red")
    z = save_work(src, tmp_path / "team_work.zip")

    ws = Workspace(tmp_path / "b")
    add_photos(ws, [make_image(tmp_path / "in" / "2.jpg")], "F9", "aliens", "red")
    before = ws.figures_csv.read_bytes()
    with pytest.raises(ValueError, match="your team's work is already loaded here; use --replace"):
        load_work(ws, z)
    assert ws.figures_csv.read_bytes() == before
    assert not (ws.root / "photos/droids/red_F1_001.jpg").exists()

    assert load_work(ws, z, replace=True) >= 1
    assert ws.figures_csv.read_bytes() == src.figures_csv.read_bytes()


def _starter_only_workspace(root):
    ws = Workspace(root)
    ws.root.mkdir(parents=True)
    write_figures(ws.figures_csv, [{"photo": "photos/droids/starter_sw_001.jpg", "figure_id": "S001",
                                    "class": "droids", "source": "starter", "team": ""}])
    return ws


def test_load_works_without_replace_after_setup_only(tmp_path):
    src = Workspace(tmp_path / "a")
    add_photos(src, [make_image(tmp_path / "in" / "1.jpg")], "F1", "droids", "red")
    z = save_work(src, tmp_path / "team_work.zip")
    ws = _starter_only_workspace(tmp_path / "b")
    assert load_work(ws, z) >= 1
    assert (ws.root / "photos/droids/red_F1_001.jpg").is_file()


def test_load_refused_when_workspace_has_a_team_row(tmp_path):
    z = tmp_path / "t.zip"
    with zipfile.ZipFile(z, "w") as f:
        f.writestr("team.txt", "red")
    ws = _starter_only_workspace(tmp_path / "b")
    write_figures(ws.figures_csv, read_figures(ws.figures_csv) + [
        {"photo": "photos/droids/red_F1_001.jpg", "figure_id": "F1", "class": "droids",
         "source": "team", "team": "red"}])
    with pytest.raises(ValueError, match="--replace"):
        load_work(ws, z)


@pytest.mark.parametrize("bad", ["../escape.txt", "/abs.txt", "other.txt"])
def test_bad_members_are_refused_even_with_replace(tmp_path, bad):
    z = tmp_path / "evil.zip"
    with zipfile.ZipFile(z, "w") as f:
        f.writestr(bad, "x")
    with pytest.raises(ValueError, match="refusing to load"):
        load_work(Workspace(tmp_path / "w"), z, replace=True)


def test_save_handles_photos_with_very_old_timestamps(tmp_path):
    ws = Workspace(tmp_path / "a")
    add_photos(ws, [make_image(tmp_path / "in" / "1.jpg")], "F1", "droids", "red")
    old = ws.class_dir("droids") / "red_F1_001.jpg"
    os.utime(old, (0, 0))
    z = save_work(ws, tmp_path / "team_work.zip")
    with zipfile.ZipFile(z) as f:
        assert "photos/droids/red_F1_001.jpg" in f.namelist()


def test_unreadable_figures_csv_points_to_replace(tmp_path):
    ws = Workspace(tmp_path / "w")
    ws.root.mkdir(parents=True)
    ws.figures_csv.write_text("not,a,figures,file\n")
    z = tmp_path / "team_work.zip"
    with zipfile.ZipFile(z, "w") as f:
        f.writestr("team.txt", "red")
    with pytest.raises(ValueError, match="--replace"):
        load_work(ws, z)
    assert load_work(ws, z, replace=True) == 1

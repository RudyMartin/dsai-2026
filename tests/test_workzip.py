import zipfile

import pytest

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
    names = zipfile.ZipFile(z).namelist()
    assert "figures.csv" in names and "team.txt" in names
    assert "photos/droids/red_F1_001.jpg" in names
    assert not any("starter_" in n for n in names)

    fresh = Workspace(tmp_path / "b")
    assert load_work(fresh, z) == len(names)
    assert (fresh.root / "photos/droids/red_F1_001.jpg").is_file()


def test_load_refuses_paths_outside_the_workspace(tmp_path):
    z = tmp_path / "evil.zip"
    with zipfile.ZipFile(z, "w") as f:
        f.writestr("../escape.txt", "x")
    with pytest.raises(ValueError, match="escape.txt"):
        load_work(Workspace(tmp_path / "w"), z)

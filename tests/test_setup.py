from campkit.figures import read_figures, write_figures
from campkit.paths import Workspace
from campkit.setup import setup, version_mismatches
from conftest import make_image


def fake_repo(tmp_path):
    repo = tmp_path / "repo"
    make_image(repo / "DATA/starter/droids/sw_010.jpg")
    write_figures(repo / "DATA/starter/figures.csv",
                  [{"photo": "droids/sw_010.jpg", "figure_id": "S010", "class": "droids", "source": "starter"}])
    return repo


def test_setup_copies_starter_once_and_records_team(tmp_path):
    repo, ws = fake_repo(tmp_path), Workspace(tmp_path / "work")
    setup(ws, repo, "red")
    setup(ws, repo, "red")                                   # running twice is safe
    rows = read_figures(ws.figures_csv)
    assert [r["photo"] for r in rows] == ["photos/droids/starter_sw_010.jpg"]
    assert rows[0]["source"] == "starter"
    assert (ws.root / rows[0]["photo"]).is_file()
    assert ws.team_file.read_text().strip() == "red"


def test_version_mismatch_is_reported(tmp_path):
    req = tmp_path / "requirements.txt"
    req.write_text("pytest==0.0.1\n")
    assert version_mismatches(req) == ["pytest: installed " + __import__("pytest").__version__ + ", camp needs 0.0.1"]

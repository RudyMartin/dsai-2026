import json
import subprocess
import sys
from pathlib import Path

from conftest import make_image

CAMP = Path(__file__).resolve().parent.parent / "SCRIPTS" / "camp.py"


def camp(work, *args):
    return subprocess.run([sys.executable, str(CAMP), "--work", str(work), *args],
                          capture_output=True, text=True)


def add_all(work, tmp_path):
    for cls, figs in {"droids": ["F1", "F2"], "helmets": ["H1", "H2"], "jedi_sith": ["J1", "J2"],
                      "aliens": ["A1", "A2"], "humans": ["U1", "U2"]}.items():
        for fid in figs:
            img = make_image(tmp_path / "in" / f"{fid}.jpg")
            r = camp(work, "add-photos", "--figure", fid, "--class", cls, str(img))
            assert r.returncode == 0, r.stderr


def test_full_day1_flow(tmp_path):
    work = tmp_path / "work"
    assert camp(work, "setup", "--team", "red").returncode == 0
    add_all(work, tmp_path)
    r = camp(work, "check")
    assert r.returncode == 0, r.stdout + r.stderr
    assert "Ready to train" in r.stdout
    r = camp(work, "save", "--out", str(tmp_path / "team_work.zip"))
    assert r.returncode == 0 and (tmp_path / "team_work.zip").is_file()


def test_check_problems_give_exit_code_1(tmp_path):
    work = tmp_path / "work"
    camp(work, "setup", "--team", "red")
    header = (work / "figures.csv").read_text(encoding="utf-8").splitlines()[0]
    (work / "figures.csv").write_text(header + "\n", encoding="utf-8")   # starter set alone would pass
    r = camp(work, "check")
    assert r.returncode == 1
    assert "fewer than 2 figures" in r.stdout


def test_bad_class_is_a_friendly_error(tmp_path):
    work = tmp_path / "work"
    img = make_image(tmp_path / "a.jpg")
    r = camp(work, "add-photos", "--figure", "F1", "--class", "wookiees", str(img))
    assert r.returncode == 1
    assert "use one of: droids" in r.stdout
    assert "Traceback" not in r.stderr


def test_load_needs_replace_when_work_exists(tmp_path):
    work = tmp_path / "work"
    camp(work, "setup", "--team", "red")
    add_all(work, tmp_path)
    zip_path = tmp_path / "team_work.zip"
    assert camp(work, "save", "--out", str(zip_path)).returncode == 0
    r = camp(work, "load", str(zip_path))
    assert r.returncode == 1
    assert "--replace" in r.stdout
    r = camp(work, "load", "--replace", str(zip_path))
    assert r.returncode == 0, r.stdout + r.stderr


def test_bad_zip_is_a_friendly_error(tmp_path):
    work = tmp_path / "work"
    bad = tmp_path / "team_work.zip"
    bad.write_text("this is not a zip")
    r = camp(work, "load", str(bad))
    assert r.returncode == 1
    assert "not a team_work.zip" in r.stdout
    assert "Traceback" not in r.stderr


def test_bad_team_name_is_a_friendly_error(tmp_path):
    work = tmp_path / "work"
    r = camp(work, "setup", "--team", "red team")
    assert r.returncode == 1
    assert "team name can only use" in r.stdout
    assert not (work / "team.txt").exists()


def test_heic_photo_gets_the_iphone_hint(tmp_path):
    work = tmp_path / "work"
    heic = tmp_path / "IMG_1.HEIC"
    heic.write_text("pretend this is an iPhone photo")
    r = camp(work, "add-photos", "--figure", "F1", "--class", "droids", str(heic))
    assert r.returncode == 1
    assert ("skipped (iPhone HEIC format — export as JPEG, or set iPhone Settings > Camera > "
            "Formats > Most Compatible): IMG_1.HEIC") in r.stdout
    assert "Traceback" not in r.stderr


def test_other_skipped_files_keep_the_plain_message(tmp_path):
    work = tmp_path / "work"
    note = tmp_path / "notes.txt"
    note.write_text("hello")
    r = camp(work, "add-photos", "--figure", "F1", "--class", "droids", str(note))
    assert "skipped (not a photo we can read): notes.txt" in r.stdout
    assert "HEIC" not in r.stdout


def test_add_photos_with_only_unreadable_files_is_friendly(tmp_path):
    work = tmp_path / "work"
    broken = tmp_path / "broken.jpg"
    broken.write_bytes(b"not a jpeg")
    r = camp(work, "add-photos", "--figure", "F1", "--class", "droids", str(broken))
    assert r.returncode == 1
    assert "Traceback" not in r.stdout and "Traceback" not in r.stderr


def test_train_tiny_from_the_cli(tmp_path):
    work = tmp_path / "work"
    camp(work, "setup", "--team", "red")
    add_all(work, tmp_path)
    r = camp(work, "train", "--tiny", "--epochs", "1")
    assert r.returncode == 0, r.stdout + r.stderr
    assert "Test accuracy" in r.stdout and "Traceback" not in r.stderr
    # setup adds starter figures, so this team has enough figures for a validation set
    assert "validation photos from your training figures to pick the best epoch" in r.stdout
    assert "Not enough training figures" not in r.stdout and "Leakage-trap" not in r.stdout
    assert (work / "results" / "model.keras").is_file()


def test_train_without_enough_figures_says_it_trained_all_epochs(tmp_path):
    work = tmp_path / "work"                       # no setup, so no starter figures: 2 per class
    add_all(work, tmp_path)
    r = camp(work, "train", "--tiny", "--epochs", "1")
    assert r.returncode == 0, r.stdout + r.stderr
    assert ("Not enough training figures per class for a validation set, so it trained all 1 epochs"
            in r.stdout)
    assert "validation photos" not in r.stdout and "Stopped early" not in r.stdout


def test_train_by_photo_says_there_is_no_validation_set(tmp_path):
    work = tmp_path / "work"
    camp(work, "setup", "--team", "red")
    add_all(work, tmp_path)
    r = camp(work, "train", "--tiny", "--epochs", "1", "--by-photo")
    assert r.returncode == 0, r.stdout + r.stderr
    assert "Leakage-trap mode: no validation set; trained all 1 epochs" in r.stdout
    assert "validation photos" not in r.stdout and "Not enough training figures" not in r.stdout


def test_train_with_problems_is_friendly(tmp_path):
    work = tmp_path / "work"
    camp(work, "setup", "--team", "red")
    (work / "figures.csv").write_text("photo,figure_id,class,source,team,sw_id,notes\n")
    r = camp(work, "train", "--tiny", "--epochs", "1")
    assert r.returncode == 1 and "camp check" in r.stdout and "Traceback" not in r.stderr
    # the starter photos are still on disk but no longer listed, so they are the first problems
    assert "(e.g. not in figures.csv: photos/" in r.stdout
    assert "; not in figures.csv: photos/" in r.stdout


def test_threshold_table_and_set_from_the_cli(tmp_path):
    work = tmp_path / "work"
    camp(work, "setup", "--team", "red")
    add_all(work, tmp_path)
    assert camp(work, "train", "--tiny", "--epochs", "1").returncode == 0
    r = camp(work, "threshold")
    assert r.returncode == 0, r.stdout + r.stderr
    assert "best score" in r.stdout
    r = camp(work, "threshold", "--set", "0.8")
    assert r.returncode == 0, r.stdout + r.stderr
    assert json.loads((work / "results" / "config.json").read_text())["threshold"] == 0.8


def test_export_before_training_says_train_first(tmp_path):
    work = tmp_path / "work"
    camp(work, "setup", "--team", "red")
    r = camp(work, "export")
    assert r.returncode == 1 and "train first" in r.stdout
    assert "Traceback" not in r.stdout and "Traceback" not in r.stderr


def test_export_after_training_makes_the_zip(tmp_path):
    work = tmp_path / "work"
    camp(work, "setup", "--team", "red")
    add_all(work, tmp_path)
    assert camp(work, "train", "--tiny", "--epochs", "1").returncode == 0
    r = camp(work, "export")
    assert r.returncode == 0, r.stdout + r.stderr
    assert "give this file to your instructor" in r.stdout
    assert (work / "results" / "model_for_station.zip").is_file()


def test_add_web_photos_from_the_cli_prints_counts_and_check_passes(tmp_path):
    work = tmp_path / "work"
    assert camp(work, "setup", "--team", "instructor").returncode == 0
    r = camp(work, "add-web-photos")
    assert r.returncode == 0, r.stdout + r.stderr
    assert "added:" in r.stdout and "skipped_starter_fig_num:" in r.stdout
    assert "Traceback" not in r.stderr
    r = camp(work, "check")
    assert r.returncode == 0, r.stdout + r.stderr


def test_build_test_set_then_train_with_it_tiny_from_the_cli(tmp_path):
    work = tmp_path / "work"
    camp(work, "setup", "--team", "red")
    add_all(work, tmp_path)
    out = tmp_path / "testset" / "test_set.csv"
    r = camp(work, "build-test-set", "--out", str(out))
    assert r.returncode == 0, r.stdout + r.stderr
    assert out.is_file()
    # the repo test set lists web photos: without them the test set would shrink, so train stops
    r = camp(work, "train", "--tiny", "--epochs", "1", "--test-set", str(out))
    assert r.returncode == 1, r.stdout + r.stderr
    assert "test photo missing from your work folder: DATA/web/" in r.stdout
    assert "(run camp add-web-photos?)" in r.stdout and "Traceback" not in r.stderr
    assert not (work / "results" / "train_report.json").exists()
    # with the web photos added, every listed test photo is there and all 20 are tested
    assert camp(work, "add-web-photos").returncode == 0
    r = camp(work, "train", "--tiny", "--epochs", "1", "--test-set", str(out), "--patience", "5")
    assert r.returncode == 0, r.stdout + r.stderr
    assert "Balanced accuracy" in r.stdout and "Traceback" not in r.stderr
    rep = json.loads((work / "results" / "train_report.json").read_text())
    assert rep["test_set"] is True and "balanced_accuracy" in rep
    assert rep["n_test"] == 20 and rep["patience"] == 5


def test_train_patience_defaults_to_3_from_the_cli(tmp_path):
    work = tmp_path / "work"
    camp(work, "setup", "--team", "red")
    add_all(work, tmp_path)
    r = camp(work, "train", "--tiny", "--epochs", "1")
    assert r.returncode == 0, r.stdout + r.stderr
    assert json.loads((work / "results" / "train_report.json").read_text())["patience"] == 3


def test_threshold_before_training_says_train_first(tmp_path):
    work = tmp_path / "work"
    camp(work, "setup", "--team", "red")
    r = camp(work, "threshold")
    assert r.returncode == 1 and "train first" in r.stdout and "Traceback" not in r.stderr


def test_epochs_and_patience_must_be_whole_numbers_of_at_least_1(tmp_path):
    work = tmp_path / "work"
    for flag, value in (("--epochs", "0"), ("--epochs", "-3"), ("--epochs", "ten"), ("--epochs", "2.5"),
                        ("--patience", "0"), ("--patience", "-1"), ("--patience", "x")):
        r = camp(work, "train", "--tiny", flag, value)
        assert r.returncode == 2, (flag, value, r.stdout + r.stderr)
        assert f"{flag} must be a whole number of at least 1" in r.stderr, (flag, value, r.stderr)
        assert "Traceback" not in r.stderr
    assert not (work / "results" / "train_report.json").exists()

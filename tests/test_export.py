import json
import zipfile

import pytest

from campkit.export import export_model, use_instructor_model
from campkit.paths import Workspace


def test_export_needs_a_model(tmp_path):
    with pytest.raises(FileNotFoundError, match="train first"):
        export_model(Workspace(tmp_path / "w"))


def test_export_packs_model_and_settings(tmp_path):
    ws = Workspace(tmp_path / "w").ensure()
    (ws.results_dir / "model.keras").write_bytes(b"model-bytes")
    ws.team_file.write_text("red\n")
    z = export_model(ws)
    with zipfile.ZipFile(z) as f:
        assert sorted(f.namelist()) == ["model.keras", "station.json"]
        s = json.loads(f.read("station.json"))
    assert s["threshold"] == 0.7 and s["image_size"] == 224 and s["team"] == "red" and len(s["classes"]) == 5


def test_instructor_model_is_used_without_training(tmp_path):
    ws = Workspace(tmp_path / "w")

    def fake_download(url, dest):
        assert url.endswith("/instructor_model.keras")
        dest.write_bytes(b"instructor")

    path = use_instructor_model(ws, download=fake_download)
    assert path.read_bytes() == b"instructor"
    report = json.loads((ws.results_dir / "train_report.json").read_text())
    assert report["split"] == "instructor"
    assert report["accuracy"] is None
    assert report["validation_used"] is False and report["n_val"] == 0

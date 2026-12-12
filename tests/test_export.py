import json
import zipfile

import pytest
import requests

import camp
from campkit.export import _download, export_model, use_instructor_model
from campkit.paths import Workspace


class FakeResponse:
    def __init__(self, status_code=200, content=b"PK\x03\x04model"):
        self.status_code = status_code
        self.content = content


def fake_get(response):
    def get(url, timeout=None):
        if isinstance(response, Exception):
            raise response
        return response
    return get


def good_download(url, dest):
    dest.write_bytes(b"PK-instructor")


def test_existing_team_model_and_report_are_backed_up(tmp_path):
    ws = Workspace(tmp_path / "w").ensure()
    (ws.results_dir / "model.keras").write_bytes(b"PK-team-model")
    (ws.results_dir / "train_report.json").write_text('{"accuracy": 0.9}')
    use_instructor_model(ws, download=good_download)
    assert (ws.results_dir / "model.keras").read_bytes() == b"PK-instructor"
    assert (ws.results_dir / "model_team_backup.keras").read_bytes() == b"PK-team-model"
    assert (ws.results_dir / "train_report_team_backup.json").read_text() == '{"accuracy": 0.9}'
    assert json.loads((ws.results_dir / "train_report.json").read_text())["split"] == "instructor"


def test_older_backup_is_replaced(tmp_path):
    ws = Workspace(tmp_path / "w").ensure()
    (ws.results_dir / "model_team_backup.keras").write_bytes(b"old-backup")
    (ws.results_dir / "model.keras").write_bytes(b"PK-newer-team-model")
    use_instructor_model(ws, download=good_download)
    assert (ws.results_dir / "model_team_backup.keras").read_bytes() == b"PK-newer-team-model"


def test_running_twice_keeps_the_team_backup(tmp_path):
    ws = Workspace(tmp_path / "w").ensure()
    (ws.results_dir / "model.keras").write_bytes(b"PK-team-model")
    use_instructor_model(ws, download=good_download)
    use_instructor_model(ws, download=good_download)
    assert (ws.results_dir / "model_team_backup.keras").read_bytes() == b"PK-team-model"


def test_no_backup_when_there_is_no_team_model(tmp_path):
    ws = Workspace(tmp_path / "w")
    use_instructor_model(ws, download=good_download)
    assert not (ws.results_dir / "model_team_backup.keras").exists()
    assert not (ws.results_dir / "train_report_team_backup.json").exists()


def test_failed_download_leaves_the_team_model_untouched(tmp_path):
    ws = Workspace(tmp_path / "w").ensure()
    (ws.results_dir / "model.keras").write_bytes(b"PK-team-model")
    (ws.results_dir / "train_report.json").write_text('{"accuracy": 0.9}')

    def failing(url, dest):
        raise ValueError("the download was not a model file; ask an instructor")

    with pytest.raises(ValueError, match="instructor"):
        use_instructor_model(ws, download=failing)
    assert (ws.results_dir / "model.keras").read_bytes() == b"PK-team-model"
    assert (ws.results_dir / "train_report.json").read_text() == '{"accuracy": 0.9}'
    assert sorted(p.name for p in ws.results_dir.iterdir()) == ["model.keras", "train_report.json"]


def test_download_404_mentions_instructor(tmp_path, monkeypatch):
    monkeypatch.setattr(requests, "get", fake_get(FakeResponse(404, b"")))
    with pytest.raises(ValueError, match="instructor"):
        _download("https://example.test/m.keras", tmp_path / "m.keras")


def test_download_network_error_is_plain_english(tmp_path, monkeypatch):
    err = requests.exceptions.ConnectionError("HTTPSConnectionPool(host='github.com'): Max retries")
    monkeypatch.setattr(requests, "get", fake_get(err))
    with pytest.raises(ValueError) as e:
        _download("https://example.test/m.keras", tmp_path / "m.keras")
    assert "could not reach GitHub" in str(e.value)
    assert "HTTPSConnectionPool" not in str(e.value)
    assert not (tmp_path / "m.keras").exists()


def test_download_rejects_a_non_model_body(tmp_path, monkeypatch):
    monkeypatch.setattr(requests, "get", fake_get(FakeResponse(200, b"<html>")))
    dest = tmp_path / "m.keras"
    with pytest.raises(ValueError, match="not a model file"):
        _download("https://example.test/m.keras", dest)
    assert not dest.exists()
    assert not (tmp_path / "m.keras.part").exists()


def test_download_rejects_an_empty_body(tmp_path, monkeypatch):
    monkeypatch.setattr(requests, "get", fake_get(FakeResponse(200, b"")))
    dest = tmp_path / "m.keras"
    with pytest.raises(ValueError, match="not a model file"):
        _download("https://example.test/m.keras", dest)
    assert not dest.exists()


def test_download_success_writes_dest_and_no_part_file(tmp_path, monkeypatch):
    monkeypatch.setattr(requests, "get", fake_get(FakeResponse(200, b"PK\x03\x04zipdata")))
    dest = tmp_path / "m.keras"
    _download("https://example.test/m.keras", dest)
    assert dest.read_bytes() == b"PK\x03\x04zipdata"
    assert not (tmp_path / "m.keras.part").exists()


def test_cli_command_tells_the_team_where_their_model_went(tmp_path, monkeypatch, capsys):
    monkeypatch.setattr(requests, "get", fake_get(FakeResponse(200, b"PK\x03\x04instructor")))
    ws = Workspace(tmp_path / "w").ensure()
    (ws.results_dir / "model.keras").write_bytes(b"PK-team-model")
    assert camp.cmd_use_instructor_model(ws, None) == 0
    out = capsys.readouterr().out
    assert "Your own model is saved as results/model_team_backup.keras" in out
    assert "Next: camp threshold, then camp export." in out
    assert (ws.results_dir / "model_team_backup.keras").read_bytes() == b"PK-team-model"


def test_cli_command_is_quiet_about_backups_when_there_was_no_model(tmp_path, monkeypatch, capsys):
    monkeypatch.setattr(requests, "get", fake_get(FakeResponse(200, b"PK\x03\x04instructor")))
    ws = Workspace(tmp_path / "w")
    assert camp.cmd_use_instructor_model(ws, None) == 0
    assert "model_team_backup" not in capsys.readouterr().out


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

"""camp export — pack the team's model for the sorter station.
camp use-instructor-model — the Day 2 fallback when training keeps failing."""
import json
import zipfile
from pathlib import Path

from . import CAMP_TAG
from .dataset import IMAGE_SIZE
from .paths import CLASSES, Workspace
from .threshold import load_config

INSTRUCTOR_MODEL_URL = f"https://github.com/RudyMartin/dsai-2026/releases/download/{CAMP_TAG}/instructor_model.keras"


def export_model(ws: Workspace) -> Path:
    model = ws.results_dir / "model.keras"
    if not model.exists():
        raise FileNotFoundError("no model yet: train first (camp train)")
    team = ws.team_file.read_text().strip() if ws.team_file.exists() else ""
    station = {"classes": list(CLASSES), "threshold": load_config(ws)["threshold"],
               "image_size": IMAGE_SIZE, "camp_tag": CAMP_TAG, "team": team}
    out = ws.results_dir / "model_for_station.zip"
    with zipfile.ZipFile(out, "w", zipfile.ZIP_DEFLATED) as z:
        z.write(model, "model.keras")
        z.writestr("station.json", json.dumps(station, indent=1))
    return out


def _download(url: str, dest: Path) -> None:
    import requests
    r = requests.get(url, timeout=60)
    if r.status_code != 200:
        raise ValueError(f"could not download the instructor model (status {r.status_code}); ask an instructor")
    dest.write_bytes(r.content)


def use_instructor_model(ws: Workspace, download=_download) -> Path:
    ws.ensure()
    dest = ws.results_dir / "model.keras"
    download(INSTRUCTOR_MODEL_URL, dest)
    (ws.results_dir / "train_report.json").write_text(json.dumps(
        {"accuracy": None, "split": "instructor", "validation_used": False, "n_val": 0,
         "classes": list(CLASSES), "camp_tag": CAMP_TAG}, indent=1))
    return dest

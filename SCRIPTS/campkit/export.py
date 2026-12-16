"""camp export — pack the team's model for the sorter station.
camp use-instructor-model — the Day 2 fallback when training keeps failing."""
import json
import os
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
    part = dest.with_suffix(dest.suffix + ".part")
    try:
        try:
            r = requests.get(url, timeout=60)
            body = r.content if r.status_code == 200 else b""
        except requests.exceptions.RequestException:
            raise ValueError("could not reach GitHub to download the instructor model; "
                             "check the internet connection and try again, or ask an instructor") from None
        if r.status_code != 200:
            raise ValueError(f"could not download the instructor model (status {r.status_code}); ask an instructor")
        if not body.startswith(b"PK"):          # a .keras file is a zip
            raise ValueError("the download was not a model file; ask an instructor")
        part.write_bytes(body)
        os.replace(part, dest)
    finally:
        part.unlink(missing_ok=True)


def _is_instructor_report(report: Path) -> bool:
    try:
        return json.loads(report.read_text()).get("split") == "instructor"
    except (OSError, ValueError, AttributeError):
        return False


# The team's own results, moved aside together; the model goes last, so an interrupted backup
# still leaves the team model in place and a second run finishes the job.
TEAM_BACKUPS = (("train_report.json", "train_report_team_backup.json"),
                ("test_predictions.csv", "test_predictions_team_backup.csv"),
                ("confusion.png", "confusion_team_backup.png"),
                ("model.keras", "model_team_backup.keras"))


def use_instructor_model(ws: Workspace, download=_download) -> Path:
    """Swap in the instructor's model. A team's own model, report, test predictions and chart
    are kept as *_team_backup.* (only after the download has fully succeeded), so camp threshold
    never shows the team's table for the instructor's model. The instructor report is written
    (tmp file + os.replace) before the model is swapped in, so the instructor model never sits
    next to a team report."""
    ws.ensure()
    res = ws.results_dir
    dest = res / "model.keras"
    report = res / "train_report.json"
    fresh = res / "model_instructor.keras.tmp"
    report_tmp = res / "train_report.json.tmp"
    try:
        download(INSTRUCTOR_MODEL_URL, fresh)
        if dest.exists() and not _is_instructor_report(report):    # never overwrite a backup with the instructor's own model
            for name, backup in TEAM_BACKUPS:
                if (res / name).exists():
                    os.replace(res / name, res / backup)
        report_tmp.write_text(json.dumps(
            {"accuracy": None, "split": "instructor", "validation_used": False, "n_val": 0,
             "classes": list(CLASSES), "camp_tag": CAMP_TAG}, indent=1))
        os.replace(report_tmp, report)
        os.replace(fresh, dest)
    finally:
        fresh.unlink(missing_ok=True)
        report_tmp.unlink(missing_ok=True)
    return dest

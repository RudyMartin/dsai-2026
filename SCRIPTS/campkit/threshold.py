"""The 'Not sure' bin: only sort a figure when the model is confident enough.

Challenge scoring: +1 right bin, -1 wrong bin, 0 for Not sure. A higher threshold
means fewer mistakes but more figures left unsorted. Pick the trade-off.
"""
import csv
import json
from pathlib import Path

from .paths import Workspace

THRESHOLDS = [round(0.50 + 0.05 * i, 2) for i in range(10)]
DEFAULT_THRESHOLD = 0.7


def read_predictions(ws: Workspace) -> list:
    path = ws.results_dir / "test_predictions.csv"
    if not path.exists():
        raise FileNotFoundError("no test predictions yet: train first (camp train)")
    with path.open(newline="", encoding="utf-8") as f:
        return list(csv.DictReader(f))


def threshold_table(rows: list) -> list:
    table = []
    for t in THRESHOLDS:
        kept = [r for r in rows if float(r["confidence"]) >= t]
        correct = sum(r["true"] == r["predicted"] for r in kept)
        wrong = len(kept) - correct
        table.append({"threshold": t, "sorted": len(kept), "not_sure": len(rows) - len(kept),
                      "correct": correct, "wrong": wrong,
                      "coverage": len(kept) / len(rows) if rows else 0.0,
                      "accuracy": correct / len(kept) if kept else None,
                      "score": correct - wrong})
    return table


def load_config(ws: Workspace) -> dict:
    path = ws.results_dir / "config.json"
    config = json.loads(path.read_text()) if path.exists() else {}
    config.setdefault("threshold", DEFAULT_THRESHOLD)
    return config


def save_threshold(ws: Workspace, t: float) -> Path:
    if not 0 < t < 1:
        raise ValueError(f"the threshold must be between 0 and 1 (got {t})")
    config = load_config(ws)
    config["threshold"] = round(float(t), 2)
    ws.results_dir.mkdir(parents=True, exist_ok=True)
    path = ws.results_dir / "config.json"
    path.write_text(json.dumps(config, indent=1))
    return path

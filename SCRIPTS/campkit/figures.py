"""figures.csv — one row per photo: which physical figure it shows and its class.

figure_id names a physical figure (e.g. F017). Every photo of the same figure
shares one figure_id, which is what keeps the train/test split honest.
"""
import csv
from pathlib import Path

COLUMNS = ["photo", "figure_id", "class", "source", "team", "sw_id", "notes"]
SOURCES = ("starter", "team", "lot", "gem")


def read_figures(path: Path) -> list[dict]:
    if not path.exists():
        return []
    try:
        with path.open(newline="", encoding="utf-8") as f:
            reader = csv.DictReader(f)
            missing = [c for c in COLUMNS if c not in (reader.fieldnames or [])]
            if missing:
                raise ValueError(f"{path.name} is missing columns: {', '.join(missing)}")
            return [{c: (r.get(c) or "").strip() for c in COLUMNS} for r in reader]
    except csv.Error as e:
        raise ValueError(f"{path.name} is damaged and can't be read ({e})") from None


def write_figures(path: Path, rows: list[dict]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=COLUMNS)
        writer.writeheader()
        for r in rows:
            writer.writerow({c: r.get(c, "") for c in COLUMNS})


def append_figures(path: Path, rows: list[dict]) -> None:
    write_figures(path, read_figures(path) + list(rows))

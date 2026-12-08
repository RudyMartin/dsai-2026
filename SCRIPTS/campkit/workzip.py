"""The team's work travels as ONE zip: saved at the end of a session,
loaded at the start of the next. Starter photos are left out (setup restores them)."""
import zipfile
from pathlib import Path, PurePosixPath

from .paths import Workspace

WORK_ITEMS = ("photos", "figures.csv", "results", "team.txt")


def save_work(ws: Workspace, out: Path) -> Path:
    out = Path(out)
    out.parent.mkdir(parents=True, exist_ok=True)
    with zipfile.ZipFile(out, "w", zipfile.ZIP_DEFLATED) as z:
        for item in WORK_ITEMS:
            p = ws.root / item
            files = [p] if p.is_file() else sorted(q for q in p.rglob("*") if q.is_file()) if p.exists() else []
            for f in files:
                if f.name.startswith("starter_"):
                    continue
                z.write(f, f.relative_to(ws.root).as_posix())
    return out


def load_work(ws: Workspace, zip_path: Path) -> int:
    with zipfile.ZipFile(zip_path) as z:
        names = [n for n in z.namelist() if not n.endswith("/")]
        for n in names:
            parts = PurePosixPath(n).parts
            if PurePosixPath(n).is_absolute() or ".." in parts or not parts or parts[0] not in WORK_ITEMS:
                raise ValueError(f"not a team work file, refusing to load: {n}")
        ws.root.mkdir(parents=True, exist_ok=True)
        for n in names:
            z.extract(n, ws.root)
    return len(names)

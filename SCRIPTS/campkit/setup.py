"""camp setup — get a team's workspace ready: folders, starter photos, team name,
and a check that the installed packages are the camp's pinned versions."""
import shutil
from importlib import metadata
from pathlib import Path

from .figures import append_figures, read_figures
from .paths import Workspace


def version_mismatches(requirements: Path) -> list[str]:
    out = []
    for line in requirements.read_text().splitlines():
        line = line.split("#")[0].strip()
        if "==" not in line or line.startswith("-"):
            continue
        name, want = (s.strip() for s in line.split("==", 1))
        try:
            have = metadata.version(name)
        except metadata.PackageNotFoundError:
            out.append(f"{name}: not installed, camp needs {want}")
            continue
        if have != want:
            out.append(f"{name}: installed {have}, camp needs {want}")
    return out


def setup(ws: Workspace, repo_root: Path, team: str) -> list[str]:
    ws.ensure()
    ws.team_file.write_text(team.strip() + "\n")
    starter_dir = repo_root / "DATA" / "starter"
    have = {r["photo"] for r in read_figures(ws.figures_csv)}
    new = []
    for r in read_figures(starter_dir / "figures.csv"):
        rel = f"photos/{r['class']}/starter_{Path(r['photo']).name}"
        if rel in have:
            continue
        shutil.copy2(starter_dir / r["photo"], ws.root / rel)
        new.append({**r, "photo": rel, "source": "starter", "team": ""})
    append_figures(ws.figures_csv, new)
    messages = [f"Team: {team.strip()}", f"Starter photos added: {len(new)}"]
    req = repo_root / "requirements.txt"
    if req.exists():
        mismatches = version_mismatches(req)
        messages += [f"WARNING {m}" for m in mismatches] or ["Packages: all camp versions OK"]
    return messages

"""Add photos of ONE physical figure to the team's work.

Every photo is turned upright (phone rotation applied), converted to RGB and
saved as a .jpg named <team>_<figure_id>_<nnn>.jpg in photos/<class>/.
"""
import re
from dataclasses import dataclass, field
from pathlib import Path

from PIL import Image, ImageOps

from .figures import append_figures, read_figures
from .paths import Workspace

IMAGE_SUFFIXES = {".jpg", ".jpeg", ".png", ".webp"}
NAME_PATTERN = re.compile(r"^[A-Za-z0-9_-]+$")
RESERVED_STARTER_ID = re.compile(r"^S\d{3}$")


@dataclass
class AddResult:
    added: list[str] = field(default_factory=list)
    skipped: list[str] = field(default_factory=list)


def _load_upright_rgb(path: Path) -> Image.Image:
    with Image.open(path) as img:
        img = ImageOps.exif_transpose(img)
        if img.mode in ("RGBA", "LA", "P"):
            img = img.convert("RGBA")
            background = Image.new("RGB", img.size, (255, 255, 255))
            background.paste(img, mask=img.split()[-1])
            return background
        return img.convert("RGB")


def clean_name(value: str, what: str) -> str:
    value = value.strip()
    if not NAME_PATTERN.match(value):
        raise ValueError(f"{what} can only use letters, numbers, - and _ (got {value!r})")
    return value


def add_photos(ws: Workspace, sources: list[Path], figure_id: str, cls: str,
               team: str, source: str = "team", notes: str = "") -> AddResult:
    """Names may only use letters, numbers, - and _ so a photo can never be
    saved outside photos/<class>/. Bad names are rejected before anything is written."""
    figure_id = clean_name(figure_id, "figure name (figure_id)").upper()
    team = clean_name(team, "team name")
    if source != "starter" and RESERVED_STARTER_ID.match(figure_id):
        raise ValueError(f"{figure_id} is a starter figure name (S001-S999 are reserved); "
                         "pick another, like F001")
    dest = ws.ensure().class_dir(cls)          # raises ValueError for an unknown class
    taken = {r["photo"] for r in read_figures(ws.figures_csv)}
    result, rows, n = AddResult(), [], 1
    try:
        for src in sorted(Path(s) for s in sources):
            if src.suffix.lower() not in IMAGE_SUFFIXES:
                result.skipped.append(src.name)
                continue
            try:
                img = _load_upright_rgb(src)
            except Exception:   # never crash on a strange photo
                result.skipped.append(src.name)
                continue
            while True:
                name = f"{team}_{figure_id}_{n:03d}.jpg"
                rel = f"photos/{cls}/{name}"
                n += 1
                if rel not in taken and not (dest / name).exists():
                    break
            try:
                img.save(dest / name, "JPEG", quality=95)
            except OSError:     # e.g. disk full: skip this photo, keep the rest
                result.skipped.append(src.name)
                continue
            taken.add(rel)
            result.added.append(rel)
            rows.append({"photo": rel, "figure_id": figure_id, "class": cls,
                         "source": source, "team": team, "notes": notes})
    finally:
        append_figures(ws.figures_csv, rows)
    return result

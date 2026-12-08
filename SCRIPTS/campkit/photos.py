"""Add photos of ONE physical figure to the team's work.

Every photo is turned upright (phone rotation applied), converted to RGB and
saved as a .jpg named <team>_<figure_id>_<nnn>.jpg in photos/<class>/.
"""
from dataclasses import dataclass, field
from pathlib import Path

from PIL import Image, ImageOps, UnidentifiedImageError

from .figures import append_figures, read_figures
from .paths import Workspace

IMAGE_SUFFIXES = {".jpg", ".jpeg", ".png", ".webp"}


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


def add_photos(ws: Workspace, sources: list[Path], figure_id: str, cls: str,
               team: str, source: str = "team") -> AddResult:
    figure_id = figure_id.strip()
    if not figure_id:
        raise ValueError("figure_id is empty: give every physical figure a name like F017")
    dest = ws.ensure().class_dir(cls)          # raises ValueError for an unknown class
    taken = {r["photo"] for r in read_figures(ws.figures_csv)}
    result, rows, n = AddResult(), [], 1
    for src in sorted(Path(s) for s in sources):
        if src.suffix.lower() not in IMAGE_SUFFIXES:
            result.skipped.append(src.name)
            continue
        try:
            img = _load_upright_rgb(src)
        except (UnidentifiedImageError, OSError):
            result.skipped.append(src.name)
            continue
        while True:
            name = f"{team}_{figure_id}_{n:03d}.jpg"
            rel = f"photos/{cls}/{name}"
            n += 1
            if rel not in taken and not (dest / name).exists():
                break
        img.save(dest / name, "JPEG", quality=95)
        taken.add(rel)
        result.added.append(rel)
        rows.append({"photo": rel, "figure_id": figure_id, "class": cls,
                     "source": source, "team": team})
    append_figures(ws.figures_csv, rows)
    return result

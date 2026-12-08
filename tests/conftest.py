import sys
from pathlib import Path

from PIL import Image

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "SCRIPTS"))


def make_image(path: Path, size=(40, 20), orientation=None, fmt="JPEG") -> Path:
    """Write a small solid image; optionally tag it with an EXIF orientation."""
    path.parent.mkdir(parents=True, exist_ok=True)
    img = Image.new("RGB", size, (200, 30, 30))
    if orientation is None:
        img.save(path, fmt)
    else:
        exif = img.getexif()
        exif[0x0112] = orientation
        img.save(path, fmt, exif=exif)
    return path

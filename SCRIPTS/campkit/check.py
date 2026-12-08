"""camp check — is the team's data ready to train on?

Lists problems in plain words, counts photos and figures per class, and splits
the data into train and test BY FIGURE (all photos of one figure stay together).
The split is written to results/split.csv.
"""
import csv
import hashlib
from dataclasses import dataclass, field

from PIL import Image, UnidentifiedImageError

from .figures import read_figures
from .paths import CLASSES, Workspace


@dataclass
class CheckReport:
    photos_per_class: dict = field(default_factory=dict)
    figures_per_class: dict = field(default_factory=dict)
    problems: list = field(default_factory=list)
    split: dict = field(default_factory=dict)

    @property
    def ok(self) -> bool:
        return not self.problems


def _stable_rank(figure_id: str) -> int:
    return int(hashlib.sha1(figure_id.encode("utf-8")).hexdigest(), 16)


def assign_split(figures_by_class: dict, test_share: float = 0.2) -> dict:
    """Same input -> same split. Each class with 2+ figures gets at least one test figure."""
    split = {}
    for figs in figures_by_class.values():
        ordered = sorted(set(figs), key=_stable_rank)
        n_test = max(1, round(len(ordered) * test_share)) if len(ordered) >= 2 else 0
        for i, fid in enumerate(ordered):
            split[fid] = "test" if i < n_test else "train"
    return split


def check(ws: Workspace) -> CheckReport:
    report = CheckReport()
    rows = read_figures(ws.figures_csv)
    good, seen, classes_of = [], set(), {}
    for n, r in enumerate(rows, start=2):           # row 1 is the header
        where = f"figures.csv row {n}"
        if r["class"] not in CLASSES:
            report.problems.append(f"{where}: unknown class {r['class']!r}")
            continue
        if not r["figure_id"]:
            report.problems.append(f"{where}: figure_id is empty")
            continue
        if r["photo"] in seen:
            report.problems.append(f"{where}: photo listed twice: {r['photo']}")
            continue
        seen.add(r["photo"])
        classes_of.setdefault(r["figure_id"], set()).add(r["class"])
        path = ws.root / r["photo"]
        if not path.is_file():
            report.problems.append(f"{where}: photo not found: {r['photo']}")
            continue
        try:
            with Image.open(path) as img:
                orientation = img.getexif().get(0x0112)   # read before verify(), which ends the image
                img.verify()
        except Exception:   # malformed EXIF/image files can raise almost anything; never crash camp check
            report.problems.append(f"{where}: photo cannot be opened: {r['photo']}")
            continue
        if orientation not in (None, 1):
            report.problems.append(
                f"{where}: photo is stored sideways (rotation tag {orientation}): {r['photo']}"
                " — add it again with camp add-photos")
            continue
        good.append(r)

    for fid, classes in sorted(classes_of.items()):
        if len(classes) > 1:
            report.problems.append(
                f"figure {fid} is labelled as more than one class ({', '.join(sorted(classes))})")

    on_disk = {p.relative_to(ws.root).as_posix()
               for p in ws.photos_dir.rglob("*")
               if p.is_file() and not p.name.startswith(".") and p.name != "Thumbs.db"
               } if ws.photos_dir.exists() else set()
    for stray in sorted(on_disk - seen):
        report.problems.append(f"not in figures.csv: {stray}")

    figures_by_class = {c: sorted({r["figure_id"] for r in good if r["class"] == c}) for c in CLASSES}
    for c in CLASSES:
        report.photos_per_class[c] = sum(1 for r in good if r["class"] == c)
        report.figures_per_class[c] = len(figures_by_class[c])
        if report.figures_per_class[c] < 2:
            report.problems.append(f"{c} has fewer than 2 figures (needs 2+ so one can be tested)")

    report.split = assign_split(figures_by_class)
    ws.results_dir.mkdir(parents=True, exist_ok=True)
    with (ws.results_dir / "split.csv").open("w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(["photo", "figure_id", "class", "split"])
        for r in good:
            w.writerow([r["photo"], r["figure_id"], r["class"], report.split.get(r["figure_id"], "train")])
    return report

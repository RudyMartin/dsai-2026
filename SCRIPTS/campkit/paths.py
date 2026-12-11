"""Where a team's work lives. One folder (the workspace) holds everything:

    work/
      photos/<class>/*.jpg   the team's photos, one folder per class
      figures.csv            one row per photo
      results/               anything the camp commands produce
      team.txt               the team name
"""
from dataclasses import dataclass
from pathlib import Path

CLASSES = ("droids", "helmets", "jedi_sith", "aliens", "humans")


@dataclass(frozen=True)
class Workspace:
    root: Path

    @property
    def photos_dir(self) -> Path:
        return self.root / "photos"

    @property
    def figures_csv(self) -> Path:
        return self.root / "figures.csv"

    @property
    def results_dir(self) -> Path:
        return self.root / "results"

    @property
    def team_file(self) -> Path:
        return self.root / "team.txt"

    def class_dir(self, cls: str) -> Path:
        if cls not in CLASSES:
            raise ValueError(f"unknown class {cls!r}; use one of: {', '.join(CLASSES)}")
        return self.photos_dir / cls

    def ensure(self) -> "Workspace":
        for cls in CLASSES:
            self.class_dir(cls).mkdir(parents=True, exist_ok=True)
        self.results_dir.mkdir(parents=True, exist_ok=True)
        return self

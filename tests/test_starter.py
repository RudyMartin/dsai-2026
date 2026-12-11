from pathlib import Path

from campkit.check import check
from campkit.paths import CLASSES, Workspace
from campkit.setup import setup

ROOT = Path(__file__).resolve().parent.parent


def test_starter_set_alone_is_ready_to_train(tmp_path):
    ws = Workspace(tmp_path / "work")
    setup(ws, ROOT, "starter")
    report = check(ws)
    assert report.ok, report.problems
    assert all(report.figures_per_class[c] >= 2 for c in CLASSES)

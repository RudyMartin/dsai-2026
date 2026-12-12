import pytest

from campkit.paths import Workspace
from campkit.threshold import THRESHOLDS, load_config, save_threshold, threshold_table


def rows(*items):
    return [{"true": t, "predicted": p, "confidence": str(c)} for t, p, c in items]


def test_table_counts_sorted_not_sure_and_score():
    table = threshold_table(rows(("droids", "droids", 0.9), ("aliens", "humans", 0.6), ("humans", "humans", 0.52)))
    first = table[0]
    assert first["threshold"] == 0.5 and first["sorted"] == 3 and first["correct"] == 2 and first["wrong"] == 1
    assert first["score"] == 1 and first["coverage"] == 1.0
    at_065 = next(r for r in table if r["threshold"] == 0.65)
    assert at_065["sorted"] == 1 and at_065["not_sure"] == 2 and at_065["score"] == 1 and at_065["accuracy"] == 1.0
    top = table[-1]
    assert top["threshold"] == 0.95 and top["sorted"] == 0 and top["accuracy"] is None and top["score"] == 0


def test_thresholds_are_the_spec_range():
    assert THRESHOLDS[0] == 0.5 and THRESHOLDS[-1] == 0.95 and len(THRESHOLDS) == 10


def test_save_and_load_threshold(tmp_path):
    ws = Workspace(tmp_path / "w")
    assert load_config(ws)["threshold"] == 0.7
    save_threshold(ws, 0.8)
    assert load_config(ws)["threshold"] == 0.8
    with pytest.raises(ValueError):
        save_threshold(ws, 1.5)

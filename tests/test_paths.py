import pytest

from campkit.paths import CLASSES, Workspace


def test_classes_are_the_five_in_spec_order():
    assert CLASSES == ("droids", "helmets", "jedi_sith", "aliens", "humans")


def test_ensure_creates_class_folders_and_results(tmp_path):
    ws = Workspace(tmp_path / "work").ensure()
    for cls in CLASSES:
        assert ws.class_dir(cls).is_dir()
    assert ws.results_dir.is_dir()
    assert ws.figures_csv == tmp_path / "work" / "figures.csv"
    assert ws.team_file == tmp_path / "work" / "team.txt"


def test_unknown_class_is_rejected_with_the_valid_list(tmp_path):
    with pytest.raises(ValueError, match="droids, helmets, jedi_sith, aliens, humans"):
        Workspace(tmp_path).class_dir("wookiees")

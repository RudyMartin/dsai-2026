import pytest

from campkit.figures import COLUMNS, SOURCES, append_figures, read_figures, write_figures


def row(photo, fid="F001", cls="droids"):
    return {"photo": photo, "figure_id": fid, "class": cls, "source": "team", "team": "red"}


def test_columns_match_spec():
    assert COLUMNS == ["photo", "figure_id", "class", "source", "team", "sw_id", "notes"]
    assert SOURCES == ("starter", "team", "lot", "gem", "web")


def test_missing_file_reads_as_empty(tmp_path):
    assert read_figures(tmp_path / "figures.csv") == []


def test_round_trip_fills_missing_columns_with_blank(tmp_path):
    p = tmp_path / "figures.csv"
    write_figures(p, [row("photos/droids/a.jpg")])
    rows = read_figures(p)
    assert rows == [{"photo": "photos/droids/a.jpg", "figure_id": "F001", "class": "droids",
                     "source": "team", "team": "red", "sw_id": "", "notes": ""}]


def test_append_keeps_existing_rows(tmp_path):
    p = tmp_path / "figures.csv"
    write_figures(p, [row("a.jpg")])
    append_figures(p, [row("b.jpg", "F002")])
    assert [r["photo"] for r in read_figures(p)] == ["a.jpg", "b.jpg"]


def test_missing_columns_are_named(tmp_path):
    p = tmp_path / "figures.csv"
    p.write_text("photo,class\na.jpg,droids\n")
    with pytest.raises(ValueError, match="figure_id"):
        read_figures(p)


def test_damaged_csv_is_a_value_error(tmp_path):
    p = tmp_path / "figures.csv"
    # a field over the csv module's size limit always raises csv.Error
    p.write_text('photo,figure_id,class,source,team,sw_id,notes\n"' + "x" * 200_000 + '",F1,droids,team,red,,\n')
    with pytest.raises(ValueError, match="figures.csv"):
        read_figures(p)

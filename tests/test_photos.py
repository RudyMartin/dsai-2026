import pytest
from PIL import Image

from campkit.figures import read_figures
from campkit.paths import Workspace
from campkit.photos import add_photos
from conftest import make_image


def test_adds_upright_rgb_jpgs_and_records_rows(tmp_path):
    ws = Workspace(tmp_path / "work")
    src = make_image(tmp_path / "in" / "IMG_1.jpg", size=(40, 20), orientation=6)  # stored sideways
    res = add_photos(ws, [src], figure_id="F017", cls="droids", team="red")
    assert res.added == ["photos/droids/red_F017_001.jpg"]
    with Image.open(ws.root / res.added[0]) as img:
        assert img.size == (20, 40)          # rotation baked in
        assert img.mode == "RGB"
        assert img.getexif().get(0x0112) in (None, 1)
    (r,) = read_figures(ws.figures_csv)
    assert (r["figure_id"], r["class"], r["source"], r["team"]) == ("F017", "droids", "team", "red")


def test_png_with_transparency_becomes_rgb_jpg(tmp_path):
    ws = Workspace(tmp_path / "work")
    p = tmp_path / "in" / "a.png"
    p.parent.mkdir(parents=True)
    Image.new("RGBA", (10, 10), (0, 0, 0, 0)).save(p)
    res = add_photos(ws, [p], "F001", "humans", "blue")
    with Image.open(ws.root / res.added[0]) as img:
        assert img.mode == "RGB"


def test_numbering_continues_and_never_overwrites(tmp_path):
    ws = Workspace(tmp_path / "work")
    a = make_image(tmp_path / "in" / "a.jpg")
    b = make_image(tmp_path / "in" / "b.jpg")
    add_photos(ws, [a], "F001", "aliens", "red")
    res = add_photos(ws, [b], "F001", "aliens", "red")
    assert res.added == ["photos/aliens/red_F001_002.jpg"]
    assert len(read_figures(ws.figures_csv)) == 2


def test_non_images_are_skipped_not_fatal(tmp_path):
    ws = Workspace(tmp_path / "work")
    bad = tmp_path / "in" / "notes.txt"
    bad.parent.mkdir(parents=True)
    bad.write_text("hello")
    broken = tmp_path / "in" / "broken.jpg"
    broken.write_bytes(b"not a jpeg")
    res = add_photos(ws, [bad, broken], "F001", "droids", "red")
    assert res.added == []
    assert sorted(res.skipped) == ["broken.jpg", "notes.txt"]


def test_bad_class_or_empty_figure_id_is_rejected(tmp_path):
    ws = Workspace(tmp_path / "work")
    a = make_image(tmp_path / "in" / "a.jpg")
    with pytest.raises(ValueError):
        add_photos(ws, [a], "F001", "wookiees", "red")
    with pytest.raises(ValueError, match="figure_id"):
        add_photos(ws, [a], "  ", "droids", "red")


@pytest.mark.parametrize("bad", ["F/1", "../x", "F 1", "", "  "])
def test_unsafe_figure_names_are_rejected_and_nothing_is_written(tmp_path, bad):
    ws = Workspace(tmp_path / "work")
    a = make_image(tmp_path / "in" / "a.jpg")
    with pytest.raises(ValueError, match="letters, numbers"):
        add_photos(ws, [a], bad, "droids", "red")
    assert not ws.root.exists()


@pytest.mark.parametrize("bad", ["red/blue", "..", ""])
def test_unsafe_team_names_are_rejected(tmp_path, bad):
    ws = Workspace(tmp_path / "work")
    a = make_image(tmp_path / "in" / "a.jpg")
    with pytest.raises(ValueError, match="team name"):
        add_photos(ws, [a], "F001", "droids", bad)
    assert not ws.root.exists()


def test_names_are_trimmed(tmp_path):
    ws = Workspace(tmp_path / "work")
    a = make_image(tmp_path / "in" / "a.jpg")
    res = add_photos(ws, [a], " F-01_b ", "droids", " red ")
    assert res.added == ["photos/droids/red_F-01_B_001.jpg"]


def test_one_bad_photo_never_crashes_the_batch(tmp_path):
    ws = Workspace(tmp_path / "work")
    good = make_image(tmp_path / "in" / "a_good.jpg")
    bad = tmp_path / "in" / "z_corrupt.jpg"
    bad.write_bytes(b"\xff\xd8\xff not really a jpeg")
    res = add_photos(ws, [good, bad], "F001", "droids", "red")
    assert res.added == ["photos/droids/red_F001_001.jpg"]
    assert res.skipped == ["z_corrupt.jpg"]
    assert [r["photo"] for r in read_figures(ws.figures_csv)] == res.added


def test_any_exception_on_one_photo_keeps_rows_for_saved_photos(tmp_path, monkeypatch):
    from campkit import photos
    real = photos._load_upright_rgb

    def flaky(path):
        if path.name == "z_bomb.jpg":
            raise RuntimeError("decompression bomb")
        return real(path)

    monkeypatch.setattr(photos, "_load_upright_rgb", flaky)
    ws = Workspace(tmp_path / "work")
    good = make_image(tmp_path / "in" / "a_good.jpg")
    bomb = make_image(tmp_path / "in" / "z_bomb.jpg")
    res = add_photos(ws, [good, bomb], "F001", "droids", "red")
    assert res.skipped == ["z_bomb.jpg"]
    assert len(read_figures(ws.figures_csv)) == 1


def test_figure_ids_are_upper_cased_so_f001_and_F001_are_one_figure(tmp_path):
    ws = Workspace(tmp_path / "work")
    a = make_image(tmp_path / "in" / "a.jpg")
    b = make_image(tmp_path / "in" / "b.jpg")
    add_photos(ws, [a], "f001", "droids", "red")
    add_photos(ws, [b], "F001", "droids", "red")
    assert {r["figure_id"] for r in read_figures(ws.figures_csv)} == {"F001"}


@pytest.mark.parametrize("starter_id", ["S001", "s015", "S999"])
def test_starter_ids_are_reserved(tmp_path, starter_id):
    ws = Workspace(tmp_path / "work")
    a = make_image(tmp_path / "in" / "a.jpg")
    with pytest.raises(ValueError, match="starter"):
        add_photos(ws, [a], starter_id, "droids", "red")
    assert not ws.root.exists()


def test_starter_source_may_use_starter_ids(tmp_path):
    ws = Workspace(tmp_path / "work")
    a = make_image(tmp_path / "in" / "a.jpg")
    res = add_photos(ws, [a], "S015", "droids", "red", source="starter")
    assert res.added == ["photos/droids/red_S015_001.jpg"]


def test_rows_are_recorded_even_if_a_later_save_fails(tmp_path, monkeypatch):
    ws = Workspace(tmp_path / "work")
    srcs = [make_image(tmp_path / "in" / f"{i}.jpg") for i in range(2)]
    import PIL.Image
    real_save = PIL.Image.Image.save
    calls = {"n": 0}

    def flaky_save(self, *a, **k):
        calls["n"] += 1
        if calls["n"] == 2:
            raise OSError("disk full")
        return real_save(self, *a, **k)

    monkeypatch.setattr(PIL.Image.Image, "save", flaky_save)
    res = add_photos(ws, srcs, "F001", "droids", "red")
    assert len(res.added) == 1 and res.skipped == ["1.jpg"]
    assert [r["photo"] for r in read_figures(ws.figures_csv)] == res.added

import csv
import shutil
from collections import defaultdict

from campkit.check import check
from campkit.figures import COLUMNS, figure_key, read_figures, write_figures
from campkit.paths import CLASSES, Workspace
from campkit.webphotos import add_web_photos, web_photo_rows
from conftest import make_image

MANIFEST_COLUMNS = ["file", "copied", "image_url", "landing_url", "source", "license", "license_version",
                    "creator", "title", "class", "sw_id", "fig_num", "match", "notes"]


def starter_fig_num(i, f):
    return f"fig-1{i:02d}{f:03d}"


def web_fig_num(i, f):
    return f"fig-2{i:02d}{f:03d}"


def track_for(cls):
    return "T4_value_predictors" if cls == "helmets" else "T1_bin_builders"


def write_manifest(repo, track, rows):
    d = repo / "DATA" / "web" / track
    d.mkdir(parents=True, exist_ok=True)
    with (d / "manifest.csv").open("w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(MANIFEST_COLUMNS)
        for r in rows:
            w.writerow([r.get(c, "") for c in MANIFEST_COLUMNS])


def web_row(file, cls, fig_num, copied="yes", title="a figure", match="exact"):
    return {"file": file, "copied": copied, "class": cls, "fig_num": fig_num, "title": title,
            "source": "flickr", "license": "by", "image_url": "https://example.org/x.jpg", "match": match}


def fake_repo(tmp_path, n_starter=2, n_web=2, weak_starter=0, weak_web=0,
              weak_starter_label="character-only", weak_web_label="generic"):
    """A repo layout with, per class, n_starter starter figures and n_web web figures,
    2 photos each. Every photo of one web figure shares one fig_num. The droids web
    manifest also has one row of each kind add_web_photos must skip.
    Figures are identified "(exact)" / match "exact", except the first weak_starter starter
    figures and the first weak_web web figures of each class, which get the weak labels.
    Every image has its own size, so no two files are byte-identical (web photos are
    de-duplicated by content)."""
    repo = tmp_path / "repo"
    starter = repo / "DATA" / "starter"
    starter_rows, manifests = [], defaultdict(list)
    sizes = iter((40 + n, 20) for n in range(10_000))
    for i, cls in enumerate(CLASSES):
        for f in range(n_starter):
            for k in range(2):
                name = f"{cls}/s{f}_{k}.jpg"
                make_image(starter / name, size=next(sizes))
                conf = weak_starter_label if f < weak_starter else "exact"
                starter_rows.append({"photo": name, "figure_id": f"S{i}{f}0", "class": cls,
                                     "source": "starter",
                                     "notes": f"Figure {cls} {f} — fig_num {starter_fig_num(i, f)} ({conf})"})
        track = track_for(cls)
        images = repo / "DATA" / "web" / track / "images"
        for f in range(n_web):
            for k in range(2):
                name = f"T1_{cls}_{f}_{k}.jpg"
                make_image(images / name, size=next(sizes))
                file = f"images/{name}" if k == 1 else name      # both manifest styles occur
                title = "R2-D2, astromech droid on a shelf" if (i, f, k) == (0, 0, 0) else "a figure"
                match = weak_web_label if f < weak_web else "exact"
                manifests[track].append(web_row(file, cls, web_fig_num(i, f), title=title, match=match))
    t1 = repo / "DATA" / "web" / "T1_bin_builders" / "images"
    for name in ("T1_noclass.jpg", "T1_nofig.jpg", "T1_dup.jpg", "T1_group.jpg"):
        make_image(t1 / name, size=next(sizes))
    (t1 / "T1_broken.jpg").write_bytes(b"not a jpeg")
    manifests["T1_bin_builders"] += [
        web_row("", "droids", "fig-299001", copied="no"),
        web_row("T1_noclass.jpg", "", "fig-299002"),
        web_row("T1_nofig.jpg", "droids", ""),
        web_row("T1_dup.jpg", "droids", starter_fig_num(0, 0)),       # same figure as a starter figure
        web_row("T1_broken.jpg", "droids", "fig-299003"),
        web_row("T1_group.jpg", "droids", "fig-299010"),      # one photo showing two figures
        web_row("T1_group.jpg", "helmets", "fig-299011"),
    ]
    write_figures(starter / "figures.csv", starter_rows)
    for track, rows in manifests.items():
        write_manifest(repo, track, rows)
    return repo


# ---- figure_key ----

def test_figure_key_for_a_starter_row_is_its_fig_num():
    row = {"source": "starter", "figure_id": "S015", "notes": "R2-D2 — fig_num fig-002473 (character-only)"}
    assert figure_key(row) == "fig-002473"


def test_figure_key_for_a_starter_row_without_fig_num_uses_its_figure_id():
    assert figure_key({"source": "starter", "figure_id": "S002",
                       "notes": "Rebel pilot — fig_num unknown (unknown)"}) == "starter:S002"
    assert figure_key({"source": "starter", "figure_id": "S001", "notes": ""}) == "starter:S001"


def test_figure_key_for_a_web_row_is_its_lowercase_figure_id():
    assert figure_key({"source": "web", "figure_id": "FIG-004033",
                       "notes": "from DATA/web/T1_bin_builders/images/T1_helmets_001.jpg"}) == "fig-004033"


def test_figure_key_for_other_sources_names_the_source():
    assert figure_key({"source": "team", "figure_id": "F017", "notes": ""}) == "team:F017"
    assert figure_key({"source": "gem", "figure_id": "G1"}) == "gem:G1"
    assert figure_key({"source": "lot", "figure_id": "L2", "notes": "fig_num fig-000001"}) == "lot:L2"


def test_one_catalogue_figure_gets_one_key_across_starter_and_web():
    starter = {"source": "starter", "figure_id": "S018", "notes": "Clone — fig_num fig-004033 (exact)"}
    web = {"source": "web", "figure_id": "FIG-004033", "notes": ""}
    assert figure_key(starter) == figure_key(web)


# ---- add_web_photos ----

def test_add_web_photos_adds_usable_rows_and_counts_every_skip(tmp_path):
    repo = fake_repo(tmp_path)
    ws = Workspace(tmp_path / "work")
    counts = add_web_photos(ws, repo)
    assert counts == {"added": 20, "skipped_not_copied": 1, "skipped_multi_figure": 2, "skipped_no_class": 1,
                      "skipped_no_fig_num": 1, "skipped_starter_fig_num": 1, "skipped_excluded": 0,
                      "skipped_unreadable": 1, "skipped_duplicate_image": 0, "skipped_already_added": 0}
    rows = read_figures(ws.figures_csv)
    assert len(rows) == 20
    assert all(r["source"] == "web" and r["team"] == "web" for r in rows)
    assert all((ws.root / r["photo"]).is_file() for r in rows)


def test_add_web_photos_writes_the_repo_source_path_into_notes(tmp_path):
    repo = fake_repo(tmp_path)
    ws = Workspace(tmp_path / "work")
    add_web_photos(ws, repo)
    notes = {r["notes"] for r in read_figures(ws.figures_csv)}
    assert len(notes) == 20
    assert "from DATA/web/T1_bin_builders/images/T1_droids_0_0.jpg" in notes
    assert "from DATA/web/T1_bin_builders/images/T1_droids_0_1.jpg" in notes     # manifest said images/...
    assert "from DATA/web/T4_value_predictors/images/T1_helmets_1_0.jpg" in notes
    for n in notes:
        assert n.startswith("from DATA/web/") and (repo / n[len("from "):]).is_file()


def test_web_photos_with_the_same_fig_num_share_one_figure(tmp_path):
    repo = fake_repo(tmp_path)
    ws = Workspace(tmp_path / "work")
    add_web_photos(ws, repo)
    by_fig = defaultdict(list)
    for r in read_figures(ws.figures_csv):
        by_fig[r["figure_id"]].append(r)
    assert len(by_fig) == 10 and all(len(v) == 2 for v in by_fig.values())
    assert {r["class"] for r in by_fig["FIG-200000"]} == {"droids"}
    assert {figure_key(r) for r in by_fig["FIG-200000"]} == {"fig-200000"}
    report = check(ws)
    assert report.ok, report.problems
    assert all(report.figures_per_class[c] == 2 for c in CLASSES)


def test_web_rows_with_a_starter_fig_num_are_skipped(tmp_path):
    repo = fake_repo(tmp_path)
    ws = Workspace(tmp_path / "work")
    add_web_photos(ws, repo)
    rows = read_figures(ws.figures_csv)
    assert not [r for r in rows if r["figure_id"] == starter_fig_num(0, 0).upper()]
    assert not [r for r in rows if "T1_dup.jpg" in r["notes"]]


def test_a_photo_listed_for_more_than_one_figure_is_skipped_entirely(tmp_path):
    repo = fake_repo(tmp_path)
    ws = Workspace(tmp_path / "work")
    counts = add_web_photos(ws, repo)
    assert counts["skipped_multi_figure"] == 2
    rows = read_figures(ws.figures_csv)
    assert not [r for r in rows if "T1_group.jpg" in r["notes"]]
    assert not {"FIG-299010", "FIG-299011"} & {r["figure_id"] for r in rows}


def test_add_web_photos_twice_adds_nothing_the_second_time(tmp_path):
    repo = fake_repo(tmp_path)
    ws = Workspace(tmp_path / "work")
    add_web_photos(ws, repo)
    before = read_figures(ws.figures_csv)
    files_before = sorted(p.name for p in ws.photos_dir.rglob("*.jpg"))
    again = add_web_photos(ws, repo)
    assert again["added"] == 0 and again["skipped_already_added"] == 20
    assert read_figures(ws.figures_csv) == before
    assert sorted(p.name for p in ws.photos_dir.rglob("*.jpg")) == files_before
    assert check(ws).ok


def test_excluded_figure_keys_are_skipped_and_counted(tmp_path):
    repo = fake_repo(tmp_path)
    ws = Workspace(tmp_path / "work")
    counts = add_web_photos(ws, repo, exclude_keys=frozenset({"fig-200000"}))
    assert counts["skipped_excluded"] == 2 and counts["added"] == 18
    assert not [r for r in read_figures(ws.figures_csv) if r["figure_id"] == "FIG-200000"]


def test_add_web_photos_works_alongside_the_starter_set(tmp_path):
    from campkit.setup import setup
    repo = fake_repo(tmp_path)
    ws = Workspace(tmp_path / "work")
    setup(ws, repo, "instructor")
    add_web_photos(ws, repo)
    rows = read_figures(ws.figures_csv)
    assert {r["source"] for r in rows} == {"starter", "web"}
    assert set(rows[0]) == set(COLUMNS)
    report = check(ws)
    assert report.ok, report.problems
    assert all(report.figures_per_class[c] == 4 for c in CLASSES)


# ---- byte-identical images under different manifest rows ----

def duplicate_repo(tmp_path):
    """No starter set. Image A is in T1 (generic, fig-300001), T4 (exact, fig-300002) and
    T2 (exact, fig-300003); image B is in T1 and T4 (both likely, fig-300004 / fig-300005)."""
    repo = tmp_path / "repo"
    web = repo / "DATA" / "web"
    a = make_image(web / "T1_bin_builders" / "images" / "T1_a.jpg", size=(50, 30))
    b = make_image(web / "T1_bin_builders" / "images" / "T1_b.jpg", size=(60, 30))
    for track, name, src in (("T4_value_predictors", "T4_a.jpg", a), ("T2_gem_hunters", "T2_a.jpg", a),
                             ("T4_value_predictors", "T4_b.jpg", b)):
        (web / track / "images").mkdir(parents=True, exist_ok=True)
        shutil.copyfile(src, web / track / "images" / name)
    write_manifest(repo, "T1_bin_builders", [web_row("T1_a.jpg", "droids", "fig-300001", match="generic"),
                                             web_row("T1_b.jpg", "aliens", "fig-300004", match="likely")])
    write_manifest(repo, "T4_value_predictors", [web_row("T4_a.jpg", "droids", "fig-300002", match="exact"),
                                                 web_row("T4_b.jpg", "aliens", "fig-300005", match="likely")])
    write_manifest(repo, "T2_gem_hunters", [web_row("T2_a.jpg", "droids", "fig-300003", match="exact")])
    return repo


def test_byte_identical_web_images_keep_one_row_best_match_then_track_order(tmp_path):
    repo = duplicate_repo(tmp_path)
    rows, counts = web_photo_rows(repo)
    assert counts["skipped_duplicate_image"] == 3
    kept = {r["photo"]: r["figure_id"] for r in rows}
    assert kept == {"DATA/web/T4_value_predictors/images/T4_a.jpg": "FIG-300002",   # exact beats generic;
                    "DATA/web/T1_bin_builders/images/T1_b.jpg": "FIG-300004"}       # T4 before T2; T1 before T4


def test_the_test_set_builder_and_add_web_photos_both_use_the_deduplicated_rows(tmp_path):
    from campkit.testset import candidate_photos
    repo = duplicate_repo(tmp_path)
    web = {c["photo"] for c in candidate_photos(repo) if c["source"] == "web"}
    assert web == {"DATA/web/T4_value_predictors/images/T4_a.jpg", "DATA/web/T1_bin_builders/images/T1_b.jpg"}
    ws = Workspace(tmp_path / "work")
    counts = add_web_photos(ws, repo)
    assert counts["added"] == 2 and counts["skipped_duplicate_image"] == 3
    assert {r["figure_id"] for r in read_figures(ws.figures_csv)} == {"FIG-300002", "FIG-300004"}

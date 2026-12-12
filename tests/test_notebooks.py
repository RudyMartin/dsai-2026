import importlib.util
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
spec = importlib.util.spec_from_file_location("build_notebooks", ROOT / "INSTRUCTOR" / "build_notebooks.py")
bn = importlib.util.module_from_spec(spec)
spec.loader.exec_module(bn)


def test_committed_notebooks_match_the_builder(tmp_path):
    for path in bn.main(tmp_path):
        committed = ROOT / "NOTEBOOKS" / path.name
        assert committed.exists(), f"run build_notebooks.py: {path.name} missing"
        assert json.loads(committed.read_text()) == json.loads(path.read_text()), f"{path.name} is stale"


def test_every_notebook_starts_with_the_pinned_run_me_first_cell(tmp_path):
    for path in bn.main(tmp_path):
        first = "".join(json.loads(path.read_text())["cells"][0]["source"])
        assert first.startswith("# ▶️ Run me first")
        assert f'TAG = "{bn.RELEASE_TAG}"' in first
        assert "pip -q install -r requirements.txt" in first
        assert "drive.mount" not in first and "userdata" not in first


STEP_NOTEBOOKS = ["day1_photos_and_check.ipynb", "day2_train.ipynb", "day2_stretch_leakage.ipynb"]


def test_three_cell_shape_for_step_notebooks(tmp_path):
    bn.main(tmp_path)
    for name in STEP_NOTEBOOKS:
        nb = json.loads((tmp_path / name).read_text())
        code = [c for c in nb["cells"] if c["cell_type"] == "code"]
        assert len(code) == 3, name
        assert "# ✏️ change me" in "".join(code[1]["source"]), name


def test_release_tag_matches_campkit():
    from campkit import CAMP_TAG
    assert bn.RELEASE_TAG == CAMP_TAG


def test_day2_notebooks_load_yesterdays_work(tmp_path):
    bn.main(tmp_path)
    for name in ["day2_train.ipynb", "day2_stretch_leakage.ipynb", "day2_python101_part2.ipynb"]:
        first = "".join(json.loads((tmp_path / name).read_text())["cells"][0]["source"])
        assert "camp.py load" in first and "REPLACE = False" in first, name


def test_day2_train_offers_the_instructor_fallback(tmp_path):
    bn.main(tmp_path)
    step = "".join(json.loads((tmp_path / "day2_train.ipynb").read_text())["cells"][2]["source"])
    assert "USE_INSTRUCTOR_MODEL = False  # ✏️ change me" in step
    assert "camp.py use-instructor-model" in step and "camp.py train" in step


def test_fallback_cell_trains_only_in_the_else_branch(tmp_path):
    bn.main(tmp_path)
    step = "".join(json.loads((tmp_path / "day2_train.ipynb").read_text())["cells"][2]["source"])
    lines = step.splitlines()
    i_if = lines.index("if USE_INSTRUCTOR_MODEL:")
    i_else = lines.index("else:")
    assert i_if < i_else
    under_if = lines[i_if + 1]
    assert under_if.startswith(" ") and "use-instructor-model" in under_if
    else_line = lines[i_else + 1]
    assert "train --epochs {EPOCHS}" in else_line
    for n, line in enumerate(lines):
        if "camp.py train" in line or "train --epochs" in line:
            assert n > i_else, f"train command outside else: {line!r}"
    assert "use-instructor-model" not in "\n".join(lines[i_else:])


def test_leakage_step_trains_by_photo(tmp_path):
    step = _cell_containing(tmp_path, "day2_stretch_leakage.ipynb", "--by-photo")
    assert "train --epochs {EPOCHS} --by-photo" in step


def test_result_cells_use_the_paths_train_writes(tmp_path):
    chart = "/content/work/results/confusion.png"
    report = "/content/work/results/train_report.json"
    leaky = "/content/work/results/by_photo/train_report.json"
    train_cell = _cell_containing(tmp_path, "day2_train.ipynb", "confusion.png")
    leak_cell = _cell_containing(tmp_path, "day2_stretch_leakage.ipynb", "by_photo/train_report.json")
    for src, paths in [(train_cell, [chart, report]), (leak_cell, [report, leaky])]:
        for p in paths:
            assert p in src, p
        assert "os.path.exists(" in src
    assert "os.path.exists(chart)" in train_cell and "os.path.exists(report_path)" in train_cell
    assert "os.path.exists(path)" in leak_cell


def _runnable_source(src):
    """Drop !shell and %magic lines (a bare `pass` keeps blocks valid) so ast can parse the cell."""
    out = []
    for line in src.splitlines():
        stripped = line.lstrip()
        if stripped.startswith("!") or stripped.startswith("%"):
            out.append(line[: len(line) - len(stripped)] + "pass")
        else:
            out.append(line)
    return "\n".join(out) + "\n"


DELIBERATE_ERROR = "# 🔴"


def test_every_code_cell_parses(tmp_path):
    import ast
    deliberate = 0
    for path in bn.main(tmp_path):
        for n, cell in enumerate(json.loads(path.read_text())["cells"]):
            if cell["cell_type"] != "code":
                continue
            src = "".join(cell["source"])
            if DELIBERATE_ERROR in src:
                deliberate += 1  # fails on purpose when run, but must still parse
            try:
                ast.parse(_runnable_source(src))
            except SyntaxError as e:
                raise AssertionError(f"{path.name} cell {n} does not parse: {e}")
    assert deliberate == 1


def test_python101_part2_has_no_eval_and_uses_absolute_path(tmp_path):
    bn.main(tmp_path)
    nb = json.loads((tmp_path / "day2_python101_part2.ipynb").read_text())
    text = "\n".join("".join(c["source"]) for c in nb["cells"])
    assert "eval(" not in text
    assert "/content/camp/SCRIPTS" in text
    assert "insert(0, 'SCRIPTS')" not in text


def _all_cells(tmp_path):
    for path in bn.main(tmp_path):
        nb = json.loads(path.read_text())
        for cell in nb["cells"]:
            yield path.name, nb, "".join(cell["source"])


def test_no_drive_or_userdata_in_any_cell(tmp_path):
    banned = ["drive.mount", "google.colab import drive", "userdata", "google.colab import userdata"]
    for name, _, src in _all_cells(tmp_path):
        for word in banned:
            assert word not in src, f"{name} contains {word}"


def test_change_me_markers_sit_on_editable_code_lines(tmp_path):
    for name, _, src in _all_cells(tmp_path):
        for line in src.splitlines():
            if "✏️ change me" in line:
                assert line.split("#")[0].strip(), f"{name}: marker on a comment-only line: {line!r}"


def test_photos_step_cell_uploads_outside_the_repo(tmp_path):
    bn.main(tmp_path)
    nb = json.loads((tmp_path / "day1_photos_and_check.ipynb").read_text())
    code = [c for c in nb["cells"] if c["cell_type"] == "code"]
    step = "".join(code[1]["source"])
    assert "/content/uploads/" in step
    assert "rm -f {names}" in step
    for line in step.splitlines():
        if "rm " in line:
            assert line.strip() == "!rm -f {names}", f"unexpected rm: {line!r}"


def test_notebook_format_is_4_4(tmp_path):
    for path in bn.main(tmp_path):
        nb = json.loads(path.read_text())
        assert nb["nbformat"] == 4
        assert nb["nbformat_minor"] == 4


def test_api_lesson_checks_the_status_code(tmp_path):
    bn.main(tmp_path)
    nb = json.loads((tmp_path / "day1_python101_and_api.ipynb").read_text())
    assert any("status_code != 200" in "".join(c["source"]) for c in nb["cells"])


def _cell_containing(tmp_path, notebook, needle):
    bn.main(tmp_path)
    nb = json.loads((tmp_path / notebook).read_text())
    for c in nb["cells"]:
        src = "".join(c["source"])
        if needle in src:
            return src
    raise AssertionError(f"no cell in {notebook} contains {needle!r}")


def test_photos_upload_always_returns_to_the_camp_folder(tmp_path):
    step = _cell_containing(tmp_path, "day1_photos_and_check.ipynb", "files.upload()")
    assert "try:" in step and "finally:" in step
    assert step.index("files.upload()") < step.index("finally:")
    assert "os.chdir('/content/camp')" in step[step.index("finally:"):]
    assert step.count("os.chdir('/content/camp')") == 1
    assert "shlex.quote" in step


def test_api_lesson_checks_status_before_parsing_json(tmp_path):
    src = _cell_containing(tmp_path, "day1_python101_and_api.ipynb", "status_code != 200")
    assert 'data = {"results": []}' in src
    assert src.index('data = {"results": []}') < src.index("status_code != 200")
    assert src.count("response.json()") == 1
    assert src.index("status_code != 200") < src.index("response.json()")


def test_exercise_cell_tolerates_missing_titles(tmp_path):
    src = _cell_containing(tmp_path, "day1_python101_and_api.ipynb", "matches =")
    assert '.get("title")' in src


def test_try_it_hints_are_comments_and_change_me_is_on_name_line(tmp_path):
    src = _cell_containing(tmp_path, "day1_python101_and_api.ipynb", 'name = "Kuiil"')
    assert '# ✏️ change me' in [l for l in src.splitlines() if l.startswith('name = ')][0]
    for path in bn.main(tmp_path):
        for cell in json.loads(path.read_text())["cells"]:
            if cell["cell_type"] != "code":
                continue
            for line in "".join(cell["source"]).splitlines():
                if "👉 try it" in line:
                    assert "#" in line, f"hint not a comment: {line!r}"


def test_empty_upload_is_friendly(tmp_path):
    step = _cell_containing(tmp_path, "day1_photos_and_check.ipynb", "files.upload()")
    assert "if uploaded:" in step
    assert "No photos chosen" in step
    assert step.index("if uploaded:") < step.index("add-photos")
    assert step.index("add-photos") < step.index("camp.py check")
    for line in step.splitlines():
        if "camp.py check" in line:
            assert line.startswith("!"), "check line must stay outside the if"


def test_load_work_first_cell_uploads_outside_the_repo():
    src = bn.run_me_first(True)
    assert "/content/uploads" in src
    assert "try:" in src and "finally:" in src
    assert "shlex.quote" in src
    assert "if uploaded:" in src
    assert "drive.mount" not in src and "userdata" not in src


def test_api_lesson_has_a_timeout(tmp_path):
    src = _cell_containing(tmp_path, "day1_python101_and_api.ipynb", "requests.get(")
    assert "timeout=" in src


def test_load_cell_lets_students_replace_and_explains_empty_upload():
    cell = bn.run_me_first(load_work=True)
    assert "REPLACE = False  # ✏️ change me" in cell
    assert "No zip chosen" in cell
    load_line = next(l for l in cell.splitlines() if "camp.py load" in l)
    assert "REPLACE" in load_line or "{flag}" in load_line

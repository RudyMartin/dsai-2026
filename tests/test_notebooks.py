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


def test_three_cell_shape_for_step_notebooks(tmp_path):
    nb = json.loads((bn.main(tmp_path) and (tmp_path / "day1_photos_and_check.ipynb")).read_text())
    code = [c for c in nb["cells"] if c["cell_type"] == "code"]
    assert len(code) == 3
    assert "# ✏️ change me" in "".join(code[1]["source"])

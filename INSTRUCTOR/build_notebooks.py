"""Generate every camp notebook from one place, so the shared first cell never drifts.

Usage (CI or instructor tooling): python INSTRUCTOR/build_notebooks.py [out_dir]
"""
import json
import re
import sys
from pathlib import Path

_tag_match = re.search(r'CAMP_TAG\s*=\s*["\']([^"\']+)["\']',
                       (Path(__file__).resolve().parent.parent / "SCRIPTS" / "campkit" / "__init__.py")
                       .read_text())
if not _tag_match:
    raise SystemExit("could not find CAMP_TAG in SCRIPTS/campkit/__init__.py")
RELEASE_TAG = _tag_match.group(1)
REPO_URL = "https://github.com/RudyMartin/dsai-2026.git"


def run_me_first(load_work: bool) -> str:
    load = ("import shlex\n"
            "from google.colab import files\n"
            "REPLACE = False  # ✏️ change me: True only if the camp says to use --replace\n"
            "flag = '--replace' if REPLACE else ''\n"
            "print('Choose your team_work.zip from last time')\n"
            "# Uploads go to their own folder, so the camp files are never touched\n"
            "os.makedirs('/content/uploads', exist_ok=True)\n"
            "os.chdir('/content/uploads')\n"
            "try:\n"
            "    uploaded = files.upload()\n"
            "finally:\n"
            "    os.chdir('/content/camp')\n"
            "if uploaded:\n"
            "    for n in uploaded:\n"
            "        zip_path = shlex.quote(f'/content/uploads/{n}')\n"
            "        !python SCRIPTS/camp.py load {flag} {zip_path}\n"
            "else:\n"
            "    print('No zip chosen — starting with just the starter photos. If you saved work last time, run this cell again and choose team_work.zip.')\n") if load_work else ""
    return (
        "# ▶️ Run me first — sets everything up. Only change TEAM.\n"
        "TEAM = \"red\"  # ✏️ change me: your team name\n"
        f"TAG = \"{RELEASE_TAG}\"  # camp version, do not change\n"
        "%cd /content\n"
        "!rm -rf camp && git clone -q --depth 1 --branch $TAG " + REPO_URL + " camp\n"
        "%cd /content/camp\n"
        "!pip -q install -r requirements.txt\n"
        "import os; os.environ['CAMP_WORK'] = '/content/work'\n"
        + load +
        "!python SCRIPTS/camp.py setup --team \"$TEAM\"\n"
    )


SAVE_CELL = (
    "# 💾 Save your work — downloads team_work.zip. Keep it for next time!\n"
    "!python SCRIPTS/camp.py save --out /content/team_work.zip\n"
    "from google.colab import files\n"
    "files.download('/content/team_work.zip')\n"
)

PHOTOS_AND_CHECK = [
    ("code", run_me_first(load_work=False)),
    ("markdown", "# Day 1 — Add your photos and check them\n"
                 "Run the 3 code cells in order. Run the middle one (📸) once **per figure**."),
    ("code",
     "# 📸 Run this step — add photos of ONE figure, then check everything\n"
     "FIGURE = \"F001\"   # ✏️ change me: a new name for each physical figure\n"
     "CLASS = \"droids\"  # ✏️ change me: droids, helmets, jedi_sith, aliens or humans\n"
     "import os, shlex\n"
     "from google.colab import files\n"
     "# Uploads go to their own folder, so the camp files are never touched\n"
     "os.makedirs('/content/uploads', exist_ok=True)\n"
     "os.chdir('/content/uploads')\n"
     "try:\n"
     "    uploaded = files.upload()\n"
     "finally:\n"
     "    os.chdir('/content/camp')\n"
     "if uploaded:\n"
     "    names = ' '.join(shlex.quote(f'/content/uploads/{n}') for n in uploaded)\n"
     "    !python SCRIPTS/camp.py add-photos --figure \"$FIGURE\" --class \"$CLASS\" {names}\n"
     "    !rm -f {names}\n"
     "else:\n"
     "    print(\"No photos chosen. Run this cell again and pick your photos.\")\n"
     "!python SCRIPTS/camp.py check\n"),
    ("code", SAVE_CELL),
]

PY101_AND_API = [
    ("code", run_me_first(load_work=False)),
    ("markdown", "# Day 1 — Python 101 and your first API\n"
                 "Run each cell, read what it prints, then do the 👉 try it."),
    ("markdown", "## 1–2. print, variables and types"),
    ("code", "name = \"Kuiil\"     # str  # ✏️ change me\ncount = 12          # int\nprice = 4.50        # float\n"
             "is_droid = False    # bool\nprint(name, count, price, is_droid)\n"
             "# 👉 try it: set name to your favourite figure and run again\n"),
    ("markdown", "## 3. Lists"),
    ("code", "bins = [\"droids\", \"helmets\", \"jedi_sith\", \"aliens\", \"humans\"]\n"
             "print(bins[0], len(bins))\n# 👉 try it: print the last bin\n"),
    ("markdown", "## 4. Dictionaries"),
    ("code", "prices = {\"sw1244\": 6.0, \"sw0107\": 450.0}\nprint(prices[\"sw1244\"])\n"
             "prices[\"sw0001\"] = 2.0\nprint(prices)\n"),
    ("markdown", "## 5–6. if and for"),
    ("code", "confidence = 0.62\nthreshold = 0.70  # ✏️ change me\n"
             "for c in [0.95, 0.62, 0.40]:\n    if c < threshold:\n        print(c, \"-> Not sure bin\")\n"
             "    else:\n        print(c, \"-> sort it\")\n"),
    ("markdown", "## 7. Functions"),
    ("code", "def choose_bin(cls, conf, threshold):\n    if conf < threshold:\n        return 6\n"
             "    return bins.index(cls) + 1\n\nprint(choose_bin(\"aliens\", 0.9, 0.7))\n"),
    ("markdown", "## 8–9. Files and CSVs"),
    ("code", "# A file is just text saved on disk\n"
             "with open(\"my_first_file.txt\", \"w\") as f:\n    f.write(\"Kuiil,6.0\\n\")\n"
             "with open(\"my_first_file.txt\") as f:\n    print(f.read())\n"),
    ("code", "import pandas as pd\nlookup = pd.read_csv(\"LOOKUP/all_sw_minifigs.csv\")\n"
             "print(len(lookup), \"Star Wars minifigs\")\nlookup.head()\n"),
    ("markdown", "## Your first API — ask a website for data\n"
                 "An **API** is a web address that answers with data instead of a page."),
    ("code", "import requests\n\nurl = \"https://api.openverse.org/v1/images/\"\n"
             "params = {\"q\": \"lego boba fett\", \"license\": \"cc0,by\", \"page_size\": 5}  # ✏️ change me\n\n"
             "response = requests.get(url, params=params, timeout=10)\nprint(response.status_code)  # 200 means OK\n\n"
             "data = {\"results\": []}  # stays empty if the website says no\n"
             "if response.status_code != 200:\n"
             "    print(\"The website said no (status\", response.status_code, \"). Wait a minute and run this cell again.\")\n"
             "    print(response.text[:200])\n"
             "else:\n"
             "    data = response.json()  # the reply becomes a Python dictionary\n"
             "    print(data[\"result_count\"], \"photos found\")\n"
             "    for photo in data[\"results\"]:\n"
             "        print(photo[\"title\"], \"|\", photo[\"license\"], \"|\", photo[\"url\"])\n"),
    ("markdown", "### Exercise: keep only photos whose title contains the figure's name"),
    ("code", "figure = \"boba fett\"  # ✏️ change me\n"
             "matches = [p for p in data[\"results\"] if figure in (p.get(\"title\") or \"\").lower()]\n"
             "print(len(matches), \"of\", len(data[\"results\"]), \"titles mention\", figure)\n"),
]

DAY2_TRAIN = [
    ("code", run_me_first(load_work=True)),
    ("markdown", "# Day 2 — Train your model\n"
                 "Cell 2 trains for a few minutes on the normal (CPU) runtime — no settings to change. "
                 "Cell 3 shows how it did on figures it has **never seen**."),
    ("code",
     "# 🧠 Run this step — check the data, then train\n"
     "EPOCHS = 10  # ✏️ change me: more epochs = longer training (it stops early if it stops improving)\n"
     "USE_INSTRUCTOR_MODEL = False  # ✏️ change me: True only if your training keeps failing\n"
     "if USE_INSTRUCTOR_MODEL:\n"
     "    !python SCRIPTS/camp.py use-instructor-model\n"
     "else:\n"
     "    !python SCRIPTS/camp.py check && python SCRIPTS/camp.py train --epochs {EPOCHS}\n"),
    ("code",
     "# 📊 See the result — the confusion matrix, then save your work\n"
     "import json, os\n"
     "from IPython.display import Image, display\n"
     "chart = '/content/work/results/confusion.png'\n"
     "report_path = '/content/work/results/train_report.json'\n"
     "instructor = False\n"
     "if os.path.exists(report_path):\n"
     "    try:\n"
     "        with open(report_path) as f:\n"
     "            report = json.load(f)\n"
     "    except (ValueError, OSError):\n"
     "        report = {}\n"
     "    if not isinstance(report, dict):\n"
     "        report = {}\n"
     "    if report.get('split') == 'instructor':\n"
     "        instructor = True\n"
     "        print(\"Using the instructor's model: no chart for it\")\n"
     "    elif isinstance(report.get('accuracy'), (int, float)):\n"
     "        print(f\"Test accuracy: {report['accuracy']:.0%}\")\n"
     "if not instructor:\n"
     "    if os.path.exists(chart):\n"
     "        print('Chart from your last training')\n"
     "        display(Image(chart))\n"
     "    else:\n"
     "        print('No chart yet: run cell 2 first.')\n"
     + SAVE_CELL),
]

DAY2_LEAKAGE = [
    ("code", run_me_first(load_work=True)),
    ("markdown", "# Day 2 stretch — the leakage trap\n"
                 "Train once more, but split by **photo** instead of by figure. The same figure can then be in "
                 "training AND test. Compare the two scores and explain the gap."),
    ("code",
     "# 🧪 Run this step — train with the wrong (photo) split\n"
     "EPOCHS = 10  # ✏️ change me\n"
     "!python SCRIPTS/camp.py train --epochs {EPOCHS} --by-photo\n"),
    ("code",
     "# 🔍 See the result — figure split vs photo split\n"
     "import json, os\n"
     "NO_SCORE = 'no fair score (instructor model or not trained yet)'\n"
     "def score(path):\n"
     "    if not os.path.exists(path):\n"
     "        return None, NO_SCORE\n"
     "    try:\n"
     "        with open(path) as f:\n"
     "            report = json.load(f)\n"
     "    except (ValueError, OSError):\n"
     "        return None, 'report unreadable'\n"
     "    if not isinstance(report, dict):\n"
     "        return None, 'report unreadable'\n"
     "    if report.get('accuracy') is None or report.get('split') == 'instructor':\n"
     "        return None, NO_SCORE\n"
     "    return report['accuracy'], ''\n"
     "fair, fair_note = score('/content/work/results/train_report.json')\n"
     "leaky, leaky_note = score('/content/work/results/by_photo/train_report.json')\n"
     "print('Split by figure (fair):', fair_note if fair is None else f'{fair:.0%}')\n"
     "print('Split by photo (leaky):', leaky_note if leaky is None else f'{leaky:.0%}')\n"
     "# 👉 try it: why is the photo split's score higher? Which number would you trust on Day 5?\n"
     + SAVE_CELL),
]

PY101_PART2 = [
    ("code", run_me_first(load_work=True)),
    ("markdown", "# Day 2 — Python 101, part 2\nRun each cell, read what it prints, then do the 👉 try it."),
    ("markdown", "## 10. NumPy arrays and shapes — a photo is a grid of numbers"),
    ("code",
     "import sys; sys.path.insert(0, '/content/camp/SCRIPTS')\n"
     "import glob\n"
     "from campkit.dataset import square_and_resize\n"
     "photos = sorted(glob.glob('/content/work/photos/*/*.jpg'))\n"
     "if not photos:\n"
     "    print('No photos yet: run day1 first')\n"
     "else:\n"
     "    photo = photos[0]\n"
     "    pixels = square_and_resize(photo)\n"
     "    print(photo)\n"
     "    print('shape:', pixels.shape)   # (height, width, red/green/blue)\n"
     "    print('top-left pixel:', pixels[0, 0])\n"
     "    # 👉 try it: print the pixel in the middle, pixels[112, 112]\n"),
    ("markdown", "## 11. Plotting with matplotlib"),
    ("code",
     "import pandas as pd\n"
     "import matplotlib.pyplot as plt\n"
     "figs = pd.read_csv('/content/work/figures.csv')\n"
     "counts = figs['class'].value_counts()\n"
     "counts.plot(kind='bar', title='Photos per class')\n"
     "plt.show()\n"
     "# 👉 try it: count figures instead of photos with figs.groupby('class')['figure_id'].nunique()\n"),
    ("markdown", "## 12. Using a library: model.predict"),
    ("code",
     "import glob, os, sys\n"
     "sys.path.insert(0, '/content/camp/SCRIPTS')\n"
     "import keras\n"
     "from campkit.dataset import square_and_resize\n"
     "from campkit.paths import CLASSES\n"
     "photos = sorted(glob.glob('/content/work/photos/*/*.jpg'))\n"
     "model_path = '/content/work/results/model.keras'\n"
     "if not photos:\n"
     "    print('No photos yet: run day1 first')\n"
     "elif not os.path.exists(model_path):\n"
     "    print('No model yet: run day2_train first and load its team_work.zip here.')\n"
     "else:\n"
     "    pixels = square_and_resize(photos[0])\n"
     "    model = keras.models.load_model(model_path)\n"
     "    probs = model.predict(pixels[None], verbose=0)[0]\n"
     "    for name, p in zip(CLASSES, probs):\n"
     "        print(f'{name:<10} {p:.0%}')\n"),
    ("markdown", "## 13. Reading errors (tracebacks) — read the LAST line first"),
    ("code",
     "bins = ['droids', 'helmets']; prices = {'sw1244': 6.0}\n"
     "mistakes = {'bins[9]': lambda: bins[9],\n"
     "            'prices[\"sw9999\"]': lambda: prices[\"sw9999\"],\n"
     "            'int(\"ten\")': lambda: int(\"ten\")}\n"
     "for text, run in mistakes.items():\n"
     "    try:\n"
     "        run()\n"
     "    except Exception as e:\n"
     "        print(f'{text:<20} -> {type(e).__name__}: {e}')\n"
     "# 👉 try it: which error means 'that key is not in the dictionary'?\n"),
    ("code",
     "# 🔴 This cell fails on purpose: read the LAST line of the red message first\n"
     "bins[9]\n"),
]

NOTEBOOKS = {
    "day1_python101_and_api.ipynb": PY101_AND_API,
    "day1_photos_and_check.ipynb": PHOTOS_AND_CHECK,
    "day2_train.ipynb": DAY2_TRAIN,
    "day2_stretch_leakage.ipynb": DAY2_LEAKAGE,
    "day2_python101_part2.ipynb": PY101_PART2,
}


def to_ipynb(cells) -> dict:
    out = []
    for kind, src in cells:
        cell = {"cell_type": kind, "metadata": {}, "source": src.splitlines(keepends=True)}
        if kind == "code":
            cell.update(execution_count=None, outputs=[])
        out.append(cell)
    return {"cells": out, "nbformat": 4, "nbformat_minor": 4,
            "metadata": {"colab": {"provenance": []},
                         "kernelspec": {"name": "python3", "display_name": "Python 3"},
                         "language_info": {"name": "python"}}}


def main(out_dir: Path) -> list:
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    written = []
    for name, cells in NOTEBOOKS.items():
        path = out_dir / name
        path.write_text(json.dumps(to_ipynb(cells), indent=1, ensure_ascii=False) + "\n", encoding="utf-8")
        written.append(path)
    return written


if __name__ == "__main__":
    for p in main(Path(sys.argv[1]) if len(sys.argv) > 1 else Path(__file__).resolve().parent.parent / "NOTEBOOKS"):
        print(p)

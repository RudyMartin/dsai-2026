# dsai_2026 — Sorting LEGOs Challenge: Design

**Status:** design approved in conversation 2026-12-08; awaiting review of this written spec.
**Owner:** Rudy Martin
**Lineage:** dsai-2024 (MobileNetV2 transfer learning, rock-paper-scissors), dsai-2025 (YOLOv8 block detector, ESP32 camera, robot arm/conveyor), dsai-2025-revised (5-day "zero failure points" camp structure).

---

## 1. Summary

A 5-day high school **Python camp**. Teams build an AI that sorts LEGO Star Wars minifigures into bins by figure type. They collect and label photos, train a classifier, choose a confidence threshold, and connect the model to a physical sorter (in-person track) or an on-screen sorter (virtual track). On Day 5 every team sorts, identifies and prices the same "mystery lot" and competes on one shared leaderboard.

**Audience:** mixed ability. Every day has a **Floor goal** that every team must reach and a **Stretch goal** for advanced teams.

**Format:** hybrid.
- **In-person track:** ESP32 camera + servo/conveyor sorter, laptop does the prediction.
- **Virtual track:** same notebooks, own phone photos, on-screen "virtual sorter".
- Both tracks score on the same Day 5 challenge and leaderboard.

---

## 2. Classes and scoring

Five figure-type classes plus a reject bin:

| Bin | Class folder | Includes | Visual cue |
|---|---|---|---|
| 1 | `droids` | battle droids, astromechs, protocol droids | mechanical body |
| 2 | `helmets` | troopers, pilots, Mandalorians | full helmet hides face |
| 3 | `jedi_sith` | Jedi, Sith | robes, hoods, lightsabers |
| 4 | `aliens` | non-human species | non-human head |
| 5 | `humans` | bare human heads, no robes | human face |
| 6 | *Not sure* | any prediction below the team's confidence threshold | — |

**Labeling rule for edge cases:** if a figure fits two classes, the first matching row in the table above wins (e.g. a helmeted Jedi pilot → `helmets` only if the helmet hides the face; otherwise `jedi_sith`). Teams log any figure they argued about in `DATA/disputes.csv`.

**Challenge score:** +1 for each figure in the correct bin, −1 for each figure in a wrong bin, 0 for each figure in *Not sure*. This makes the threshold a strategy decision (precision vs. coverage).

---

## 3. System pipeline

```
phone + ESP32-cam photos ─► labeled class folders + figures.csv
        │
        ▼
Colab: MobileNetV2 transfer learning (adapted from dsai-2024 RPS notebook)
        │  model file (.keras)
        ▼
laptop: frame ─► predict ─► class + confidence ─► threshold ─► bin number
        │                                             │
        │ in-person: bin # over Wi-Fi ─► ESP32 servo/conveyor ─► physical bin
        │ virtual:   bin # ─► on-screen virtual sorter (bin counts + score)
```

**Units (each one testable on its own):**

| Unit | Input | Output | Depends on |
|---|---|---|---|
| Data checker (notebook 1) | class folders + `figures.csv` | report: counts per class, unlabeled photos, figures missing from csv, by-figure train/test split | nothing |
| Trainer (notebook 2) | split from data checker | model file + accuracy + confusion matrix | TensorFlow/Keras in Colab |
| Threshold tool (notebook 3) | model + test split | coverage vs. accuracy table for thresholds 0.5–0.95; chosen threshold | trainer output |
| Predictor (`SORTER/laptop/predict.py`) | one image + model + threshold | `(class, confidence, bin)` | model file |
| Camera source | ESP32-cam stream **or** laptop webcam **or** a folder of images | frames | nothing |
| Bin sender (`SORTER/laptop/send_bin.py`) | bin number | HTTP request to ESP32 | ESP32 on Wi-Fi |
| ESP32 sorter (`SORTER/esp32/`) | bin number via HTTP | servo moves to bin | 2025 servo code |
| Virtual sorter (`SORTER/laptop/virtual_sorter.py`) | stream of `(class, confidence, bin)` | on-screen bins, counts, live score | predictor |
| Scorer (notebook 5) | team predictions CSV + answer key | score, per-class accuracy, leaderboard row | nothing |

The predictor never knows which camera source or which sorter is attached. That lets the in-person and virtual tracks share all code except the last step, and lets any broken hardware be swapped for the virtual sorter without code changes beyond one setting.

---

## 4. Data

**Sources**

| Set | Contents | Who makes it | In repo? |
|---|---|---|---|
| Starter set | Rudy's 58 photos (`sw_001`–`sw_066`), relabeled into the 5 classes | Rudy (Claude first pass, Rudy corrects) | yes |
| Team photos | ~15 photos per class per team, phone + ESP32-cam | students, Day 1 | team's own copy only |
| Mystery lot | one eBay lot kept sealed until Day 5; Rudy photographs it for the virtual track | Rudy | no — released Day 5, answer key instructor-only |
| eBay test links | `DATA/ebay_test_urls.csv` — links to listing photos, loaded at runtime, test-only | Rudy | links only, never images |
| Figure lookup | 200-figure BrickLink workbook exported to `LOOKUP/sw_minifigs_200.csv` | Rudy | yes (IDs, names, years, links; no BrickLink images) |
| Prices | `DATA/prices.csv` — 5 recent eBay sold prices per figure, collected by hand | students | yes |
| Kit lots | `DATA/kit_lots.csv` — each eBay lot bought: listing ID, price paid, figure count, date | Rudy | yes |

**`figures.csv` columns:** `photo, figure_id, class, source (starter|team|lot), team, notes`. `figure_id` is a physical-figure label (e.g. `F017`) so the same figure's photos always stay on the same side of the split; `sw_id` is optional and filled only when known from the lookup.

**Split rule:** train/test is split **by `figure_id`, never by photo**. Notebook 1 enforces this and refuses to produce a split where a figure appears on both sides.

**Image rules:**
- Only Rudy's and students' own photos are committed.
- BrickLink and eBay images are linked, never copied, never used for training.
- Photos show figures only, never students' faces.
- Images are stored as `.jpg`, upright (no EXIF rotation), RGB, full resolution; resizing to 224 px happens in the notebook (decision from the 2026-12-08 image cleanup).

---

## 5. Five-day plan

| Day | Theme | Floor goal (every team) | Stretch goal |
|---|---|---|---|
| 1 | **Make It See** — collect | Photograph team figures (~15 per class), sort into class folders, fill `figures.csv`, run the data checker clean | Vary lighting, angle and background on purpose; log what was varied |
| 2 | **Make It Learn** — train | Run notebook 2 on starter + team photos; read accuracy and the confusion matrix | Leakage trap: compare split-by-photo vs. split-by-figure scores and explain the gap |
| 3 | **Make It Decide** — confidence + value | Live webcam/ESP32-cam demo showing class + confidence; choose threshold with notebook 3 | Retrain after targeted photos of the 3 worst mistakes; start `prices.csv`; run the eBay-photo test-only check (domain shift) |
| 4 | **Make It Move** — sort | In-person: laptop sends bins to pre-wired ESP32 sorter. Virtual: virtual sorter shows bins and live score | Run int8 model on the ESP32-S3 and compare speed/accuracy to the laptop |
| 5 | **Show Off** — Real-World Lot Challenge | Sort the mystery lot (in-person: physical lot; virtual: Rudy's photos of the same lot); submit predictions CSV; present | Identify figures via the lookup; price each bin from `prices.csv` (median); "Our lot was worth $__, paid $__, sorter got __% right" |

**Fallbacks (no team ends a day with nothing):**
- Day 1: starter set alone is enough to continue.
- Day 2: a pre-trained instructor model is available to any team whose training fails.
- Day 3: the predictor can read a folder of images if the camera fails.
- Day 4: any in-person team whose hardware fails switches to the virtual sorter (one setting).
- Day 5: the scorer works from a predictions CSV, so a team can submit even if live sorting fails.

---

## 6. The eBay strand

1. **Buying the kit (before camp).** Rudy buys 2–3 bulk lots and records each in `kit_lots.csv`. One lot stays sealed as the mystery lot.
2. **Value per bin.** Students hand-collect 5 recent sold prices per figure using eBay's "Sold items" filter into `prices.csv` (`figure_id, sw_id, price, sold_date, condition, listing_url`). Lesson: median vs. mean, outliers, sample size. No scraping and no API keys in student hands.
3. **Real-world photo test.** Notebook 3 stretch loads `ebay_test_urls.csv` at runtime and reports accuracy on those photos vs. on baseplate photos. Test-only, never training, never saved. **Pre-camp check:** Rudy confirms this use is acceptable under eBay's terms; if not, students take their own "messy" photos (kitchen table, poor light) instead.
4. **Day 5 lot challenge.** Sort → identify → price, as in Section 5.

---

## 7. Leaderboard (hybrid)

- Each team submits `predictions.csv` (`photo_or_slot, predicted_bin`) for the mystery lot.
- In-person teams record what their physical sorter did (bin per figure slot); virtual teams submit from the virtual sorter's log.
- The instructor runs the scorer notebook against the answer key and posts the leaderboard (shared sheet or slide). No web service is built.
- Ties are broken by fewest wrong bins.

---

## 8. Repo layout (`rudymartin/dsai-2026`, local until Rudy approves publishing)

```
dsai-2026/
├── README.md
├── CAMP_STRUCTURE/          # schedule, instructor guide, fallbacks, hybrid logistics
├── DATA/
│   ├── starter/{droids,helmets,jedi_sith,aliens,humans}/
│   ├── figures.csv
│   ├── kit_lots.csv
│   ├── prices.csv           # template; students fill
│   ├── ebay_test_urls.csv   # links only
│   └── disputes.csv
├── NOTEBOOKS/
│   ├── 0_python_101.ipynb
│   ├── 1_collect_and_check.ipynb
│   ├── 2_train_mobilenetv2.ipynb
│   ├── 3_confidence_threshold.ipynb
│   ├── 4_stretch_int8_export.ipynb
│   └── 5_score_challenge.ipynb
├── SORTER/
│   ├── laptop/              # predict.py, send_bin.py, virtual_sorter.py, config
│   └── esp32/               # bin-number HTTP endpoint → servo (from 2025 code)
├── LOOKUP/sw_minifigs_200.csv
├── APPENDIX/learning_python_101.md
└── docs/superpowers/specs/  # this file
```

The mystery lot answer key and Day 5 photos are **not** in the repo until after camp.

---

## 9. Testing

- **Data checker:** run on a deliberately broken sample (missing label, figure on both sides of a split, rotated image) and confirm it reports each problem.
- **Trainer:** smoke test on the starter set must finish in Colab free tier in under 10 minutes and beat chance (20%).
- **Predictor:** fixed test images with known classes return the expected class; a blank image returns *Not sure*.
- **Bin sender + ESP32:** each bin number 1–6 moves the servo to the right position (bench test before camp).
- **Virtual sorter:** replaying a recorded predictions log gives the same score as the scorer notebook.
- **Scorer:** a hand-computed example (3 correct, 1 wrong, 1 Not sure = +2) matches.
- **Dry run:** one full Day 1–5 pass by an instructor (or Claude for the software parts) before camp.

---

## 10. Pre-camp tasks for Rudy

1. Correct the first-pass class labels on the 58 starter photos.
2. Buy 2–3 eBay lots; fill `kit_lots.csv`; keep one sealed; photograph it for the virtual track (release Day 5).
3. Confirm the eBay test-only image-link use is acceptable, or choose the "messy photos" alternative.
4. Bench-test the 2025 servo/conveyor kit.
5. Decide the virtual track's registration and how remote teams get figures (own figures vs. mailed kits).

---

## Appendix A — Learning Python 101

This is a **Python camp**: the appendix (`APPENDIX/learning_python_101.md` + `NOTEBOOKS/0_python_101.ipynb`) teaches exactly the Python the camp uses, each idea tied to a LEGO example. Target: 60–90 minutes on Day 1 morning, revisited as reference.

| # | Topic | LEGO example | Used in |
|---|---|---|---|
| 1 | Running a cell; `print`; comments | `print("Hello, droid")` | all notebooks |
| 2 | Variables and types (`int`, `float`, `str`, `bool`) | `count = 12`, `price = 4.50`, `name = "Kuiil"` | all |
| 3 | Lists and indexing | `bins = ["droids", "helmets", ...]`; `bins[0]` | classes |
| 4 | Dictionaries | `prices = {"sw1244": 6.0}` | lookup, prices |
| 5 | `if` / `elif` / `else` | `if confidence < threshold: bin = 6` | threshold, predictor |
| 6 | `for` loops and `range` | loop over photos in a folder | data checker |
| 7 | Functions (`def`, parameters, `return`) | `def choose_bin(cls, conf, threshold):` | predictor |
| 8 | Files and folders (`pathlib`) | list `DATA/starter/droids/*.jpg` | data checker |
| 9 | Reading CSVs with pandas | `pd.read_csv("DATA/prices.csv")`; `.median()` | prices, scorer |
| 10 | NumPy arrays and shapes | image as `(224, 224, 3)` array | trainer |
| 11 | Plotting with matplotlib | bar chart of photos per class; accuracy curve | checker, trainer |
| 12 | Using a library: Keras `model.predict` | predict one image, read the probabilities | predictor |
| 13 | Reading errors (tracebacks) | the three most common camp errors and their fixes | all |

Each topic has one worked example, one "change it" exercise and one check-yourself question. The notebook uses only the standard library, pandas, NumPy, matplotlib and Keras — the same set the camp notebooks use.

# dsai_2026 — Sorting LEGOs Challenge: Design

**Status:** design approved in conversation 2026-12-08 (rev 2: strategy tracks); awaiting review of this written spec.
**Owner:** Rudy Martin
**Lineage:** dsai-2024 (MobileNetV2 transfer learning, rock-paper-scissors), dsai-2025 (YOLOv8 block detector, ESP32 camera, robot arm/conveyor), dsai-2025-revised (5-day "zero failure points" camp structure).

---

## 1. Summary

A 5-day high school **Python camp** framed as a business problem: *your team has bought a lot of used LEGO Star Wars minifigures — use data science and AI vision to get the best return.*

Every team builds the same **shared core** (Days 1–3): collect and label photos, train a 5-class figure-type classifier, choose a confidence threshold, collect sold prices. Each team then picks one **strategy track** — a different way to maximize return, each built on a different machine learning / computer vision skill. On Day 5 every team applies its strategy to the same **mystery lot**, and is scored on simulated return against a fixed price book.

**Audience:** mixed ability. Every day and every track has a **Floor goal** that every team must reach and a **Stretch goal**.

**Modes (hybrid):**
- **In-person mode:** ESP32 camera + servo/conveyor sorter; the laptop does the prediction.
- **Virtual mode:** same notebooks, own phone photos, on-screen "virtual sorter".
- Both modes play the same tracks (with the fit noted in Section 3) and the same Day 5 challenge.

---

## 2. Shared core: classes and data

Five figure-type classes plus a reject bin:

| Bin | Class folder | Includes | Visual cue |
|---|---|---|---|
| 1 | `droids` | battle droids, astromechs, protocol droids | mechanical body |
| 2 | `helmets` | troopers, pilots, Mandalorians | full helmet hides face |
| 3 | `jedi_sith` | Jedi, Sith | robes, hoods, lightsabers |
| 4 | `aliens` | non-human species | non-human head |
| 5 | `humans` | bare human heads, no robes | human face |
| 6 | *Not sure* | prediction below the team's confidence threshold | — |

**Labeling rule for edge cases:** apply the rows top to bottom and use the first whose visual cue the figure shows (a Jedi pilot whose helmet hides the face → `helmets`; with face visible → `jedi_sith`). Teams log any figure they argued about in `DATA/disputes.csv`.

**Data sources**

| Set | Contents | Who makes it | In repo? |
|---|---|---|---|
| Starter set | Rudy's 58 photos (`sw_001`–`sw_066`), relabeled into the 5 classes | Rudy (Claude first pass, Rudy corrects) | yes |
| Team photos | ~15 photos per class per team, phone + ESP32-cam | students, Day 1 | team's own copy only |
| Gem references | 1–3 photos each of ~15–20 high-value kit figures, with `sw_id` | Rudy | yes |
| Pile photos | 3–4 candidate lots photographed as piles, figures boxed (YOLO labels), each with an asking price and a reserve (minimum bid) in `DATA/piles/lots.csv` | Rudy | yes (except the mystery lot) |
| Mystery lot | one eBay lot kept sealed until Day 5; Rudy photographs it for virtual mode | Rudy | no — released Day 5; answer key instructor-only |
| eBay test links | `DATA/ebay_test_urls.csv` — listing-photo links, loaded at runtime, test-only | Rudy | links only, never images |
| Figure lookup | 200-figure BrickLink workbook exported to `LOOKUP/sw_minifigs_200.csv` | Rudy | yes (IDs, names, years, links; no images) |
| Prices | `DATA/prices.csv` — 5 recent eBay sold prices per figure, collected by hand | students (Rudy seeds the gems) | yes |
| Kit lots | `DATA/kit_lots.csv` — each lot bought: listing ID, price paid, figure count, date | Rudy | yes |

**`figures.csv` columns:** `photo, figure_id, class, source (starter|team|lot|gem), team, sw_id, notes`. `figure_id` labels a physical figure (e.g. `F017`); `sw_id` is filled only when known.

**Split rule:** train/test is split **by `figure_id`, never by photo**. The data checker refuses a split where one figure is on both sides.

**Image rules:** only Rudy's and students' own photos are committed; BrickLink and eBay images are linked, never copied, never trained on; photos show figures only, never faces; images are upright RGB `.jpg` at full resolution, resized to 224 px in the notebook.

---

## 3. Strategy tracks

Each track is one way to maximize return, centred on one ML/vision skill. Difficulty rises from Track 1 to Track 4; struggling teams are steered to Track 1, which is the shared core taken further.

| Track | ML / vision skill | How it makes money | Builds on | Mode fit |
|---|---|---|---|---|
| **1. Bin Builders** | Image classification + confidence calibration (per-class precision/recall, thresholds) | Pure themed bins sell as sets at a premium | dsai-2024 MobileNetV2 + robot sorter | best in-person |
| **2. Gem Hunters** | Embeddings + similarity search (nearest neighbour against gem references; few-shot; open-set "not a known gem") | Find the rare high-value figures and sell them individually; bulk the rest | shared model with its classifier head removed | either |
| **3. Lot Scouts** | Object detection + counting (YOLOv8 finds every figure in a pile photo → crop → classify → sum value) | Bid on undervalued lots, skip overpriced ones | dsai-2025 YOLOv8 block-detector cookbook | best virtual |
| **4. Value Predictors** | Regression from images (price from image features + class/year; visual attributes such as "has accessory") | Set listing prices close to true value | shared model features + `prices.csv` | best virtual |

### Track goals

| Track | Floor goal | Stretch goal |
|---|---|---|
| 1. Bin Builders | Per-class precision/recall report; threshold chosen; mystery lot sorted into bins (robot or virtual sorter) | Reliability diagram (calibration); a separate threshold per class |
| 2. Gem Hunters | Run the prepared embedding notebook: top-1 match + distance for each figure; choose a distance cutoff for "gem / not a gem" | Plot gem vs. non-gem distances (open-set trade-off); add augmented reference photos and measure the change |
| 3. Lot Scouts | Run the instructor-trained figure detector on pile photos; compare counts to true counts; estimate each lot's value (count × median price per class); apply a bid rule | Fine-tune the detector on extra labeled piles; analyse counting errors; add a risk margin to the bid |
| 4. Value Predictors | Linear regression of price on class + year; report mean absolute error (MAE) | Add image embeddings and visual attributes; compare MAE; show which features matter |

### Scoring

All values come from the **Day 5 price book**: medians from the class's `prices.csv`, frozen at the start of Day 5, minus ~13% simulated eBay fees. Nothing is actually sold.

| Track | Revenue rule |
|---|---|
| 1. Bin Builders | Each bin sells at the "set" price × purity; a bin under 80% purity sells at bulk price. *Not sure* figures sell at bulk price. |
| 2. Gem Hunters | Each correctly identified gem earns its individual price. Each false "gem" costs a listing fee and then sells at bulk price. Everything else sells at bulk price. |
| 3. Lot Scouts | For each of 3–4 candidate lots the team chooses to buy, profit = true lot value − bid (bid must be at or above the lot's reserve price). Skipping a lot scores 0. |
| 4. Value Predictors | A figure sells if the team's price ≤ its price-book value and earns the team's price; otherwise it is unsold and earns 0. |

**Comparing across tracks:** every team's result is reported as **lift over the baseline** — the return from selling the whole lot as one mixed bulk lot (Tracks 1, 2, 4) or from paying the asking price for every candidate lot (Track 3). The leaderboard ranks teams within each track and gives one overall award for the largest lift. Ties are broken by the smaller worst-case loss.

---

## 4. System pipeline

```
photos ─► labeled class folders + figures.csv ─► Colab: MobileNetV2 transfer learning ─► model
                                                                                          │
                     ┌────────────────────────────┬───────────────────────────┬──────────┴───────────┐
               Track 1: classify            Track 2: embed              Track 3: detect          Track 4: features
               + threshold ─► bin #         + nearest gem               ─► crops ─► classify     + table ─► price
                     │                            │                           │                       │
   in-person: bin # ─► ESP32 servo         gem / bulk decision          lot value ─► bid         listing prices
   virtual:   bin # ─► virtual sorter              └──────────────┬────────────┴───────────────────────┘
                                                                  ▼
                                               decisions CSV ─► scorer (price book) ─► lift + leaderboard
```

**Units (each testable on its own):**

| Unit | Input | Output | Depends on |
|---|---|---|---|
| Data checker (nb 1) | class folders + `figures.csv` | counts per class, problems found, by-figure train/test split | nothing |
| Trainer (nb 2) | split | model file, accuracy, confusion matrix | Keras in Colab |
| Threshold tool (nb 3) | model + test split | coverage vs. accuracy for thresholds 0.5–0.95 | trainer |
| Predictor (`SORTER/laptop/predict.py`) | image + model + threshold | `(class, confidence, bin)` | model |
| Camera source | ESP32-cam stream, webcam, or image folder | frames | nothing |
| Bin sender + ESP32 sorter | bin number over HTTP | servo moves to bin | 2025 servo code |
| Virtual sorter | stream of predictions | on-screen bins, counts | predictor |
| Track 1 notebook | model + test split | per-class precision/recall, calibration, thresholds | trainer |
| Track 2 notebook | model + gem references | embeddings, nearest gem + distance, cutoff | trainer |
| Track 3 notebook | pile photos + detector + classifier | boxes, counts, lot value estimate, bid | instructor detector, trainer |
| Track 4 notebook | model features + `prices.csv` | price model, MAE, listing prices | trainer |
| Scorer (nb 5) | decisions CSV + price book + answer key | revenue, lift over baseline, leaderboard row | nothing |

Every track ends in one **decisions CSV** with a track-specific column set (Section 7), so a single scorer handles all four tracks and both modes.

---

## 5. Five-day plan

| Day | Theme | Floor goal (every team) | Stretch goal |
|---|---|---|---|
| 1 | **Make It See** — collect | Python 101 (Appendix A); API lesson L1; photograph team figures (~15/class); fill `figures.csv`; data checker runs clean | Vary lighting, angle, background on purpose and log it |
| 2 | **Make It Learn** — train | Train the shared classifier on starter + team photos; read accuracy and confusion matrix | Leakage trap: split-by-photo vs. split-by-figure, explain the gap |
| 3 | **Make It Decide** — confidence, prices, pick a track | AM: live demo with class + confidence, choose threshold; API lesson L2; start `prices.csv` (with the instructor eBay CSV). PM: choose a strategy track and run its kickoff notebook | eBay test-only photo check (domain shift); retrain on the 3 worst mistakes |
| 4 | **Make It Earn** — sort + build the strategy | AM: every in-person team runs the robot sorter once (virtual teams: virtual sorter). PM: reach the track Floor goal | Track Stretch goal; on-device int8 model on ESP32-S3 (any in-person team) |
| 5 | **Show Off** — Mystery Lot Challenge | Price book frozen; apply the track strategy to the mystery lot (Lot Scouts: bid on candidate lots); submit decisions CSV; present | Present lift with evidence: "our strategy beat bulk by $__ because __" |

**Fallbacks (no team ends a day with nothing):**
- Day 1: the starter set alone is enough to continue.
- Day 2: a pre-trained instructor model is available to any team whose training fails.
- Day 3: the predictor can read an image folder if the camera fails; a team that cannot choose is placed in Track 1.
- Day 4: an in-person team whose hardware fails switches to the virtual sorter (one setting); each track notebook ships with a working example run.
- Day 5: the scorer only needs a decisions CSV, so a team can submit even if live sorting fails.

---

## 6. The eBay strand

1. **Buying the kit (before camp).** Rudy buys 2–3 bulk lots, records each in `kit_lots.csv`, keeps one sealed as the mystery lot, and photographs 3–4 lots as piles for Lot Scouts.
2. **Prices.** Students hand-collect 5 recent sold prices per figure with eBay's "Sold items" filter into `prices.csv` (`figure_id, sw_id, price, sold_date, condition, listing_url`). Lesson: median vs. mean, outliers, sample size. No scraping; no API keys in student hands.
3. **Real-world photo test.** Day 3 stretch loads `ebay_test_urls.csv` at runtime and compares accuracy on those photos with accuracy on baseplate photos. Test-only, never trained on, never saved. **Pre-camp check:** Rudy confirms this use is acceptable under eBay's terms; otherwise students take their own "messy" photos instead.
4. **Mystery Lot Challenge** (Day 5) — Section 3 scoring.

---

## 6b. API lessons (students' first APIs)

Kept deliberately simple: one call, one JSON reply, one loop.

| Lesson | When | API | Key? | What students do |
|---|---|---|---|---|
| **L1 — Your first API** | Day 1 PM, after Python 101 | Openverse image search (`api.openverse.org/v1/images/`) | no | `requests.get(url, params=...)`, check `status_code`, `response.json()`, loop over results; exercise: keep only photos whose **title contains the figure's name** |
| **L2 — An API with a key** | Day 3 AM, with prices | Rebrickable minifig lookup | one free key, stored in **Colab Secrets** (never typed into a cell) | look up a figure, read its BrickLink `sw` code and sets; lesson on keeping keys secret |
| **Instructor: eBay** | before camp | eBay Browse API, using eBay's official [ebay-oauth-python-client](https://github.com/eBay/ebay-oauth-python-client) for the token step | Rudy's keys, run through `r-swarm-auth` | 1–2 listings per sw code; **a listing counts only if its title contains the exact sw code**; links only (no images saved) → `DATA/ebay_sw_links.csv`, which students load as "data collected through an API" for pricing (Tracks 2 and 4) |

Students never handle eBay's OAuth token flow. The eBay CSV is refreshed before camp and used test-only, consistent with Section 6.

**Colab without the mess:** notebooks never mount Google Drive. The first cell downloads the camp data (repo zip or release asset) into the Colab session, so every team starts from the same files with one click; teams save their own photos and results by downloading a zip at the end of each day.

---

## 7. Decisions CSV and leaderboard

| Track | Decisions CSV columns |
|---|---|
| 1. Bin Builders | `figure_slot, predicted_bin` |
| 2. Gem Hunters | `figure_slot, gem_sw_id_or_blank` |
| 3. Lot Scouts | `lot_id, buy (yes/no), bid` |
| 4. Value Predictors | `figure_slot, listing_price` |

- In-person teams record what their physical sorter did per figure slot; virtual teams submit from their notebook or the virtual sorter's log.
- The instructor runs the scorer against the answer key and price book and posts the leaderboard (shared sheet or slide). No web service is built.

---

## 8. Repo layout (`rudymartin/dsai-2026`, local until Rudy approves publishing)

```
dsai-2026/
├── README.md
├── CAMP_STRUCTURE/            # schedule, instructor guide, fallbacks, modes, track selection
├── DATA/
│   ├── starter/{droids,helmets,jedi_sith,aliens,humans}/
│   ├── gems/                  # gem reference photos + gems.csv
│   ├── piles/                 # candidate-lot pile photos + YOLO labels
│   ├── figures.csv  kit_lots.csv  prices.csv  ebay_test_urls.csv  disputes.csv
├── NOTEBOOKS/
│   ├── 0_python_101.ipynb
│   ├── 1_collect_and_check.ipynb
│   ├── 2_train_mobilenetv2.ipynb
│   ├── 3_confidence_threshold.ipynb
│   ├── 4_stretch_int8_export.ipynb
│   ├── 5_score_challenge.ipynb
│   └── tracks/
│       ├── T1_bin_builders.ipynb
│       ├── T2_gem_hunters.ipynb
│       ├── T3_lot_scouts.ipynb
│       └── T4_value_predictors.ipynb
├── SORTER/
│   ├── laptop/                # predict.py, send_bin.py, virtual_sorter.py, config
│   └── esp32/                 # bin-number HTTP endpoint → servo (from 2025 code)
├── LOOKUP/sw_minifigs_200.csv
├── APPENDIX/learning_python_101.md
└── docs/superpowers/specs/    # this file
```

The mystery-lot photos, answer key and Day 5 price book stay out of the repo until after camp.

---

## 9. Testing

- **Data checker:** a deliberately broken sample (missing label, figure on both sides of the split, rotated image) reports each problem.
- **Trainer:** smoke test on the starter set finishes on Colab free tier in under 10 minutes and beats chance (20%).
- **Predictor:** fixed images return the expected class; a blank image returns *Not sure*.
- **Bin sender + ESP32:** bin numbers 1–6 each move the servo to the right position (bench test).
- **Track notebooks:** each runs end to end on its shipped example data and writes a valid decisions CSV.
- **Detector (Track 3):** counts on the labeled pile photos are within ±1 of the true count on at least 3 of 4 piles.
- **Scorer:** hand-computed examples for each track's revenue rule and the baseline match the scorer exactly.
- **Dry run:** one full Day 1–5 pass per track by an instructor (Claude for the software parts) before camp.

---

## 10. Pre-camp tasks for Rudy

1. Correct the first-pass class labels on the 58 starter photos.
2. Buy 2–3 eBay lots; fill `kit_lots.csv`; keep one sealed; photograph it for virtual mode (release Day 5).
3. Photograph 3–4 lots as piles for Lot Scouts (Claude can draft the box labels for correction).
4. Photograph ~15–20 high-value figures as gem references and seed their prices.
5. Confirm the eBay test-only image-link use is acceptable, or choose the "messy photos" alternative.
6. Bench-test the 2025 servo/conveyor kit.
7. Decide virtual-mode registration and how remote teams get figures (own figures vs. mailed kits).

---

## Appendix A — Learning Python 101

This is a **Python camp**. The appendix (`APPENDIX/learning_python_101.md` + `NOTEBOOKS/0_python_101.ipynb`) teaches exactly the Python the camp uses, each idea tied to a LEGO example. Target: 60–90 minutes on Day 1 morning, then used as reference.

| # | Topic | LEGO example | Used in |
|---|---|---|---|
| 1 | Running a cell; `print`; comments | `print("Hello, droid")` | all notebooks |
| 2 | Variables and types (`int`, `float`, `str`, `bool`) | `count = 12`, `price = 4.50`, `name = "Kuiil"` | all |
| 3 | Lists and indexing | `bins = ["droids", "helmets", ...]`; `bins[0]` | classes |
| 4 | Dictionaries | `prices = {"sw1244": 6.0}` | lookup, prices, price book |
| 5 | `if` / `elif` / `else` | `if confidence < threshold: bin = 6` | threshold, predictor, bid rule |
| 6 | `for` loops and `range` | loop over photos in a folder | data checker |
| 7 | Functions (`def`, parameters, `return`) | `def choose_bin(cls, conf, threshold):` | predictor, tracks |
| 8 | Files and folders (`pathlib`) | list `DATA/starter/droids/*.jpg` | data checker |
| 9 | Reading CSVs with pandas | `pd.read_csv("DATA/prices.csv")`; `.median()` | prices, scorer, Track 4 |
| 10 | NumPy arrays and shapes | image as `(224, 224, 3)`; an embedding as a 1,280-number vector | trainer, Track 2 |
| 11 | Plotting with matplotlib | bar chart of photos per class; accuracy curve | checker, trainer, tracks |
| 12 | Using a library: Keras `model.predict` | predict one image, read the probabilities | predictor |
| 13 | Reading errors (tracebacks) | the three most common camp errors and their fixes | all |

Each topic has one worked example, one "change it" exercise and one check-yourself question. The notebook uses only the standard library, pandas, NumPy, matplotlib and Keras (plus Ultralytics in Track 3), the same set the camp notebooks use.

# dsai_2026 — Sorting LEGOs Challenge: Design

**Status:** design approved in conversation 2026-12-08 (rev 3: common reproducible environment — Colab running pinned scripts + instructor sorter stations); awaiting review of this written spec.
**Owner:** Rudy Martin
**Lineage:** dsai-2024 (MobileNetV2 transfer learning, rock-paper-scissors), dsai-2025 (YOLOv8 block detector, ESP32 camera, robot arm/conveyor), dsai-2025-revised (5-day "zero failure points" camp structure).

---

## 1. Summary

A 5-day high school **Python camp** framed as a business problem: *your team has bought a lot of used LEGO Star Wars minifigures — use data science and AI vision to get the best return.*

Every team builds the same **shared core** (Days 1–3): collect and label photos, train a 5-class figure-type classifier, choose a confidence threshold, collect sold prices. Each team then picks one **strategy track** — a different way to maximize return, each built on a different machine learning / computer vision skill. On Day 5 every team applies its strategy to the same **mystery lot**, and is scored on simulated return against a fixed price book.

**Audience:** mixed ability. Every day and every track has a **Floor goal** that every team must reach and a **Stretch goal**.

**Modes (hybrid):**
- **In-person mode:** ESP32 camera + servo/conveyor sorter; the laptop does the prediction.
- **Virtual mode:** same Colab notebooks, own phone photos, on-screen "virtual sorter" (`camp sort --virtual`).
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
| Starter set | Rudy's 58 photos (`sw_001`–`sw_066`), relabeled into the 5 classes | Rudy (first-pass labels, Rudy corrects) | yes |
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
| 2. Gem Hunters | Run `camp track T2`: top-1 match + distance for each figure; choose a distance cutoff for "gem / not a gem" | Plot gem vs. non-gem distances (open-set trade-off); add augmented reference photos and measure the change |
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

## 3b. Two recognition models (owner decision 2026-12-11)

| Model | Question it answers | Output | Used by |
|---|---|---|---|
| **A — class sorter** | "Which bin?" | one of the 5 classes + confidence | Day 2–4 sorting, Track 1 |
| **B — sw identifier** | "Exactly which minifigure is this?" | top-3 BrickLink sw codes with scores and a trait-by-trait explanation | Track 2 (gems), Track 4 (pricing), Day 5 lot identification |

Model A is the classifier built in Plan 2. Model B works like the owner's BAYC pricing toolkit: every item is described by **traits**, and traits drive both identification and pricing comps.

### Traits (generated, not hand-labelled)

`LOOKUP/sw_traits.csv` gives every minifigure in `all_sw_minifigs.csv` a trait vector, built automatically from Rebrickable's free parts data (inventory parts, part names, part categories, colours). Exact parts are kept for fine matching; the model learns **coarse traits** it can actually see:

| Trait | Values (approx.) | Comes from |
|---|---|---|
| `headwear_type` | helmet, hair, hood, cap/hat, none | Minifig Headwear part name |
| `headwear_colour` | ~12 colour families | headwear colour |
| `head_colour` | yellow, light nougat, other | head colour |
| `torso_colour` | ~12 colour families | upper-body colour |
| `arms_colour` | ~12 colour families | upper-body part name ("White Arms") or colour |
| `legs_colour` | ~12 colour families | lower-body colour |
| `neckwear` | cape/armour/scarf, none | Minifig Neckwear present |
| `class` | the 5 camp classes | class rules of Section 2 (droids = brick-built or droid names) |

Colour families group Rebrickable's colours (e.g. white; black; light grey; dark grey; tan/nougat; brown; red/dark red; blue/dark blue; green/olive; yellow/gold; orange; trans/chrome/other).

### How Model B identifies a figure

> **Status (2026-12-16): planned, not proven.** In instructor-side testing, reading these traits from real photos with trait heads (step 1 below) did not work well enough to use: it did not beat simply guessing the most common value by the required margin. Model B's method is therefore being redesigned before it is built. The likely first cut is image similarity to reference photos (step 3), with catalogue facts used to group look-alikes and explain the candidates. Steps 1, 2 and 4 below describe the original plan, not a tested method.

1. **Trait model:** the same frozen MobileNetV2 base as Model A, with one small softmax head per trait. Its training labels come from `sw_traits.csv` for every photo whose sw code is known (starter set, open-licensed photos with a `fig_num`, eBay reference photos once allowed).
2. **Trait shortlist:** every figure in the database is scored by how likely its trait vector is under the predicted trait probabilities (sum of log-probabilities); the top ~30 form the shortlist. This also works for figures with no photo at all.
3. **Photo match:** shortlisted figures that have reference photos are re-ranked by image similarity (cosine similarity of the frozen base's features — the Track 2 "nearest neighbour" method).
4. **Answer:** top-3 sw codes, each with its score and which traits agreed or disagreed ("white helmet ✓, black head ✓, white legs ✓ → sw0275 white prototype Boba Fett").

### Evaluation and honesty rules

- Model B is scored by **top-1 and top-3 accuracy** on held-out photos of known sw codes.
- Reference photos and test photos of the same sw code must come from **different sources** (different listing/seller, or starter vs. eBay) so a test photo is never matched against a copy of itself.
- Model A's figure split rules are unchanged.

### Data and gating

- Trait table and coarse maps: public (`LOOKUP/`), built by an instructor script in CI from Rebrickable downloads.
- Reference photos: owner's starter photos and open-licensed photos (public); eBay reference photos stay in the instructor-side private data store and are used for training and reference only after the owner confirms eBay's API terms allow it. Students receive Model B as an instructor-trained model plus a reference index of image features, never the eBay photos.
- Students run Model B through one command (`camp identify <photo>`) on Day 3 onward; Track 2 and Track 4 use its sw codes and traits for gem spotting and pricing.

---

## 3c. Films and graph analysis (owner decision 2026-12-11; planned after Model B)

### Figure-to-film pairs

- `LOOKUP/films.csv`: a fixed list of films, series and other sources (`film_id, title, type, era, year`).
- `LOOKUP/sw_films.csv`: **many-to-many** pairs (`sw_id, fig_num, film_id, is_primary, source, confidence, notes`) — one row per figure–film pair, because many figures appear in several films.
- Filled first by hand for the identified starter figures (`source = manual`, reviewed by the owner), then for every figure from the BrickLink catalogue's film/series categories (one download by the owner) or Brickset subthemes.
- `era` lets a figure be placed when only the trilogy is known (e.g. a combined "Episode 4/5/6" category).

### Graph and cluster analysis (the karate-club idea)

Zachary's karate club is the classic network whose communities match its two real factions. The camp repeats that with minifigures, using what Colab already ships: `networkx==3.7` (includes the karate-club graph), `python-louvain==0.16` (Louvain community detection), `scikit-learn==1.6.1`.

| Graph | Nodes and edges | Expected communities | Used for |
|---|---|---|---|
| **Co-appearance** | figures; an edge when two figures come in the same set, weighted by shared sets | films and scenes (Hoth, Endor, Mandalorian, Clone Wars) | checked against `sw_films.csv`, as the karate split is checked against the real factions; communities become themed bundles for Track 1 |
| **Trait similarity** | figures; edges to the most similar trait vectors (`sw_traits.csv`) | visual families (troopers, Jedi, droids, aliens) | cross-checks the 5 classes; better Model B shortlists |
| **Set–figure (bipartite)** | sets and figures | rarity and centrality (a figure in 1 set vs. 40) | rarity as a gem signal (Track 2) and a price feature (Track 4), like trait rarity in the BAYC toolkit |

Lesson flow (Day 3 or 4): Louvain on the built-in karate club → the same code on the co-appearance graph → score communities against the film table (share of figures in their community's main film) → turn rarity/centrality into gem and price features.

Order of work: film table → trait table → graphs (the film pairs are the answer key that says whether clustering worked).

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

**One common, reproducible environment (student machines are not relied on):**

| Where | Who uses it | What runs there |
|---|---|---|
| **Colab** (any browser, Google account only) | students | every student step, as a pinned script: data check, training (free GPU), threshold, prices, track analysis, scoring, charts |
| **Sorter station** (one camp laptop or Pi per robot, set up by the instructor) | instructor sets up; students only use it | live camera demo and sorting, because it must reach the ESP32 on the local network |

- **Pinned:** the first cell of every notebook fetches the camp repo at a fixed release tag and installs `requirements.txt` with exact versions. Every team, every day, gets the same code and packages. The sorter stations are built from the same tag.
- **Students install nothing** and change no settings. Their own laptops, tablets or Chromebooks only run a browser.

**Notebook shape (every notebook, every day — 3 cells):**
1. **Run me first** — fetch repo at the tag, install pinned packages, load the team's work zip (one upload; skipped on Day 1).
2. **Run this step** — one `camp` command, e.g. `!python camp.py check`. Lines students may change are marked `# ✏️ change me`.
3. **See the result** — the table or chart for that step, then a button-free download of the updated team work zip (`team_work.zip`).

No Google Drive mounting, no Secrets panel, no menu settings. The team's work travels as one zip: downloaded at the end of each session, uploaded by cell 1 next time; instructors keep a copy of each team's zip at the end of every day.

**The `camp` commands** (one Python program, `SCRIPTS/camp.py`, readable and commented; students run it, advanced teams read and change it; each command testable on its own):

| Command | Runs in | Input | Output | Depends on |
|---|---|---|---|---|
| `camp setup` | Colab cell 1 | — | camp data + lookup in place, environment version check | nothing |
| `camp add-photos` | Colab | photos uploaded from phones / ESP32-cam (one zip or multi-select) | photos filed into class folders, rows added to `figures.csv` | setup |
| `camp check` | Colab | class folders + `figures.csv` | counts per class, problems found, by-figure train/test split | setup |
| `camp train` | Colab (GPU) | split | model file, accuracy, confusion matrix. Student defaults: 10 epochs, early-stopping patience 3, learning rate 1e-3, balanced class weights, validation figures taken from the training figures of classes with 3+ figures | check |
| `camp threshold` | Colab | model + test split | coverage vs. accuracy for thresholds 0.5–0.95; chosen threshold saved | train |
| `camp export` | Colab | model + threshold | `model_for_station.zip` (handed to the instructor) | threshold |
| `camp live` | sorter station | camera (ESP32-cam, webcam, or image folder) | live class + confidence on screen | station has the team's model |
| `camp sort` / `--virtual` | sorter station / Colab | camera or photo folder + model + threshold | bins → ESP32 servo over HTTP, or on-screen virtual sorter; log of every decision | export |
| `camp prices` | Colab | team-collected prices + instructor eBay CSV | `prices.csv` cleaned, medians per figure | setup |
| `camp track T1`…`T4` | Colab | model + track data (gem references, pile photos, prices) | the track's analysis + `decisions.csv` | train (T3 also uses the instructor detector) |
| `camp score` | Colab | `decisions.csv` + price book + answer key | revenue, lift over baseline, leaderboard row | nothing |
| `camp charts` | Colab | team work | photos per class, accuracy curve, confusion matrix, threshold curve, track charts | any of the above |
| `camp leaderboard` | instructor | all teams' score rows | leaderboard table + chart | score |


Every track ends in one **decisions CSV** with a track-specific column set (Section 7), so a single scorer handles all four tracks and both modes.

### 4b. Sorter station: camera and verification layer (planned for Plan 3)

Note added 2026-12-11; to be designed in the Plan 3 spec, not built in Plan 1.

The instructor-managed sorter stations will reuse **an instructor-side camera and verification tool** (internal; Go) for the parts that run next to the robot:

| Use | What the tool provides | Notes |
|---|---|---|
| Station camera capture | webcam capture | Linux stations only (Pi or Linux laptop); a Mac station needs another capture path |
| Checking the robot | an observe / assert pattern | a new observation type, "figure in bin N", so every sort can be verified (bench test before camp, Day 5 challenge) |
| Optional "small model vs giant model" lesson | a driver backed by a large vision model | instructor-only, run through the instructor's credential manager; students never handle an API key; compares the team's own trained model with a general-purpose vision model on the same challenge photos |

Boundaries:
- Students' work stays in Colab (Python). The tool runs only on sorter stations, which the instructor builds from the release tag.
- The team's model still makes the sorting decision (`camp sort`); the tool captures frames and verifies outcomes, it does not replace the classifier.
- The tool keeps its own licence; camp code that calls it keeps the camp licence (MIT).

---

## 5. Five-day plan

| Day | Theme | Floor goal (every team) | Stretch goal |
|---|---|---|---|
| 1 | **Make It See** — collect | Python 101 (Appendix A); first API lesson; photograph team figures (~15/class); fill `figures.csv`; data checker runs clean | Vary lighting, angle, background on purpose and log it |
| 2 | **Make It Learn** — train | Train the shared classifier on starter + team photos; read accuracy and confusion matrix | Leakage trap: split-by-photo vs. split-by-figure, explain the gap |
| 3 | **Make It Decide** — confidence, prices, pick a track | AM: live demo with class + confidence, choose threshold; start `prices.csv` (with the instructor eBay CSV). PM: choose a strategy track and run `camp track` for it once on the example data | eBay test-only photo check (domain shift); retrain on the 3 worst mistakes |
| 4 | **Make It Earn** — sort + build the strategy | AM: every in-person team runs the robot sorter once (virtual teams: virtual sorter). PM: reach the track Floor goal | Track Stretch goal; on-device int8 model on ESP32-S3 (any in-person team) |
| 5 | **Show Off** — Mystery Lot Challenge | Price book frozen; apply the track strategy to the mystery lot (Lot Scouts: bid on candidate lots); submit decisions CSV; present | Present lift with evidence: "our strategy beat bulk by $__ because __" |

**Fallbacks (no team ends a day with nothing):**
- Day 1: the starter set alone is enough to continue.
- Day 2: a pre-trained instructor model is available to any team whose training fails.
- Day 3: the predictor can read an image folder if the camera fails; a team that cannot choose is placed in Track 1.
- Day 4: an in-person team whose hardware fails switches to the virtual sorter (one setting); each track command ships with a working example run.
- Day 5: the scorer only needs a decisions CSV, so a team can submit even if live sorting fails.

---

## 6. The eBay strand

1. **Buying the kit (before camp).** Rudy buys 2–3 bulk lots, records each in `kit_lots.csv`, keeps one sealed as the mystery lot, and photographs 3–4 lots as piles for Lot Scouts.
2. **Prices.** Students hand-collect 5 recent sold prices per figure with eBay's "Sold items" filter into `prices.csv` (`figure_id, sw_id, price, sold_date, condition, listing_url`). Lesson: median vs. mean, outliers, sample size. No scraping; no API keys in student hands.
3. **Real-world photo test.** Day 3 stretch loads `ebay_test_urls.csv` at runtime and compares accuracy on those photos with accuracy on baseplate photos. Test-only, never trained on, never saved. **Pre-camp check:** Rudy confirms this use is acceptable under eBay's terms; otherwise students take their own "messy" photos instead.
4. **Mystery Lot Challenge** (Day 5) — Section 3 scoring.

---

## 6b. API lesson (students' first API) — keep it simple

One lesson, one API, no keys: one call, one JSON reply, one loop.

| Lesson | When | API | Key? | What students do |
|---|---|---|---|---|
| **Your first API** | Day 1 PM, after Python 101 | Openverse image search (`api.openverse.org/v1/images/`) | no | `requests.get(url, params=...)`, check `status_code`, `response.json()`, loop over results; exercise: keep only photos whose **title contains the figure's name** |

Everything that needs a key is done by the instructor before camp and handed to students as a CSV:

| Instructor tool | API | Output students get |
|---|---|---|
| sw-code lookup | Rebrickable (Rudy's key, via the instructor's credential manager) | `sw_id` filled in `LOOKUP/all_sw_minifigs.csv` |
| eBay listings | eBay Browse API, token step via eBay's official [ebay-oauth-python-client](https://github.com/eBay/ebay-oauth-python-client) (Rudy's keys, via the instructor's credential manager) | `DATA/ebay_sw_links.csv`: 1–2 listings per sw code; **a listing counts only if its title contains the exact sw code**; links only, no images saved; used for pricing (Tracks 2 and 4), test-only per Section 6 |

Students never handle API keys, tokens or secrets.

**Colab, kept simple** (2024 experience: Colab confused students): see Section 4, *One common, reproducible environment* — 3-cell notebooks running pinned scripts, no Drive, no Secrets, students edit only `# ✏️ change me` lines.

---

## 7. Decisions CSV and leaderboard

| Track | Decisions CSV columns |
|---|---|
| 1. Bin Builders | `figure_slot, predicted_bin` |
| 2. Gem Hunters | `figure_slot, gem_sw_id_or_blank` |
| 3. Lot Scouts | `lot_id, buy (yes/no), bid` |
| 4. Value Predictors | `figure_slot, listing_price` |

- In-person teams record what their physical sorter did per figure slot; virtual teams submit from `camp track` or the virtual sorter's log.
- The instructor runs the scorer against the answer key and price book and posts the leaderboard (shared sheet or slide). No web service is built.

---

## 8. Repo layout (`RudyMartin/dsai-2026`, public)

```
dsai-2026/
├── README.md
├── CAMP_STRUCTURE/            # schedule, instructor guide, fallbacks, modes, track selection
├── DATA/
│   ├── starter/{droids,helmets,jedi_sith,aliens,humans}/
│   ├── gems/                  # gem reference photos + gems.csv
│   ├── piles/                 # candidate-lot pile photos + YOLO labels
│   ├── figures.csv  kit_lots.csv  prices.csv  ebay_test_urls.csv  disputes.csv
├── SCRIPTS/
│   ├── camp.py                # the one program: every `camp <command>` in Section 4
│   └── campkit/               # its parts: data, train, predict, sort, tracks/, score, charts
├── requirements.txt           # exact pinned versions (Colab + sorter stations)
├── NOTEBOOKS/                 # thin 3-cell Colab notebooks, one per session; all logic is in SCRIPTS
│   ├── day1_python101_and_api.ipynb
│   ├── day1_photos_and_check.ipynb
│   ├── day2_train.ipynb
│   ├── day3_threshold_and_prices.ipynb
│   ├── day3_pick_track.ipynb
│   ├── day4_track.ipynb
│   └── day5_challenge.ipynb
├── STATION/                   # instructor-managed sorter station
│   ├── setup.sh               # builds the station from the same release tag + requirements.txt
│   └── esp32/                 # bin-number HTTP endpoint → servo (from 2025 code)
├── INSTRUCTOR/                # keyed tools run before camp via the instructor's credential manager: Rebrickable sw codes, eBay listings
├── LOOKUP/                    # minifig database (all_sw_minifigs.csv and sources)
├── APPENDIX/learning_python_101.md
└── docs/superpowers/specs/    # this file
```

The mystery-lot photos, answer key and Day 5 price book stay out of the repo until after camp.

---

## 9. Testing

- **Data checker:** a deliberately broken sample (missing label, figure on both sides of the split, rotated image) reports each problem.
- **Trainer:** `camp train` on the starter set finishes on the Colab free GPU in under 10 minutes and beats chance (20%).
- **Predictor:** fixed images return the expected class; a blank image returns *Not sure*.
- **Bin sender + ESP32:** bin numbers 1–6 each move the servo to the right position (bench test).
- **Track commands:** each `camp track` runs end to end on its shipped example data and writes a valid decisions CSV.
- **Detector (Track 3):** counts on the labeled pile photos are within ±1 of the true count on at least 3 of 4 piles.
- **Scorer:** hand-computed examples for each track's revenue rule and the baseline match the scorer exactly.
- **Reproducible environment:** a fresh Colab session from the release tag gives the same package versions and the same `camp check` / `camp score` output on the example data as the sorter station; a notebook whose cell 1 is run twice, or after a runtime restart, still works.
- **Dry run:** one full Day 1–5 pass per track by an instructor before camp.

---

## 10. Pre-camp tasks for Rudy

1. Correct the first-pass class labels on the 58 starter photos.
2. Buy 2–3 eBay lots; fill `kit_lots.csv`; keep one sealed; photograph it for virtual mode (release Day 5).
3. Photograph 3–4 lots as piles for Lot Scouts (box labels can be drafted for Rudy to correct).
4. Photograph ~15–20 high-value figures as gem references and seed their prices.
5. Confirm the eBay test-only image-link use is acceptable, or choose the "messy photos" alternative.
6. Bench-test the 2025 servo/conveyor kit.
7. Decide virtual-mode registration and how remote teams get figures (own figures vs. mailed kits).
8. Build the sorter stations from the release tag with `STATION/setup.sh`, and freeze the release tag before camp (no code changes during camp except fixes released as a new tag).

---

## Appendix A — Learning Python 101

This is a **Python camp**. The appendix (`APPENDIX/learning_python_101.md` + the Python 101 cells in `NOTEBOOKS/day1_python101_and_api.ipynb`) teaches exactly the Python the camp uses, each idea tied to a LEGO example. Target: 60–90 minutes on Day 1 morning, then used as reference.

| # | Topic | LEGO example | Used in |
|---|---|---|---|
| 1 | Running a cell; `print`; comments | `print("Hello, droid")` | all notebooks; reading `camp.py` |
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

Each topic has one worked example, one "change it" exercise and one check-yourself question. The lesson uses only the standard library, requests, pandas, NumPy, matplotlib and Keras (plus Ultralytics in Track 3), the same set the camp notebooks use.

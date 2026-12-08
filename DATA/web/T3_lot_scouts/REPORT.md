# T3 Lot Scouts — image report

Date: 2026-12-08. Source: Openverse API (Flickr and rawpixel results), 37 search calls. No Python and no jq were used. Thumbnails were checked on contact sheets, and each copied image was viewed full size before it was annotated.

## Totals

| | Count |
|---|---|
| Unique candidates screened | 404 (copy-eligible) + 41 (link-only search) |
| **Copied** (`images/T3_pile_<nnn>.jpg`) | **58**: 50 CC BY 2.0, 7 CC0, 1 PDM; 9.1 MB |
| **Link-only** (`copied=no`) | **14**: 7 BY-NC-ND, 2 BY-NC-SA, 1 BY-NC, 3 BY-SA, 1 BY-ND |
| Manifest rows | 72 |
| `db_additions.csv` rows | 0 (header only). Every figure found was already in `rebrickable_sw_minifigs.csv` or `sw_minifigs_200.csv` |

The copied files are numbered 001–059. **There is no 022.** It was a non-Star Wars soldier MOC ("Border Report"), so it was deleted before the manifest was written.

## Approximate figure count per image (copied, from `counts.csv`)

| Figures | Images |
|---|---|
| 0–4 | 9 (includes 2 hard negatives: 043 has none, 044 has about 3) |
| 5–9 | 24 |
| 10–19 | 10 |
| 20–49 | 9 |
| 50+ | 6 (007 ≈60, 018 ≈60, 045 ≈95, 046 ≈60, 029 ≈50, 019 ≈130) |

The approximate total is about 1,030 figures. Clutter: 20 low, 16 medium, 22 high.
Classes present (images containing each): helmets 47, droids 23, jedi_sith 20, aliens 18, humans 16. Most images are troopers (stormtroopers, clones, Mandalorians). The aliens and humans classes have fewer examples.

The link-only images add the very large counts: exhibition troop formations (about 200–300), display frames (about 120–130), a real table-top pile (about 150) and a sorted storage box (about 30).

## Best YOLO labelling candidates (moderate count, little overlap)

- **023**: 2 clones, Obi-Wan and 5 battle droids on a plain blue background (8 figures, 3 classes)
- **030**: 10212 Imperial Shuttle line-up (5 figures, exact figure match)
- **038**: line-up of 5 droids (all droids, all different)
- **015**: line-up of 10 mixed sig-figs (5 classes, no overlap)
- **014**: Rex-style clone, Anakin and 4 battle droids (6)
- **025**: 10 stormtroopers and a pilot on a white background (12)
- **037**: 9488 battle pack (4, exact)
- **047**: 4 Death Watch Mandalorians and Boba Fett (5)
- **056**: Hoth rebels and Han (6)
- **058**: C-3PO and R2 colour variants (9)
- **001, 020, 042**: groups of 4 clones (easy warm-up)
- **049, 050**: stormtrooper and Mandalorian line-ups of 8; 050 also shows back views
- **045**: shelf display of about 95 figures, separated by shelves (large but countable)

## Counting-error and hard cases (useful for the exercise)

- **Hard negatives / scale traps:** **043** is a microscale display where about 150 1x1 "troopers" are not minifigures. **055** is a Legoland Miniland scene with brick-built figures, not minifigures. **053** is a large buildable Vader next to minifigures.
- **Non-Star Wars distractors in the frame:** **021** (City figures: mariachi, camera crew), **039** (2 town figures and a Pharaoh's Quest mummy), **042** (toy sharks). Link-only "Surrender" photos include plastic army men.
- **Partial or disassembled figures:** **008** (headless torsos and a loose helmet) and **051** (about 7 loose heads beside the bodies). The lot-condition question is whether these count as figures.
- **Heavy overlap or blur:** 007, 026–029 (stormtrooper ranks), 033 (5 troopers piled on a bicycle), 052 (ring of Kylo Rens), 009–013 (battle dioramas).
- **Collage:** **046** is 4 photos in one image, so it could be double-counted.

## Database linking

- Every manifest row has a `fig_num`, and 048 also has an `sw_id`: sw1163 Bo-Katan. 048 additionally links sw1135, sw1164, sw1172 and sw1113 in its notes.
- `class` is blank for all rows, as the brief asks for piles. Each row's `notes` holds `count≈N`, clutter, the classes present and a `figs:` list of fig_nums. All 76 fig_nums used were checked against `LOOKUP/rebrickable_sw_minifigs.csv`.
- Match quality: `exact` for 030, 031, 032 and 037, because the set is known (10212, 8039, 9488). `likely` for 007, 016, 025, 047, 048 and 056. `generic` for the rest: stormtroopers map to fig-003865, fig-004411 or fig-004063 (Rebels); Phase I clones to fig-003523; battle droids to fig-002330.
- The fig_num on a row is the most common figure in the image, not the only one.

## Problems and licence edge cases

- **034 and 035 (rawpixel, CC0):** Openverse gives no creator, so they are credited as "unknown (via rawpixel)". Rawpixel's CC0 label could not be traced to the original photographer. Drop them if a strict upstream check is wanted.
- **Possibly non-LEGO or custom figures:** 049 and 050 (clear and blue stormtroopers), 052 (custom Kylo Rens by ZEROBAEK), 058 and 059 (red, black and white C-3PO variants from a seller's "Minifigurine" photos), and some of the sig-figs in 015. Fine for detection and counting, but not for valuation.
- **Small images:** 15 copied images are only 400–500 px wide (Masked Builder, qnrshop and similar), including the large-count 018 and 019. Small figures there may be hard for YOLO.
- **Repeated scenes:** 003/004, 017/040, 026/028/029, 030/032 and 058/059 show the same scene from different angles. Keep each pair in the same train/test split.
- **People:** 043 has a person partly in the background, but no face is the subject. No image is mainly about a person.
- **Image cleanup:** the first `sips` pass enlarged small images to 2048 px. All files were then rewritten from the originals at their native size, or reduced to fit 2048 px where larger.

## Verification (main session, 2026-12-08)

Checked independently after hand-back: 58 files in `images/`, all JPEG; every copied manifest row is `by`, `cc0` or `pdm`; every image has exactly one manifest row and a `CREDITS.md` line; no manifest row lacks its file.

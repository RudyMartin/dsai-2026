# T4 Value Predictors — image-finding report (2026-12-08)

## Summary

- **36 copied** images (all Flickr via Openverse; 13 MB, max 2048 px).
- **11 link-only** rows: CC BY-SA, NC or NC-ND photos, plus 2 CC BY photos from Brickset's Flickr account, kept link-only under the fan-site rule.
- **47 manifest rows.** Every row has a Rebrickable `fig_num`. One row also has `sw_id` sw1094 from `sw_minifigs_200.csv`.
- **No database rows added.** `db_additions.csv` has only its header; every figure was already in `rebrickable_sw_minifigs.csv`.
- Below the 60–100 target: open-licensed photos of a single identifiable figure are scarce.

## Counts by class

| Class | Copied | Link-only | Copied matches (exact / likely / generic) |
|---|---|---|---|
| droids | 1 | 4 | 0 / 1 / 0 |
| helmets | 10 | 5 | 3 / 2 / 5 |
| jedi_sith | 14 | 1 | 2 / 4 / 8 |
| aliens | 4 | 0 | 0 / 4 / 0 |
| humans | 7 | 1 | 0 / 3 / 4 |
| **Total** | **36** | **11** | **5 / 14 / 17** |

## Value spread

A tier is given only where a public page cited in `value_refs.csv` supports it. That file has 37 figures; those with a verified BrickLink ID link to the BrickLink price guide, the rest to Brickset pages.

| Tier | Figure | Image | Cited value |
|---|---|---|---|
| high | White prototype Boba Fett, sw0275 / fig-000316 | helmets_009 | about $250–470 (BrickEconomy, Brickranker) |
| mid | Darth Maul with mechanical legs, sw0493 | jedi_sith_011 | about $21–30 (Brickset) |
| mid | General Grievous tan, sw0254 | droids_001 | about $33–52 (Brickset) |
| mid | Admiral Ackbar, sw0247 | aliens_002 | about $12–16 (Brickranker, BrickPicker) |
| low | Scout Trooper 1999, sw0005 | helmets_004, helmets_005 | about $5–10 (Brickset) |

The other figures have no tier: no citation was found (e.g. generic troopers and droids are probably cheap, Aayla Secura sw0284 probably valuable, but both are left blank).

Sources: [BrickEconomy sw0275](https://www.brickeconomy.com/minifig/sw0275/boba-fett-white), [Brickranker sw0275](https://brickranker.com/rankings/minifigures/sw0275), [Brickset 75022](https://brickset.com/minifigs/in-75022-1), [Brickset 8095](https://brickset.com/minifigs/in-8095-1), [Brickranker sw0247](https://brickranker.com/rankings/minifigures/sw0247/admiral-ackbar), [Brickset 7128](https://brickset.com/minifigs/in-7128-1), [BrickLink sw0284](https://www.bricklink.com/catalogItemInv.asp?M=sw0284).

## Attribute coverage

`attributes.csv` has 36 rows, one per copied image; each image was viewed.

| Attribute | yes | no | unclear |
|---|---|---|---|
| has_weapon | 24 | 12 | – |
| has_cape_or_robe | 13 | 23 | – |
| has_helmet | 11 | 25 | – |
| printed_legs | 3 | 22 | 11 |

- **printed_legs** has a third value, `unclear`, for legs hidden, too dark or too small to judge.
- **condition_visible:** 2 `new` (shop product photos), 34 `unclear`. Photos this size do not show wear reliably.

## Problems

1. **Open-licence single-figure photos are scarce.** About 65 Openverse calls (slightly over the ~60 budget). Most results were scenes, life-size statues, cosplay or custom builds. Openverse's `creator` filter is ignored, and anonymous requests are capped at `page_size=20`.
2. **Wikimedia Commons had almost nothing usable** (cosplay and statue photos); one request was rate-limited.
3. **Droids are thin.** Only one droid is copied (Grievous). Battle droids and the super battle droid are link-only. No open-licence R2-D2 or C-3PO minifigure photo turned up.
4. **Probable customs:** the three "Spielbricked" photos (humans_001, jedi_sith_001, helmets_001) show deliberately modified figures; the 501st clone in helmets_007 was photographed in 2009, before LEGO made that print; jedi_sith_005 may be a head swap. Two obvious customs were rejected.
5. **Dispute candidates under the labeling rule:** Darth Vader → `helmets` (helmets is checked before jedi_sith); Lando in skiff-guard disguise and Rey with a face wrap → `humans`; a stormtrooper with its helmet off → `humans`.
6. **Licence edge case:** Brickset's Flickr account posts some photos under CC BY; kept link-only under the "never copy Brickset" rule.
7. **Generic matches:** where several Rebrickable variants fit, the closest was picked and the photo date used to rule out later variants; reasoning is in each row's `notes`.
8. **BrickLink IDs not in LOOKUP:** sw0005, sw0247, sw0254, sw0275, sw0284 and sw0493 were confirmed by web search. They are in `value_refs.csv` and the manifest notes, not the manifest `sw_id` column, which holds only IDs from the LOOKUP files.
9. **No prices collected:** nothing was scraped from eBay and no prices were invented.

## Verification (main session, 2026-12-08)

Checked independently after hand-back: 36 files in `images/`, all JPEG; every copied manifest row is `by` (29) or `cc0` (7) — the agent's summary said 28/8, the manifest is authoritative; every image has a manifest row, an `attributes.csv` row and a `CREDITS.md` line; every copied row's file exists. The stray `/tmp/x1` the agent mentioned is gone.

# T2 Gem Hunters — image report

Date: 2026-12-08. About 47 Openverse calls and 5 Wikimedia Commons calls. No Python and no jq were used.

## Gems (30)

There are 30 gems in `gems.csv`. The value claims are quoted from cited sources: a Brickset article, BrickRanker yearly lists and a Brickfact clone list. They are dated snapshots, not prices set by this project.

- **Ultra-rare promos and exclusives:** sw0158 Chrome Gold C-3PO; sw0465a Yoda NY; sw0107 Cloud City Boba Fett; sw0218 Chrome Black Vader; sw0097 Chrome Stormtrooper; sw0275 White Boba Fett; sw1005 Finch Dallow; sw0315 Shadow ARF Trooper; sw0103 / sw0105 Cloud City Luke and Lando.
- **2008–2014 figures worth about $50–$240:** Fox sw0202; Rex sw0194 and sw0314; Wolffe sw0330; Starkiller sw0181; Kanan sw0577; Female Padawan sw0517; Old Republic Jedi Knight sw0500; Dooku sw0472; Coruscant shock trooper sw0531; tan Grievous sw0254; Cody sw0196.
- **2020–2022 figures worth about $33–$70 that could turn up in a bulk lot:** sw1100 212th Airborne Clone; sw1092 Arvel Crynyd; sw1089 Vicrul; sw1160 Moff Gideon; sw1150 Tech; sw1162 Gar Saxon; sw1213 BD-1; sw1244 Kuiil.

By class: 14 helmets, 6 jedi_sith, 6 humans, 3 droids, 1 aliens.

## Manifest (73 rows)

- 22 copied rows from 20 files. `T2_group_001.jpg` has one row per figure (chrome trooper, Shadow ARF, chrome C-3PO).
- 21 Flickr link-only rows (NC, SA or ND licences).
- 30 BrickLink catalogue link-only rows, one per gem, all `match=exact`. Every gem has at least one reference.

## References per gem

| Gem | Copied | Of which `exact` | Link-only Flickr |
|---|---|---|---|
| sw0315 Shadow ARF | 9 | 9 | 3 |
| sw0097 Chrome Stormtrooper | 3 | 2 | 2 |
| sw0158 Chrome Gold C-3PO | 1 (likely) | 0 | 1 |
| sw0275 White Boba Fett | 1 (likely) | 0 | 3 |
| sw0254 tan Grievous | 1 (likely) | 0 | 0 |
| sw0196 Cody | 2 (likely) | 0 | 0 |
| sw0218 Chrome Black Vader | 0 | 0 | 6 |
| sw0194 Rex | 0 | 0 | 3 (generic) |
| sw0330 Wolffe | 0 | 0 | 1 (generic) |
| sw1150 Tech | 0 | 0 | 1 (generic) |

The other 20 gems have only their BrickLink link. Open-licensed photos of specific variants are scarce. **Rudy's own 1–3 photos per gem will have to be the main reference set.**

## Near-miss negatives (5 copied)

`T2_nearmiss_001`–`005` are custom or unofficial chrome troopers and Vaders. Two show a chrome *silver* Vader; the gem sw0218 is chrome *black*. They are `match=generic`, with `sw_id` blank and the closest `fig_num` filled in. Each note says "NOT A GEM". They are useful for setting the "gem / not a gem" distance cutoff.

## Identity checks

Every copied image was viewed before its `match` value was set.

- **sw0315 Shadow ARF (exact):** `_006` is only the head, so probably leave it out of the references. `_007` and `_008` also show a non-gem figure, so they work as hard negatives if cropped.
- **sw0158 C-3PO in the group photo (likely only):** looks pale or silvery, so it is not confirmed as the gold promo.
- **sw0275 White Boba Fett (likely):** the photo dates from December 2010, which rules out the 2015 version, sw0631.
- **Rejected after viewing (not recorded):** a normal Valentine Yoda, a helmetless "Rex", bootleg-looking line-ups, MOCs with no identifiable figure, photos of sealed bags and boxes.
- **Flickr link-only rows** were judged from title, date and creator only, so they are `likely` or `generic`.

## Database rows added (`db_additions.csv`)

- sw0465a Yoda NY I Heart Torso: not in either lookup file.
- sw1213 BD-1 (set 75335): not in either lookup file.

## Database linking

- Pre-2018 gems link through Rebrickable `fig_num`, because `sw_minifigs_200.csv` only covers 2018–2022.
- sw1244 Kuiil is in the sw_200 file, but the Rebrickable file only has the 2026 Kuiil, so its `fig_num` is blank.
- Commander Fox has two Rebrickable prints (fig-003730 and fig-013702); fig-003730 was used.
- sw1092 Arvel Crynyd is mapped to fig-008021 (same set and year): likely, not exact.

## Licence and quality notes

- NC, SA and ND Flickr photos are link-only. BrickLink images are link-only and never copied.
- Wikimedia Commons had nothing usable: the hits were cosplay photos where a person is the subject.
- The Masked Builder photos have a small watermark, and `T2_sw0315_004` has a title banner. Crop these before computing embeddings.

## Verification (main session, 2026-12-08)

Checked independently after hand-back: 20 files in `images/` (6.9 MB), all JPEG; every copied manifest row is `by` (18) or `cc0` (4); every image has a manifest row and a `CREDITS.md` line; every copied row's file exists. `gems.csv` has 30 rows. Note: this manifest's `file` column includes the `images/` prefix (T3's does not); normalise when merging.

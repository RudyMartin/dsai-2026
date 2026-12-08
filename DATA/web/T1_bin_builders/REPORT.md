# T1 Bin Builders — image search report (2026-12-08)

| Class | Copied | Link-only | Rows | Target |
|---|---|---|---|---|
| droids | 8 | 2 | 10 | ~20 |
| helmets | 21 | 0 | 21 | ~20 |
| jedi_sith | 9 | 2 | 11 | ~20 |
| aliens | 15 | 0 | 15 | ~20 |
| humans | 7 | 1 | 8 | ~20 |
| Total | 60 | 5 | 65 | 100 |

- **Images:** 60 JPEGs, 28 MB, all 2048 px or smaller. 54 are CC BY 2.0 and 6 are CC0 1.0, all from Flickr through Openverse.
- **Link-only:** 1 CC BY-SA and 4 CC BY-NC-SA. Nothing came from BrickLink, eBay, LEGO, Brickset or Rebrickable image servers.
- **Database:** 0 rows added. Every row has a `fig_num` that exists in `rebrickable_sw_minifigs.csv`. `sw_id` is blank because no figure is in the 2018–22 list.
- **Match quality:** 17 exact, 12 likely, 36 generic. Each generic row says in `notes` which closest Rebrickable figure was used.

## Method

Searched Openverse (about 69 calls, over the ~60 guide; 6 wasted because the `creator` filter does not work with `q`; Commons added nothing and rate-limited) and looked at about 250 candidates. Rejected group scenes, statues, sets, MOCs, cosplay, non-Star Wars figures and custom figures. Classes were set by looking at each image and applying the spec's top-to-bottom rule.

## Same physical figure (give each group one `figure_id`)

helmets_002–006 (one clone trooper), helmets_012–013 (scout trooper), droids_004–005 (black protocol droid), droids_006–007 (K-3PO), aliens_001–004 (Jawa), aliens_005–006 (Ewok warrior).

## Dispute candidates (for `DATA/disputes.csv`)

- Darth Vader (helmets_020–021): helmets, because the helmet hides the face.
- Maul and Yoda with lightsabers (jedi_sith_004–006): jedi_sith, not aliens.
- Santa Yoda (aliens_015): aliens, because no robe, hood or lightsaber is visible.
- **Jawas (aliens_001–004): hooded, which literally matches the jedi_sith cue, but labelled aliens. The strongest dispute.**
- Open-face pilots (humans_001–002) and the link-only Hoth trooper: humans, because the face is visible.
- Luke in black robes (link-only pair, same figure): jedi_sith.

## Image quality

- Text overlays: droids_001, aliens_011, aliens_013, humans_003, and the "Pucci Playground" watermark on the qnrshop studio shots.
- Non-minifigure objects in view: a blurred wampa (helmets_010), brick-built props, and a book cover printed with a figure (humans_007).
- Uncertain identity: droids_002 (assassin droid, variant unknown, generic) and droids_001 (TC-14, likely).
- Backgrounds and lighting vary well.

## Gaps

- Droids, jedi_sith and humans are under target. Open-licensed photos of these figures alone are rare (most hits were Legoland statues, sets or group scenes). Fill them from the starter set and team photos, or down-sample helmets and aliens.
- No licence edge cases among the copied images.

## Verification (main session, 2026-12-08)

Checked independently after hand-back: 60 files in `images/` (28 MB), all JPEG; every copied manifest row is `by` (54) or `cc0` (6); every image has a manifest row and a `CREDITS.md` line; every copied row's file exists.

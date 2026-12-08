# Brief for the four image-finding agents (dsai_2026 Sorting LEGOs Challenge)

Read the design first: `docs/superpowers/specs/2026-12-08-sorting-legos-challenge-design.md` (Sections 2, 3, 6). The camp is a high school Python camp; teams sort LEGO Star Wars minifigures and compete on simulated return using one of four strategy tracks.

## Your job

Find pictures of LEGO Star Wars minifigures that fit **your track**, and make sure every figure in them is listed in the database.

## Image rule (approved by Rudy, 2026-12-08)

- **Copy** an image into your `images/` folder ONLY if its licence is `cc0`, `pdm` (public domain) or `by` (CC-BY, any version). Record creator + licence + landing page so `CREDITS.md` gives proper attribution.
- **Everything else** (CC-BY-SA, any NC, any ND, unknown, BrickLink, eBay, Rebrickable CDN, LEGO.com, fan sites) → **link only**: a manifest row with `copied=no` and no file.
- Never copy from BrickLink, eBay, LEGO, Brickset or Rebrickable image CDNs, whatever the page says.
- No photos where a person's face is the subject.

## Where to search

- **Openverse API** (aggregates Flickr, Wikimedia Commons and others, with licence metadata, no key needed):
  `https://api.openverse.org/v1/images/?q=<query>&license=cc0,pdm,by&page_size=20&page=<n>`
  Drop the `license=` filter when you want link-only candidates too. Keep total API calls under ~60; vary queries rather than paging deep.
- **Wikimedia Commons API** for exact licences when needed:
  `https://commons.wikimedia.org/w/api.php?action=query&format=json&prop=imageinfo&iiprop=url|extmetadata&titles=File:<name>`
- Web search / page reading for facts (figure names, sw-IDs, values), never for copying images.

Always send `-A 'dsai-camp-survey/0.1'`. Never send names, emails or other personal details in any request.

## Tools (this Mac: macOS 12)

- `curl` for HTTP. **No jq**, and **never run Python** (no python3, pip, pytest). Parse JSON with the built-in JavaScript engine, e.g.:
  `osascript -l JavaScript -e 'const d=JSON.parse($.NSString.stringWithContentsOfFileEncodingError("/path/f.json",4,null).js); d.results.map(r=>[r.license,r.license_version,r.creator,r.url,r.foreign_landing_url,r.title].join("\t")).join("\n")'`
- Save API responses to your scratch dir, not the repo.
- After downloading an image: check it with `file` (must be JPEG or PNG), then `sips -s format jpeg -s formatOptions 90 -Z 2048 in --out images/<name>.jpg` so it is a JPEG no larger than 2048 px. Delete anything that is not a real image.
- Cap: **at most 150 copied images and 40 MB** in your `images/` folder.

## Files you write (ONLY inside `DATA/web/<your track>/` — never touch other folders or the LOOKUP files)

1. `images/<track>_<label>_<nnn>.jpg` — copied open-licensed images. `<label>` is the class (`droids`, `helmets`, `jedi_sith`, `aliens`, `humans`), the sw-ID/fig_num, or `pile`, as fits your track.
2. `manifest.csv` — one row per image found (copied or link-only). Header exactly:
   `file,copied,image_url,landing_url,source,license,license_version,creator,title,class,sw_id,fig_num,match,notes`
   - `file` blank when `copied=no`. `class` is one of the 5 classes (blank for piles). `match` is `exact` (specific variant identified), `likely`, or `generic` (e.g. "a stormtrooper", variant unknown). Quote any field containing a comma.
3. `db_additions.csv` — figures you identified that are **not** already in the database. Header exactly:
   `sw_id,fig_num,name,first_year,class,source_url,notes`
4. `CREDITS.md` — one line per copied image: `file — "title" by creator, licence vX, landing_url`.
5. `REPORT.md` — counts (found / copied / link-only per class or label), database rows added, anything you could not resolve, licence edge cases.

## The database ("be sure the item is listed")

- `LOOKUP/sw_minifigs_200.csv` — 200 BrickLink sw-IDs (2018–2022) from Rudy's workbook.
- `LOOKUP/rebrickable_sw_minifigs.csv` — all 1,556 LEGO Star Wars minifigs from Rebrickable (`fig_num`, name, first year, sets). Rebrickable `fig_num` is NOT a BrickLink sw-ID.

For **every manifest row**, link the figure to the database: fill `sw_id` and/or `fig_num` from those files (grep by name). For a `generic` match, use the closest Rebrickable figure and say so in `notes`. If the figure truly is not in either file, add it to `db_additions.csv` with a source URL proving it exists. Every manifest row must end with a non-blank `sw_id` or `fig_num`, or appear in `db_additions.csv` (piles: link the figures you can identify in `notes`, as `fig_num` list).

## Done means

Files 2–5 exist and are consistent (every copied file has a manifest row and a CREDITS line; no file without a row; every row linked to the database). Do not commit to git; Rudy reviews first. Report back with the REPORT.md summary.

# LOOKUP — the minifigure database

| File | Rows | Key | Source |
|---|---|---|---|
| `sw_minifigs_200.csv` | 200 | BrickLink `sw_id` | Rudy's workbook `LEGO_Star_Wars_200_SW_Minifigures.xlsx` (2026-11-20): 2018–2022 sample, links only |
| `rebrickable_sw_minifigs.csv` | 1,556 | Rebrickable `fig_num` | All minifigs appearing in any LEGO Star Wars set, built 2026-12-08 from the Rebrickable database downloads (minifigs, inventory_minifigs, inventories, sets, themes) |

- Rebrickable `fig_num` (e.g. `fig-018034`) is **not** a BrickLink `sw_id` (e.g. `sw1244`). The two files are joined by name/variant where a figure needs both.
- `first_year` is the earliest year of a Star Wars set containing the figure; `sets` lists those sets.
- `img_url` values are links to Rebrickable's image CDN. They are not copied into this repo.
- Figures found by the image agents but missing from both files are in `DATA/web/<track>/db_additions.csv` until merged.

Data credit: catalog data from [Rebrickable](https://rebrickable.com/downloads/). LEGO® and Star Wars™ are trademarks of their owners; this camp material is not affiliated with or endorsed by them.

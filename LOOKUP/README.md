# LOOKUP — the minifigure database

| File | Rows | Key | Source |
|---|---|---|---|
| `sw_minifigs_200.csv` | 200 | BrickLink `sw_id` | Rudy's workbook `LEGO_Star_Wars_200_SW_Minifigures.xlsx` (2026-11-20): 2018–2022 sample, links only |
| `rebrickable_sw_minifigs.csv` | 1,556 | Rebrickable `fig_num` | All minifigs appearing in any LEGO Star Wars set, built 2026-12-08 from the Rebrickable database downloads (minifigs, inventory_minifigs, inventories, sets, themes) |
| `sw_minifigs_additions.csv` | 4 | BrickLink `sw_id` | Figures the image agents found that are in neither file above (sw0465a Yoda NY, sw1213 BD-1, plus sw0257 and sw0356 book exclusives added 2026-12-11), each with a source URL |
| `sw_to_fig.csv` | 32 | `sw_id` → `fig_num` | Known BrickLink-to-Rebrickable matches from the T2 gem list and T4 value references |
| **`all_sw_minifigs.csv`** | **1,636** | `fig_num` and/or `sw_id` | **Master list: every figure above in one table.** 1,556 Rebrickable figures + 4 added + 76 workbook IDs not yet matched to a `fig_num` (these may duplicate a Rebrickable row whose `sw_id` is blank). `sw_id_source`: verified 32, name match 117, likely (name+year) 2, likely (identification) 1, exact (identification) 1, added 4, workbook 76; 1,403 Rebrickable rows have no `sw_id` yet. `photo_in_repo` lists the tracks holding an open-licensed photo (138 figures). `ebay_search` is a constructed eBay search link per row (by `sw_id`, else name); no eBay pages or photos are fetched or stored. Also exported as the owner's spreadsheet workbook. |
| `films.csv` | 25 | `film_id` | Fixed list of Star Wars films, series and other sources (title, type, era, year), so film names are always spelled the same |
| `sw_films.csv` | 43 | (`sw_id` or `fig_num`) + `film_id` | **Figure-to-film pairs, many-to-many** (Vader is in several films). `is_primary` = yes / no / unknown; `source` = manual / bricklink_category / brickset_subtheme / set_name; `confidence` = exact / likely / character. Started 2026-12-11 with 28 identified starter figures, all `manual`, for the owner to review; the rest will come from the BrickLink catalogue categories. |

- Rebrickable `fig_num` (e.g. `fig-018034`) is **not** a BrickLink `sw_id` (e.g. `sw1244`). The two files are joined by name/variant where a figure needs both.
- `first_year` is the earliest year of a Star Wars set containing the figure; `sets` lists those sets.
- `img_url` values are links to Rebrickable's image CDN. They are not copied into this repo.
- Every row in the four `DATA/web/T*/manifest.csv` files links to a `fig_num` or `sw_id` here (checked 2026-12-08: 257 rows, 164 fig_nums, none missing).

Data credit: catalog data from [Rebrickable](https://rebrickable.com/downloads/). LEGO® and Star Wars™ are trademarks of their owners; this camp material is not affiliated with or endorsed by them.

- 2026-12-11 corrections from the starter-set identification: fig-004033 now carries sw0522 (it wrongly shared sw1235 with fig-012944); fig-010294 now carries sw1096 (the duplicate workbook-only row for sw1096 was removed); two book-exclusive figures added (sw0257 Luke Celebration, sw0356 Han Celebration). `all_sw_minifigs.csv` is now 1,636 rows and `sw_minifigs_additions.csv` 4 rows.

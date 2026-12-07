# Atlas legend panel (step 20) - 2026-12-05

First panel of the atlas figure: a 60 x 90 mm portrait panel (2 x 3 cells) that explains the map.

**Content.** Numbered miniature of the base map with tile outlines; a two-column numbered key of 8 countries and 21 provinces. Provinces use the pale tint of
the map, countries the full hue.

**Decisions.**
- Antibiotic classes is a country (`config/atlas_categories.csv`), hue fuchsia. Reason: class-level model, tiles uncorrelated
  with antibacterial-activity tiles.
- Country hues are pinned in `COUNTRY_HUES`; before, hues followed the alphabetical order of country names.
- A country with a single province of the same name shows no province label on the map (`_place_names`).

- Antibiotic classes now sits above Drug-likeness (`ATLAS_SWAP_COUNTRIES`): step 17 swaps the two countries' centroids
  before the layout, so only their neighbourhood changes. The ADMET tongue (tiles `eos39dp:ppb`, `eos81ew:pampa5_proba1`)
  that sat inside Drug-likeness disappeared with the swap.

- Legend: one border on the miniature (the sheet's triple ruler frame is removed in the panel); the tile close-up was dropped;
  the Chemical space SOM cells are drawn as tiles.
- Borders follow the tile edges as straight segments (`build_geography(style="segments")`); see `scripts/README.md` step 20.

**Open points for review.**
- The PDF holds the province tint as one raster image (as the base map does); the lines, tiles and text are vector.
- Terrain maps in `output/19_atlas_terrain_maps/png` were drawn before these changes and still show the old layout until
  step 19 is re-run with `--all` or the review set.

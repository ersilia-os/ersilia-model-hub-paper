"""Step 33 — circle maps: the mean of a compound set in every atlas tile, as circles on the white geography.

A second way to show a compound set on the atlas, next to the terrains of steps 21–22. Nothing is predicted
or ranked here: the input table holds compounds as rows and model columns whose values are already scaled
over a larger library (for example a percentile over the full MolPort; user decision 2026-12-08). The map is
step 22's geography with no colour fill. Every tile with columns in the table gets one circle, coloured by
the mean value: the mean over compounds of each column (missing values skipped), then the mean over the tile's
columns in the table (user decision 2026-12-08: one circle per tile). Colour: cool-warm (cobalt, white at 0.5,
crimson) on a fixed 0–1 scale; diameter proportional to the distance from 0.5 (area grows with its square, so the
extremes stand out), also on a fixed scale (user decision 2026-12-08). The values themselves are never clipped or rescaled (values outside 0–1 take the end colours).

**Column matching (user decision 2026-12-08: exact version only).** Columns are named
``{model}_{vN}__{column}`` (the form of step 25's condensed table). A column is used when ``model:column`` is
a member of a tile of step 20 and ``vN`` is the version of that model in step 18's cache. Other columns are
listed in ``33_columns.csv`` with the reason; other non-model columns (ids, SMILES) are ignored.

Inputs
------
    --input   CSV or parquet table (compounds x columns)
    output/20_endpoint_atlas_layout/20_atlas_layout.csv, 20_tiles.csv, 20_tile_members.csv   (step 20)
    data/processed/isaura_endpoint_cache/endpoints_all.csv                                  (step 18)

Outputs (output/33_atlas_circle_maps/<name>/)
-------
    png/, pdf/, figure_cells.json   33_circles_<name> and the colour key 33_circles_key
    33_tile_values.csv              tile, country, province, columns used, mean, compounds with a value
    33_columns.csv                  every model column of the input: used, not_on_atlas or version_differs

Usage
-----
    python scripts/33_atlas_circle_maps.py --input tmp/33_demo/molport_random10k.csv --name molport_random10k
"""

import argparse
import os
import re
import sys

import pandas as pd

root = os.path.dirname(os.path.abspath(__file__))
sys.path.append(os.path.join(root, "..", "src"))

from atlas_geography import atlas_geography
from default import ISAURA_ENDPOINT_CACHE_SUBDIR
from plots_atlas import category_colors
from plots_atlas_circles import CircleKeyPlot, CircleMapPlot
from plotting_utils import merge_figure_cells

atlas_dir = os.path.join(root, "..", "output", "20_endpoint_atlas_layout")
cache_table = os.path.join(
    root, "..", "data", "processed", ISAURA_ENDPOINT_CACHE_SUBDIR, "endpoints_all.csv"
)
output_root = os.path.join(root, "..", "output", "33_atlas_circle_maps")
os.makedirs(output_root, exist_ok=True)

COLUMN_RE = re.compile(r"(eos[1-9][a-z0-9]{3})_(v\d+)__(.+)")


def match_columns(header, members, versions):
    """Classify every model column of the input against the atlas tiles.

    Returns
    -------
    pandas.DataFrame
        One row per model column: ``column``, ``model``, ``version``, ``atlas_version``, ``endpoint``, ``tile``
        and ``status`` (``used``, ``not_on_atlas`` or ``version_differs``).
    """
    tile_of = members.set_index("endpoint")["tile"]
    rows = []
    for c in header:
        m = COLUMN_RE.fullmatch(c)
        if not m:
            continue
        model, version, col = m.groups()
        endpoint = f"{model}:{col}"
        tile = tile_of.get(endpoint, "")
        atlas_version = versions.get(model, "")
        if not tile:
            status = "not_on_atlas"
        elif version != atlas_version:
            status = "version_differs"
        else:
            status = "used"
        rows.append(
            dict(
                column=c,
                model=model,
                version=version,
                atlas_version=atlas_version,
                endpoint=endpoint,
                tile=tile,
                status=status,
            )
        )
    return pd.DataFrame(rows)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("--input", required=True, help="CSV or parquet table.")
    parser.add_argument(
        "--name", required=True, help="Label: output folder and figure name."
    )
    parser.add_argument(
        "--out",
        default=None,
        help="Output folder (default output/33_atlas_circle_maps/<name>).",
    )
    args = parser.parse_args()
    if not re.fullmatch(r"[A-Za-z0-9_.-]+", args.name):
        sys.exit("ERROR: --name must be letters, digits, '_', '.' or '-'")
    output_dir = os.path.abspath(args.out or os.path.join(output_root, args.name))
    os.makedirs(output_dir, exist_ok=True)

    layout = pd.read_csv(os.path.join(atlas_dir, "20_atlas_layout.csv"))
    tiles = pd.read_csv(os.path.join(atlas_dir, "20_tiles.csv"))
    members = pd.read_csv(os.path.join(atlas_dir, "20_tile_members.csv"))
    versions = (
        pd.read_csv(cache_table, usecols=["model_id", "version"])
        .drop_duplicates("model_id")
        .set_index("model_id")["version"]
        .to_dict()
    )

    if args.input.endswith(".parquet"):
        table = pd.read_parquet(args.input)
    else:
        table = pd.read_csv(args.input, low_memory=False)
    cols = match_columns(table.columns, members, versions)
    cols.to_csv(os.path.join(output_dir, "33_columns.csv"), index=False)
    print(
        f"{len(table):,} compounds; {len(cols)} model columns: "
        + ", ".join(f"{k} {v}" for k, v in cols["status"].value_counts().items())
    )
    differs = cols[cols["status"] == "version_differs"].drop_duplicates("model")
    if len(differs):
        print(
            "version differs from the atlas (left out): "
            + ", ".join(
                f"{r.model} {r.version} (atlas {r.atlas_version})"
                for r in differs.itertuples()
            )
        )

    used = cols[cols["status"] == "used"]
    values = table[used["column"]].apply(pd.to_numeric, errors="coerce")
    col_mean = values.mean(axis=0)
    col_n = values.notna().sum(axis=0)
    per_tile = (
        used.assign(mean=used["column"].map(col_mean), n=used["column"].map(col_n))
        .groupby("tile")
        .agg(
            columns=("column", "|".join),
            n_columns=("column", "size"),
            mean=("mean", "mean"),
            n_compounds=("n", "max"),
        )
        .reset_index()
    )
    per_tile = tiles[["tile", "country", "province"]].merge(per_tile, on="tile")
    per_tile.round({"mean": 4}).to_csv(
        os.path.join(output_dir, "33_tile_values.csv"), index=False
    )
    print(
        f"{len(per_tile)} of {len(tiles)} tiles get a circle; mean value range {per_tile['mean'].min():.3f}-{per_tile['mean'].max():.3f}"
    )
    outside = per_tile[(per_tile["mean"] < 0) | (per_tile["mean"] > 1)]
    if len(outside):
        print(
            f"FLAG: {len(outside)} tile means outside 0-1 (drawn in the end colours): {list(outside['tile'])}"
        )

    geo = atlas_geography(layout, tiles)
    plot = CircleMapPlot(
        geo,
        dict(zip(per_tile["tile"], per_tile["mean"])),
        f"33_circles_{args.name}",
        colors=category_colors(layout),
    )
    plot.save(output_dir)
    key = CircleKeyPlot("33_circles_key", geo)
    key.save(output_dir)
    merge_figure_cells(
        output_dir, {plot.name: list(plot.cells), key.name: list(key.cells)}
    )
    print(
        f"map: {os.path.relpath(os.path.join(output_dir, 'png', plot.name + '.png'))}"
    )


if __name__ == "__main__":
    main()

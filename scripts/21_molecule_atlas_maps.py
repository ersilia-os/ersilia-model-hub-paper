"""Step 21 — the molecule x tile matrix for the example molecules.

Takes the example molecules in ``config/atlas_molecules.csv`` (ChEMBL approved drugs found in the
reference library; see ``tools/select_atlas_molecules.py``) and, for each, looks up its value in every
endpoint column of the atlas (the columns of the tiles of step 20), then turns it into a percentile
against the whole 1.35M-compound background. The reference library is only read; molecules are matched
by their library key. Raw percentile: no direction flip, no threshold.

A tile's percentile for a molecule is a percentile of the reference library (user decision 2026-12-08): every
library compound gets the tile score, the mean of its percentiles in the tile's member columns (columns without a
value are ignored), and the molecule's tile percentile is the share of the library whose score is below its own
(ties counted half). Until 2026-12-07 it was the plain mean of the molecule's column percentiles, which is not a
library percentile (a mean of percentiles is pulled towards 0.5). The tile scores are computed from step 18's
endpoint cache; the molecule's column percentiles read from the cache are checked against the per-column table.
A tile with no value at all is left empty and listed. The per-column table is written too.

Drawn value: with ``ATLAS_DRAW_SIGMA`` = 0 (user decision 2026-12-16) the value step 22 draws is the tile's own column
percentile, and the terrain surface is the only smoothing. With sigma > 0 it is the library percentile of the
Gaussian-weighted mean of the column percentiles of the tile and its province neighbours (sigma cells; other
provinces get no weight). The tile's own percentile is always kept in ``21_tile_percentiles.csv``.

Coverage: columns in step 07's matrix are read from it; the others are read from the model's own raw
prediction file in ``data/processed/isaura_preds_ref_library`` (only the needed columns). A model
without a prediction file has no per-molecule value and its tiles are flat (none on 2026-12-05: all 686
tile columns have values; the script prints any that are missing).

Chemical space: one province per reference space (``ATLAS_CHEM_PROVINCES``), each the lattice of a
self-organizing map trained on the UMAP, t-SNE and TMAP projections (MolCompass for ChEMBL; no PCA) of one Hub
projection model; each molecule gets, per cell, the closeness rank of the cell among the province's cells (1 nearest,
0 farthest). The maps themselves are drawn in step 22.

    python 20_endpoint_atlas_layout.py && python 21_molecule_atlas_maps.py

Outputs (output/21_molecule_atlas_maps/)
    21_molecules.csv             the molecules (key, name, role, group, ...)
    21_percentiles.csv           molecule key x tile (and Chemical space cell): the drawn value (0-1), the library
                                 percentile of the local consensus of the tile's province (ATLAS_DRAW_SIGMA)
    21_tile_percentiles.csv      molecule key x tile: the tile's own library percentile (its column's)
    21_column_percentiles.csv    molecule key x endpoint column: background percentile of the column
    21_column_values.csv         molecule key x endpoint column: raw model value
    21_column_map.csv            endpoint column -> prediction-file column, and how it was matched
    21_som_cells_<model>.csv     the SOM of each Chemical space province: cell, row, col, weights, library compounds per cell
"""

import os
import sys

import numpy as np
import pandas as pd
import pyarrow.csv as pacsv

root = os.path.dirname(os.path.abspath(__file__))
sys.path.append(os.path.join(root, "..", "src"))

from atlas_som import (  # noqa: E402
    cell_counts,
    joint_frame,
    rank_closeness,
    som_quality,
    train_som,
)
from atlas_tiles import write_layout_fingerprint  # noqa: E402
from default import (  # noqa: E402
    ATLAS_CHEM_LATTICE,
    ATLAS_CHEM_MODELS,
    ATLAS_CHEM_PROVINCES,
    ATLAS_DRAW_SIGMA,
    ATLAS_MOLECULES_FILE,
    ATLAS_SOM_EPOCHS,
    ATLAS_SOM_SIGMA,
    ATLAS_SOM_TRAIN_N,
    ISAURA_ENDPOINT_CACHE_SUBDIR,
    ISAURA_PREDS_SUBDIR,
    RANDOM_SEED,
)
from eval_atlas_molecules import (  # noqa: E402
    background_percentiles,
    background_percentiles_from_csv,
    consensus_tile_percentiles,
    library_tile_percentiles,
    resolve_columns,
)
from eval_correlations import latest_version_files  # noqa: E402
from eval_projection import load_chem_blocks  # noqa: E402

config_dir = os.path.join(root, "..", "config")
atlas_dir = os.path.join(root, "..", "output", "20_endpoint_atlas_layout")
pred_dir = os.path.join(root, "..", "data", "processed", ISAURA_PREDS_SUBDIR)
cache_dir = os.path.join(root, "..", "data", "processed", ISAURA_ENDPOINT_CACHE_SUBDIR)
matrix_path = os.path.join(
    root, "..", "output", "07_score_matrices", "07_score_matrix_full.parquet"
)
output_dir = os.path.join(root, "..", "output", "21_molecule_atlas_maps")
os.makedirs(output_dir, exist_ok=True)


def chemical_space(keys):
    """Train one SOM per province of Chemical space and score every molecule in every cell.

    Each province is a reference space (``ATLAS_CHEM_PROVINCES``: natural products, the Ersilia reference
    library, the Enamine Hit Locator, ChEMBL) and its cells are the lattice (``ATLAS_CHEM_LATTICE`` squared,
    row-major) of a SOM trained on the 2D projections of that model alone (each projection centred and scaled
    to unit spread, so every projection counts equally). Step 22 draws the lattice inside the province's area. Writes ``21_som_cells_<model>.csv`` (cell, row,
    col, weights in each projection, number of library compounds whose best cell it is).

    Parameters
    ----------
    keys : sequence of str
        Library keys of the example molecules.

    Returns
    -------
    pandas.DataFrame
        Closeness rank of every cell for every molecule (1 nearest, 0 farthest), molecule x cell, columns named like the cells'
        pseudo-tiles (``chem:<model>:<i>``).
    """
    side = ATLAS_CHEM_LATTICE
    sigma = (
        max(ATLAS_SOM_SIGMA[0], 0.6 * side),
        ATLAS_SOM_SIGMA[1],
    )  # the start widens with the lattice
    lattice = np.array([(r, c) for r in range(side) for c in range(side)])
    out = []
    for province, model in ATLAS_CHEM_PROVINCES:
        names = [f"chem:{model}:{i}" for i in range(len(lattice))]
        library, blocks = load_chem_blocks(pred_dir, {model: ATLAS_CHEM_MODELS[model]})
        xy = joint_frame([library[[x, y]].to_numpy(float) for _, x, y in blocks])
        coord_cols = [c for _, x, y in blocks for c in (x, y)]
        weights = train_som(
            xy, lattice, ATLAS_SOM_EPOCHS, sigma, ATLAS_SOM_TRAIN_N, RANDOM_SEED
        )
        quality = som_quality(weights, lattice, xy, seed=RANDOM_SEED)
        counts = cell_counts(weights, xy)
        print(
            f"{province} ({model}): SOM on {len(blocks)} projections ({xy.shape[1]} numbers per compound), "
            f"{len(lattice)} cells: quantization error {quality['quantization_error']:.4f}, topographic error "
            f"{quality['topographic_error']:.3f}, empty cells {quality['empty_cells']}; compounds per cell "
            f"min {counts.min()}, median {int(np.median(counts))}, max {counts.max()}"
        )
        table = pd.DataFrame(
            {"tile": names, "row": lattice[:, 0], "col": lattice[:, 1]}
        )
        for j, c in enumerate(coord_cols):
            table["weight_" + c.replace(":", "_")] = weights[:, j].round(5)
        table["n_compounds"] = counts
        table.to_csv(os.path.join(output_dir, f"21_som_cells_{model}.csv"), index=False)
        pos = pd.Series(range(len(library)), index=library["key"])
        missing = [k for k in keys if k not in pos.index]
        if missing:
            raise SystemExit(
                f"molecules missing from the {model} projection table: {missing}"
            )
        pct = rank_closeness(weights, xy[pos.loc[list(keys)].to_numpy()])
        out.append(pd.DataFrame(pct, index=list(keys), columns=names))
    return pd.concat(out, axis=1)


def column_percentiles(keys, endpoints):
    """Value and background percentile of every molecule in every endpoint column.

    Columns in step 07's matrix come from it; the others from the model's own raw prediction file.
    """
    values, pct = background_percentiles(matrix_path, keys, endpoints)
    files = latest_version_files(pred_dir)
    todo = [e for e in endpoints if pct[e].isna().all()]
    by_model = {}
    for e in todo:
        by_model.setdefault(e.split(":")[0], []).append(e)
    no_file, matched = [], []
    for i, (model, eps) in enumerate(sorted(by_model.items()), 1):
        if model not in files:
            no_file.append(model)
            continue
        print(f"  [{i}/{len(by_model)}] {model}: {len(eps)} columns", flush=True)
        v, p = background_percentiles_from_csv(files[model][1], keys, eps)
        values[eps], pct[eps] = v, p
        header = pd.read_csv(files[model][1], nrows=0).columns
        for w, (f, how) in resolve_columns(
            header, [e.split(":", 1)[1] for e in eps]
        ).items():
            matched.append(
                {
                    "endpoint": f"{model}:{w}",
                    "file": os.path.basename(files[model][1]),
                    "file_column": f,
                    "match": how,
                }
            )
    if no_file:
        print("no prediction file for:", no_file)
    table = pd.DataFrame(matched, columns=["endpoint", "file", "file_column", "match"])
    table.to_csv(os.path.join(output_dir, "21_column_map.csv"), index=False)
    renamed = table[table["match"] != "exact"]
    print(
        f"{len(renamed)} of {len(table)} columns read from a file column with another name (21_column_map.csv)"
    )
    print(renamed["match"].value_counts().to_string())
    return values, pct


def library_rows(keys):
    """Row of each key in the reference library (the order of every prediction file and of the cache)."""
    path = latest_version_files(pred_dir)["eos11sm"][1]
    order = pacsv.read_csv(
        path, convert_options=pacsv.ConvertOptions(include_columns=["key"])
    )["key"].to_pylist()
    rows = pd.Series(range(len(order)), index=order)
    return pd.Series(rows.loc[list(keys)].to_numpy(), index=list(keys))


def main():
    # Only the header line is a comment: ``comment="#"`` would also cut every SMILES at a triple bond (C#C, C#N).
    mols = pd.read_csv(os.path.join(config_dir, ATLAS_MOLECULES_FILE), skiprows=1)
    members = pd.read_csv(os.path.join(atlas_dir, "20_tile_members.csv"))
    tiles = pd.read_csv(os.path.join(atlas_dir, "20_tiles.csv"))
    endpoints = list(members["endpoint"])
    values, pct = column_percentiles(mols["key"], endpoints)
    have = pct.notna().any(axis=0)
    print(
        f"{len(mols)} molecules; {int(have.sum())} of {len(have)} tile columns have values"
    )
    print(f"molecules with no value at all: {int((~pct.notna().any(axis=1)).sum())}")
    values.to_csv(os.path.join(output_dir, "21_column_values.csv"))
    pct.round(4).to_csv(os.path.join(output_dir, "21_column_percentiles.csv"))

    # Tile percentile: the molecule's tile score ranked among the tile scores of the whole library.
    tile_pct, cache_pct = library_tile_percentiles(
        members,
        cache_dir,
        pd.read_csv(os.path.join(cache_dir, "endpoints_all.csv")),
        library_rows(mols["key"]),
    )
    tile_pct = tile_pct.reindex(columns=list(tiles["tile"]))
    diff = (cache_pct[endpoints] - pct[endpoints]).abs()
    print(
        f"column percentiles, cache vs per-column table: max difference {np.nanmax(diff.to_numpy()):.4f}, "
        f"{int((diff > 0.01).to_numpy().sum())} molecule-column values differ by more than 0.01"
    )
    tile_of = members.set_index("endpoint")["tile"]
    mean_pct = pct[endpoints].T.groupby(tile_of.loc[endpoints].to_numpy()).mean().T
    shift = (tile_pct - mean_pct.reindex(columns=tile_pct.columns)).abs()
    print(
        f"tile percentile vs the old mean of column percentiles: median change {np.nanmedian(shift.to_numpy()):.3f}, "
        f"95th percentile {np.nanpercentile(shift.to_numpy(), 95):.3f}"
    )
    empty = tile_pct.columns[tile_pct.isna().all()]
    print(
        f"{len(empty)} of {len(tiles)} tiles have no value for any molecule (flat on the map)"
    )
    if len(empty):
        by_tile = (
            members[members["tile"].isin(empty)].groupby("tile")["endpoint"].apply(list)
        )
        for t, eps in by_tile.items():
            print("  ", t, eps[:3], "..." if len(eps) > 3 else "")

    # Drawn value: the library percentile of the local consensus of the tile's province (ATLAS_DRAW_SIGMA cells).
    tile_pct.round(4).to_csv(os.path.join(output_dir, "21_tile_percentiles.csv"))
    drawn = consensus_tile_percentiles(
        members,
        pd.read_csv(os.path.join(atlas_dir, "20_atlas_layout.csv")),
        cache_dir,
        pd.read_csv(os.path.join(cache_dir, "endpoints_all.csv")),
        cache_pct,  # read from the step 18 cache, the very numbers the library scores are built from
        ATLAS_DRAW_SIGMA,
    ).reindex(columns=list(tiles["tile"]))
    print(
        f"drawn values: local consensus over sigma {ATLAS_DRAW_SIGMA} cells; median change from the tile's own "
        f"percentile {np.nanmedian((drawn - tile_pct).abs().to_numpy()):.3f}"
    )
    chem_pct = chemical_space(mols["key"])
    mols.to_csv(os.path.join(output_dir, "21_molecules.csv"), index=False)
    drawn.join(chem_pct).round(4).to_csv(os.path.join(output_dir, "21_percentiles.csv"))
    write_layout_fingerprint(atlas_dir, output_dir)


if __name__ == "__main__":
    main()

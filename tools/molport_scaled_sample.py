"""Build the demo inputs of step 33 (circle maps) from the MolPort condensed table.

Step 33 takes a table of compounds x model columns whose values are already scaled over a larger library. This
development tool makes two such tables from the condensed MolPort table of step 25 (``tmp/molport_condensed/``):

- every model column is scaled to a mid-rank percentile over all MolPort compounds in the table (the share of
  MolPort below the value, ties counted half; missing values stay missing), the convention of the terrains;
- ``molport_random10k.csv``: 10,000 compounds drawn at random (``RANDOM_SEED``);
- ``molport_recipes.csv``: the compounds picked by the step 26 recipes (``output/26_molport_recipes/*_selection.csv``),
  joined on ``chunk`` and ``row``, each compound once, with the recipes that picked it.

Columns are read in groups across all parts, so memory stays at about 1.5 GB per group.

Usage
-----
    python tools/molport_scaled_sample.py [--n 10000] [--group 50]

Output (tmp/33_demo/)
------
    molport_random10k.csv, molport_recipes.csv   chunk, row, input, [recipes], then one column per model column
"""

import argparse
import glob
import os
import sys

import numpy as np
import pandas as pd
import pyarrow.parquet as pq

root = os.path.dirname(os.path.abspath(__file__))
sys.path.append(os.path.join(root, "..", "src"))

from default import RANDOM_SEED
from eval_atlas_molecules import _column_percentile

condensed_dir = os.path.join(root, "..", "tmp", "molport_condensed")
recipes_dir = os.path.join(root, "..", "output", "26_molport_recipes")
output_dir = os.path.join(root, "..", "tmp", "33_demo")
os.makedirs(output_dir, exist_ok=True)
KEYS = ["chunk", "row", "input"]


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("--n", type=int, default=10_000, help="Random sample size.")
    parser.add_argument("--group", type=int, default=50, help="Columns read per pass.")
    args = parser.parse_args()

    parts = sorted(glob.glob(os.path.join(condensed_dir, "part_*.parquet")))
    columns = [c for c in pq.read_schema(parts[0]).names if c not in KEYS]
    keys = pd.concat(
        [pq.read_table(p, columns=KEYS).to_pandas() for p in parts], ignore_index=True
    )
    n_total = len(keys)
    print(f"{len(parts)} parts, {n_total:,} compounds, {len(columns)} model columns")

    rng = np.random.default_rng(RANDOM_SEED)
    pick_random = np.sort(rng.choice(n_total, size=min(args.n, n_total), replace=False))

    sel = []
    for f in sorted(glob.glob(os.path.join(recipes_dir, "26_*_selection.csv"))):
        recipe = os.path.basename(f)[len("26_") : -len("_selection.csv")]
        df = pd.read_csv(f, usecols=["chunk", "row"])
        sel.append(df.assign(recipe=recipe))
    sel = pd.concat(sel).groupby(["chunk", "row"])["recipe"].agg("|".join).reset_index()
    pos = pd.Series(
        range(n_total), index=pd.MultiIndex.from_frame(keys[["chunk", "row"]])
    )
    found = sel.set_index(["chunk", "row"]).index.isin(pos.index)
    if not found.all():
        print(
            f"WARNING: {int((~found).sum())} recipe compounds not in the condensed table"
        )
    sel = sel[found]
    pick_recipes = pos.loc[list(sel.set_index(["chunk", "row"]).index)].to_numpy()
    print(
        f"random sample: {len(pick_random):,}; recipe compounds: {len(pick_recipes):,} ({sel['recipe'].str.split('|').explode().nunique()} recipes)"
    )

    out_random = keys.iloc[pick_random].reset_index(drop=True)
    out_recipes = keys.iloc[pick_recipes].reset_index(drop=True)
    out_recipes.insert(3, "recipes", sel["recipe"].to_numpy())
    scaled_random, scaled_recipes = {}, {}
    for g in range(0, len(columns), args.group):
        group = columns[g : g + args.group]
        print(f"  columns {g + 1}-{g + len(group)} of {len(columns)}", flush=True)
        block = pd.concat(
            [pq.read_table(p, columns=group).to_pandas() for p in parts],
            ignore_index=True,
        )
        for c in group:
            x = block[c].to_numpy(dtype=float)
            scaled_random[c] = _column_percentile(x, x[pick_random])[1]
            scaled_recipes[c] = _column_percentile(x, x[pick_recipes])[1]
        del block
    out_random = pd.concat([out_random, pd.DataFrame(scaled_random)], axis=1)
    out_recipes = pd.concat([out_recipes, pd.DataFrame(scaled_recipes)], axis=1)
    out_random.round(5).to_csv(
        os.path.join(output_dir, "molport_random10k.csv"), index=False
    )
    out_recipes.round(5).to_csv(
        os.path.join(output_dir, "molport_recipes.csv"), index=False
    )
    print(f"written to {os.path.relpath(output_dir)}")


if __name__ == "__main__":
    main()

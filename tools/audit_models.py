"""Audit (trial) — which models and tiers separate known therapeutic groups, tile by tile.

For every tile whose country/province implies a group of the example molecules (Gram-positive, Gram-negative,
Broad-spectrum and Antibiotic classes -> antibacterial; Mycobacteria -> antimycobacterial; Antifungal -> antifungal;
Protozoa -> antiprotozoal; Helminths -> anthelmintic): the AUROC of the tile's percentile for that group against the other
molecules. Tiles are then summarised by tier (``config/atlas_tiers.csv``: 1 = individual Ersilia / peer-reviewed pathogen
models, 2, 3 = consensus and derived) and by model. Writes ``tmp/19_trials/audit/audit_tiles.csv`` and ``audit_models.csv``.

    python tools/audit_models.py
"""

import os

import numpy as np
import pandas as pd
from scipy.stats import rankdata

root = os.path.dirname(os.path.abspath(__file__))
out17 = os.path.join(root, "..", "output", "20_endpoint_atlas_layout")
out18 = os.path.join(root, "..", "output", "21_molecule_atlas_maps")
out_dir = os.path.join(root, "..", "tmp", "19_trials", "audit")

EXPECT = {
    "Antibacterial / Antibiotic classes": "antibacterial",
    "Antibacterial / Broad-spectrum": "antibacterial",
    "Antibacterial / Gram-negative": "antibacterial",
    "Antibacterial / Gram-positive": "antibacterial",
    "Antibacterial / Mycobacteria": "antimycobacterial",
    "Antifungal / ": "antifungal",
    "Antiparasitic / Protozoa": "antiprotozoal",
    "Antiparasitic / Helminths": "anthelmintic",
}


def auroc(score, positive):
    """AUROC of ``score`` for the boolean ``positive`` (ties share the mean rank)."""
    r = rankdata(score)
    n1, n0 = positive.sum(), (~positive).sum()
    return float((r[positive].sum() - n1 * (n1 + 1) / 2) / (n1 * n0))


def main():
    mols = pd.read_csv(os.path.join(out18, "21_molecules.csv"))
    grp = mols["group"].fillna("")
    labels = {g: grp.str.contains(g).to_numpy() for g in ("antibacterial", "antimycobacterial", "antifungal", "antiprotozoal", "anthelmintic")}
    tiles = pd.read_csv(os.path.join(out17, "20_tiles.csv"))
    members = pd.read_csv(os.path.join(out17, "20_tile_members.csv"))
    pct = pd.read_csv(os.path.join(out18, "21_percentiles.csv"), index_col=0).loc[mols["key"]]
    tiles["unit"] = tiles["country"] + " / " + tiles["province"].fillna("")
    tier = members.groupby("tile")["tier"].agg(lambda s: int(s.min()))
    model = members.groupby("tile")["endpoint"].agg(lambda s: ",".join(sorted(set(e.split(":")[0] for e in s))))
    rows = []
    for _, t in tiles.iterrows():
        g = EXPECT.get(t["unit"])
        if g is None or t["tile"] not in pct.columns:
            continue
        v = pct[t["tile"]].to_numpy(float)
        ok = ~np.isnan(v)
        if ok.sum() < 150:
            continue
        rows.append({"tile": t["tile"], "unit": t["unit"], "group": g, "tier": int(tier[t["tile"]]), "model": model[t["tile"]], "n_columns": int(t["n_columns"]), "weight": t["weight"], "cells": int(t["cells"]), "auroc": auroc(v[ok], labels[g][ok])})
    d = pd.DataFrame(rows)
    d.to_csv(os.path.join(out_dir, "audit_tiles.csv"), index=False)
    print("tiles audited:", len(d), "of", len(tiles))
    print(d.groupby("tier")["auroc"].agg(["count", "median", lambda s: (s < 0.5).mean()]).round(3).rename(columns={"<lambda_0>": "share<0.5"}))
    print(d.groupby(["group", "tier"])["auroc"].agg(["count", "median"]).round(2).unstack("tier").to_string())
    m = d.groupby(["model", "group"]).agg(tiles=("tile", "size"), cells=("cells", "sum"), median_auroc=("auroc", "median"), best=("auroc", "max"), tier=("tier", "min")).reset_index()
    m.to_csv(os.path.join(out_dir, "audit_models.csv"), index=False)
    print(m.sort_values("cells", ascending=False).head(25).round(2).to_string(index=False))


if __name__ == "__main__":
    main()

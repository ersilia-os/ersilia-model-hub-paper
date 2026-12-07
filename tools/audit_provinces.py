"""Audit (trial) - are the curated provinces supported by the endpoint correlations?

Rebuilds the step-17 tiles and their tile x tile affinity (top-tail enrichment, k = 10,000) and, for every province,
reports: cells, tiles, mean affinity inside the province (area-weighted tile pairs), mean affinity to every other
province, the best-matching other province and whether it is in the same country, and the share of tiles that are
closer (mean affinity) to another province than to their own. Also per country. Writes
``tmp/19_trials/provinces/province_audit.csv``, ``province_affinity.csv`` and ``tile_fit.csv``. Nothing canonical changes.

    python tools/audit_provinces.py
"""

import os
import sys

import numpy as np
import pandas as pd

root = os.path.dirname(os.path.abspath(__file__))
sys.path.append(os.path.join(root, "..", "src"))

from atlas_tiles import build_tiles  # noqa: E402
from default import (  # noqa: E402
    ATLAS_CATEGORIES_FILE,
    ATLAS_CORRELATIONS_FILE,
    ATLAS_ENDPOINT_FACTORS_FILE,
    ATLAS_FOOTPRINT_FILE,
    ATLAS_FOOTPRINT_GAIN,
    ATLAS_PROVINCE_MERGES_FILE,
    ATLAS_MODEL_DAMPING,
    ATLAS_REDUNDANCY_AFFINITY,
    ATLAS_TIER_WEIGHTS,
    ATLAS_TIERS_FILE,
    ATLAS_TILE_CAP,
)
from eval_atlas_layout import assign_categories, load_tail_affinity  # noqa: E402

config_dir = os.path.join(root, "..", "config")
data_dir = os.path.join(root, "..", "data", "raw")
atlas_dir = os.path.join(root, "..", "output", "20_endpoint_atlas_layout")
out_dir = os.path.join(root, "..", "tmp", "19_trials", "provinces")
os.makedirs(out_dir, exist_ok=True)
TAIL_K = 10_000


def tile_affinity(apply_merges=True):
    """Tiles of step 17 and their tile x tile affinity (same call as the step).

    Returns
    -------
    tuple
        ``(tiles, members, tile_aff)`` as returned by ``build_tiles``, with cells merged in from ``20_tiles.csv``.
    """
    aff, info = load_tail_affinity(
        os.path.join(data_dir, ATLAS_CORRELATIONS_FILE), TAIL_K
    )
    cats = assign_categories(
        info, pd.read_csv(os.path.join(config_dir, ATLAS_CATEGORIES_FILE))
    )
    if apply_merges:
        merges = pd.read_csv(os.path.join(config_dir, ATLAS_PROVINCE_MERGES_FILE))
        renamed = {(r.country, r.province): r.merged_into for r in merges.itertuples()}
        cats["province"] = [
            renamed.get((c, p), p) for c, p in zip(cats["country"], cats["province"])
        ]
    tiers = pd.read_csv(os.path.join(config_dir, ATLAS_TIERS_FILE))
    factor = (
        pd.read_csv(os.path.join(config_dir, ATLAS_ENDPOINT_FACTORS_FILE))
        .set_index("endpoint")["factor"]
        .to_dict()
    )
    foot = (
        pd.read_csv(os.path.join(config_dir, ATLAS_FOOTPRINT_FILE))
        .set_index("model_id")["steps"]
        .to_dict()
    )
    tiles, members, ta = build_tiles(
        aff,
        tiers,
        cats,
        ATLAS_REDUNDANCY_AFFINITY,
        ATLAS_TIER_WEIGHTS,
        footprint=foot,
        endpoint_factor=factor,
        damping=ATLAS_MODEL_DAMPING,
        gain=ATLAS_FOOTPRINT_GAIN,
        tile_cap=ATLAS_TILE_CAP,
    )
    saved = pd.read_csv(os.path.join(atlas_dir, "20_tiles.csv"))
    tiles = tiles.merge(saved[["tile", "cells"]], on="tile", how="left")
    return tiles, members, ta


def main():
    tiles, _, ta = tile_affinity()
    tiles["province"] = tiles["province"].fillna("")
    tiles["unit"] = tiles["country"] + " / " + tiles["province"]
    a = ta.loc[tiles["tile"], tiles["tile"]].to_numpy(float)
    units = sorted(tiles["unit"].unique())
    w = tiles["cells"].to_numpy(float)
    idx = {u: np.flatnonzero(tiles["unit"] == u) for u in units}

    def mean_aff(i, j):
        """Cell-weighted mean affinity of tile pairs (i != j when the sets are equal)."""
        m = a[np.ix_(i, j)]
        ww = np.outer(w[i], w[j])
        if i is j or np.array_equal(i, j):
            np.fill_diagonal(ww, 0)
        return float((m * ww).sum() / ww.sum()) if ww.sum() else np.nan

    mat = pd.DataFrame({v: {u: mean_aff(idx[u], idx[v]) for u in units} for v in units})
    mat.to_csv(os.path.join(out_dir, "province_affinity.csv"))
    rows = []
    for u in units:
        others = mat.loc[u].drop(u)
        best = others.idxmax()
        country = u.split(" / ")[0]
        sibs = [v for v in others.index if v.split(" / ")[0] == country]
        rows.append(
            {
                "unit": u,
                "tiles": len(idx[u]),
                "cells": int(w[idx[u]].sum()),
                "within": round(mat.loc[u, u], 3),
                "between_mean": round(others.mean(), 3),
                "best_other": best,
                "best_other_aff": round(others.max(), 3),
                "same_country": best.split(" / ")[0] == country,
                "best_sibling": others[sibs].idxmax() if sibs else "",
                "best_sibling_aff": round(others[sibs].max(), 3) if sibs else np.nan,
            }
        )
    prov = pd.DataFrame(rows)
    prov["lift_vs_best"] = (prov["within"] / prov["best_other_aff"]).round(2)
    prov.to_csv(os.path.join(out_dir, "province_audit.csv"), index=False)
    fit = []
    for k, r in tiles.iterrows():
        own = idx[r["unit"]]
        own = own[own != k]
        s = {
            u: (a[k, idx[u]] * w[idx[u]]).sum() / w[idx[u]].sum()
            for u in units
            if u != r["unit"]
        }
        own_aff = (a[k, own] * w[own]).sum() / w[own].sum() if len(own) else np.nan
        bu = max(s, key=s.get)
        fit.append((r["tile"], r["unit"], int(r["cells"]), own_aff, bu, s[bu]))
    f = pd.DataFrame(
        fit,
        columns=[
            "tile",
            "unit",
            "cells",
            "own_aff",
            "best_other_unit",
            "best_other_aff",
        ],
    )
    f["misfit"] = f["best_other_aff"] > f["own_aff"]
    f.to_csv(os.path.join(out_dir, "tile_fit.csv"), index=False)
    pd.set_option("display.width", 250)
    pd.set_option("display.max_colwidth", 60)
    print(
        prov.sort_values("cells")[
            [
                "unit",
                "tiles",
                "cells",
                "within",
                "between_mean",
                "best_other",
                "best_other_aff",
                "lift_vs_best",
            ]
        ].to_string(index=False)
    )
    m = f.groupby("unit").agg(
        tiles=("tile", "size"),
        misfit=("misfit", "mean"),
        cells_misfit=("cells", lambda s: s[f.loc[s.index, "misfit"]].sum()),
    )
    print(m.sort_values("misfit", ascending=False).round(2).to_string())
    print(
        "tiles closer to another province than their own: %.0f%% of tiles, %.0f%% of cells"
        % (100 * f.misfit.mean(), 100 * f.cells[f.misfit].sum() / f.cells.sum())
    )


if __name__ == "__main__":
    main()

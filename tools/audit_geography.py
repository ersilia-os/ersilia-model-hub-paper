"""Audit (trial) - province pieces and labels on the drawn map.

Rebuilds the step-19 geography and reports, per province: area (cells), number of connected pieces on the fine raster,
size of the largest piece, and whether a name is placed (and its font size on the 180 mm sheet). Prints one table.

    python tools/audit_geography.py
"""

import os
import sys

import numpy as np
import pandas as pd
from scipy.ndimage import label

root = os.path.dirname(os.path.abspath(__file__))
sys.path.append(os.path.join(root, "..", "src"))

from atlas_geography import SHORT_NAMES, build_geography  # noqa: E402
from default import (
    ATLAS_CHEM_COUNTRY,
    ATLAS_CHEM_LATTICE,
    ATLAS_CHEM_PROVINCES,
    ATLAS_GEO_RES,
    RANDOM_SEED,
)  # noqa: E402

atlas_dir = os.path.join(root, "..", "output", "20_endpoint_atlas_layout")


def main():
    layout = pd.read_csv(os.path.join(atlas_dir, "20_atlas_layout.csv"))
    tiles = pd.read_csv(os.path.join(atlas_dir, "20_tiles.csv"))
    weights = dict(zip(tiles["tile"], tiles["weight"]))
    weights.update({t: 1.0 for t in layout["tile"] if t.startswith("chem:")})
    lattices = {
        (ATLAS_CHEM_COUNTRY, p): [f"chem:{m}:{i}" for i in range(ATLAS_CHEM_LATTICE**2)]
        for p, m in ATLAS_CHEM_PROVINCES
    }
    grid = int(layout[["row", "col"]].to_numpy().max()) + 1
    geo = build_geography(
        layout,
        (grid, grid),
        weights=weights,
        lattices=lattices,
        res=ATLAS_GEO_RES,
        seed=RANDOM_SEED,
    )
    lab, res = geo["label_province"], geo["res"]
    named = {n["text"]: n for n in geo["names"] if n["kind"] == "province"}
    ppc = 180 / 1.0 / (grid + 0.0)  # mm per cell, ignoring the margin
    rows = []
    for i, (c, p) in enumerate(geo["provinces"]):
        m = lab == i
        comp, n = label(m)
        sizes = np.bincount(comp.ravel())[1:] / res**2 if n else np.array([0.0])
        nm = named.get(SHORT_NAMES.get(p, p))
        rows.append(
            (
                c,
                p,
                round(m.sum() / res**2, 1),
                n,
                round(float(sizes.max()), 1),
                round(float(sizes.sum() - sizes.max()), 1),
                nm["length"] if nm else None,
            )
        )
    d = pd.DataFrame(
        rows,
        columns=[
            "country",
            "province",
            "area",
            "pieces",
            "largest",
            "in_fragments",
            "label_length",
        ],
    )
    pd.set_option("display.width", 220)
    print(d.sort_values("area").to_string(index=False))
    print("mm per cell about %.1f" % ppc)


if __name__ == "__main__":
    main()

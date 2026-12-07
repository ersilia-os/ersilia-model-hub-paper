"""Audit (trial) - critical look at the Chemical space provinces: domain coverage and SOM seed stability.

Per province: (1) share of the 214 example molecules whose distance to the nearest cell weight exceeds the 95th
percentile of the same distance over a library sample (out of domain: the rank value then shows relative position only);
(2) a second SOM with another seed: Spearman correlation of the molecule-by-molecule landscape-similarity matrices
(1 = same map structure). Writes ``tmp/19_trials/audit/audit_chem_critical.csv``. Nothing canonical changes.

    python tools/audit_chem_critical.py
"""

import os
import sys

import numpy as np
import pandas as pd
from scipy.spatial import cKDTree
from scipy.stats import spearmanr

root = os.path.dirname(os.path.abspath(__file__))
sys.path.append(os.path.join(root, "..", "src"))

from atlas_som import joint_frame, rank_closeness, train_som  # noqa: E402
from default import (  # noqa: E402
    ATLAS_CHEM_LATTICE,
    ATLAS_CHEM_MODELS,
    ATLAS_CHEM_PROVINCES,
    ATLAS_SOM_EPOCHS,
    ATLAS_SOM_SIGMA,
    ATLAS_SOM_TRAIN_N,
    RANDOM_SEED,
)
from eval_projection import load_chem_blocks  # noqa: E402

processed_dir = os.path.join(root, "..", "data", "processed")
atlas_dir = os.path.join(root, "..", "output", "21_molecule_atlas_maps")
audit_dir = os.path.join(root, "..", "tmp", "19_trials", "audit")
os.makedirs(audit_dir, exist_ok=True)


def main():
    side = ATLAS_CHEM_LATTICE
    sigma = (max(ATLAS_SOM_SIGMA[0], 0.6 * side), ATLAS_SOM_SIGMA[1])
    lattice = np.array([(r, c) for r in range(side) for c in range(side)])
    mols = pd.read_csv(os.path.join(atlas_dir, "21_molecules.csv"))
    rows = []
    for prov, model in ATLAS_CHEM_PROVINCES:
        library, bl = load_chem_blocks(processed_dir, {model: ATLAS_CHEM_MODELS[model]})
        lib_xy = joint_frame([library[[x, y]].to_numpy(float) for _, x, y in bl])
        cw = pd.read_csv(os.path.join(atlas_dir, f"21_som_cells_{model}.csv"))
        w = cw[[c for c in cw.columns if c.startswith("weight_")]].to_numpy(float)
        key_to_row = pd.Series(np.arange(len(library)), index=library["key"])
        sel = key_to_row.reindex(mols["key"]).to_numpy()
        ok = ~np.isnan(sel)
        mxy = lib_xy[sel[ok].astype(int)]
        tree = cKDTree(w)
        rng = np.random.default_rng(RANDOM_SEED)
        samp = lib_xy[rng.choice(len(lib_xy), 20000, replace=False)]
        dl = tree.query(samp)[0]
        dm = tree.query(mxy)[0]
        out = float((dm > np.quantile(dl, 0.95)).mean())
        # seed stability
        w2 = train_som(
            lib_xy, lattice, ATLAS_SOM_EPOCHS, sigma, ATLAS_SOM_TRAIN_N, RANDOM_SEED + 1
        )
        r1, r2 = rank_closeness(w, mxy), rank_closeness(w2, mxy)
        sim1, sim2 = np.corrcoef(r1), np.corrcoef(r2)
        iu = np.triu_indices(len(sim1), 1)
        stab = spearmanr(sim1[iu], sim2[iu])[0]
        rows.append(
            (
                prov,
                int(ok.sum()),
                round(out, 3),
                round(float(np.median(dm) / np.median(dl)), 2),
                round(float(stab), 2),
            )
        )
        print(rows[-1], flush=True)
    pd.DataFrame(
        rows,
        columns=[
            "province",
            "n_molecules",
            "share_out_of_domain",
            "median_dist_ratio",
            "seed_stability",
        ],
    ).to_csv(os.path.join(audit_dir, "audit_chem_critical.csv"), index=False)


if __name__ == "__main__":
    main()

"""Part C4 (trial) — which projections, joined, give the best ordering of the SOM cells for a molecule?

Same ground truth as ``chem_c3_vote_landscapes.py`` (mean Tanimoto of the molecule to a sample of each cell's compounds).
Landscape = minus the distance between the molecule and each cell weight, in the joined space restricted to a subset of
projections (the SOM weights are 8-D: pca, umap, tsne, tmap blocks in that order). Score = Spearman over cells (median
over molecules). Writes ``tmp/19_trials/C4_subset_scores.csv``.

    python tools/chem_c4_distance_subsets.py
"""

import hashlib
import itertools
import os
import sys

import numpy as np
import pandas as pd
from scipy.spatial import cKDTree
from scipy.stats import spearmanr

root = os.path.dirname(os.path.abspath(__file__))
sys.path.append(os.path.join(root, "..", "src"))

from atlas_som import joint_frame  # noqa: E402
from default import ATLAS_CHEM_MODELS, ATLAS_CHEM_PROVINCES, RANDOM_SEED  # noqa: E402
from eval_projection import load_chem_blocks  # noqa: E402

lib_path = os.path.join(root, "..", "data", "raw", "compound_lists", "reference_library_smiles.csv")
processed_dir = os.path.join(root, "..", "data", "processed")
atlas_dir = os.path.join(root, "..", "output", "18_molecule_atlas_maps")
cache_dir = os.path.join(root, "..", "tmp", "19_trials", "B2_cache")
out_path = os.path.join(root, "..", "tmp", "19_trials", "C4_subset_scores.csv")
POPCOUNT = np.array([bin(i).count("1") for i in range(256)], dtype=np.uint8)
PER_CELL = 150


def tanimoto(fps, q, rows):
    """Tanimoto of fingerprint row ``q`` to ``rows``."""
    inter = POPCOUNT[fps[rows] & fps[q]].sum(axis=1).astype(float)
    union = POPCOUNT[fps[rows]].sum(axis=1) + POPCOUNT[fps[q]].sum() - inter
    return inter / np.maximum(union, 1)


def main():
    rng = np.random.default_rng(RANDOM_SEED)
    fps = np.load(os.path.join(cache_dir, "library_morgan2_2048.npy"))
    lib = pd.read_csv(lib_path)
    smi_keys = lib["input"].map(lambda s: hashlib.md5(str(s).encode()).hexdigest()).to_numpy()
    pos = pd.Series(np.arange(len(smi_keys)), index=smi_keys)
    mols = pd.read_csv(os.path.join(atlas_dir, "18_molecules.csv"))
    out = []
    for province, model in ATLAS_CHEM_PROVINCES:
        library, blocks = load_chem_blocks(processed_dir, {model: ATLAS_CHEM_MODELS[model]})
        names = [b.split(":")[1] for b, _, _ in blocks]
        fp_row = pos.reindex(library["key"]).to_numpy()
        ok = ~np.isnan(fp_row)
        fp_row = np.nan_to_num(fp_row).astype(int)
        joint = joint_frame([library[[x, y]].to_numpy(float) for _, x, y in blocks])
        cw = pd.read_csv(os.path.join(atlas_dir, f"18_som_cells_{model}.csv"))
        w = cw[[c for c in cw.columns if c.startswith("weight_")]].to_numpy(float)
        cell = cKDTree(w).query(joint)[1]
        cell[~ok] = -1
        members = [np.flatnonzero(cell == c) for c in range(len(w))]
        subsets = [tuple(names)] if len(names) == 1 else [
            s for r in range(1, len(names) + 1) for s in itertools.combinations(names, r)
        ]
        kidx = pd.Series(np.arange(len(library)), index=library["key"])
        for m, key in enumerate(mols["key"]):
            if key not in kidx.index or not ok[kidx[key]]:
                continue
            i = kidx[key]
            truth = np.array(
                [
                    tanimoto(fps, fp_row[i], fp_row[rng.choice(mem, min(PER_CELL, len(mem)), replace=False)]).mean()
                    if len(mem)
                    else np.nan
                    for mem in members
                ]
            )
            good = ~np.isnan(truth)
            for s in subsets:
                cols = [2 * names.index(n) + a for n in s for a in (0, 1)]
                d = np.sqrt(((w[:, cols] - joint[i, cols]) ** 2).sum(axis=1))
                out.append({"province": province, "molecule": mols["name"][m], "subset": "+".join(s), "spearman": spearmanr(-d[good], truth[good])[0]})
        print(province, flush=True)
    table = pd.DataFrame(out)
    table.to_csv(out_path, index=False)
    print(table.groupby(["province", "subset"])["spearman"].median().round(3).to_string())


if __name__ == "__main__":
    main()

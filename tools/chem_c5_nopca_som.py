"""Part C5 (trial) — SOMs trained without PCA (UMAP + t-SNE + TMAP; MolCompass for ChEMBL), scored against chemistry.

Same ground truth as ``chem_c3_vote_landscapes.py``. For each province and lattice size: train the SOM on the joined
non-PCA projections, then score the landscape ``-distance(molecule, cell weight)`` (Spearman over cells vs the true
cell chemistry, median over molecules), plus same-cell coherence and empty cells. Also scores the current 8x8 SOM
(with PCA) on the same molecules for reference. Writes ``tmp/19_trials/C5_som/C5_quality.csv`` and weights (npz).

    python tools/chem_c5_nopca_som.py [--lattices 8 12]
"""

import argparse
import hashlib
import os
import sys

import numpy as np
import pandas as pd
from scipy.spatial import cKDTree
from scipy.stats import spearmanr

root = os.path.dirname(os.path.abspath(__file__))
sys.path.append(os.path.join(root, "..", "src"))

from atlas_som import joint_frame, som_quality, train_som  # noqa: E402
from default import ATLAS_CHEM_MODELS, ATLAS_CHEM_PROVINCES, ATLAS_SOM_EPOCHS, ATLAS_SOM_TRAIN_N, RANDOM_SEED  # noqa: E402
from eval_projection import load_chem_blocks  # noqa: E402

lib_path = os.path.join(root, "..", "data", "raw", "compound_lists", "reference_library_smiles.csv")
processed_dir = os.path.join(root, "..", "data", "processed")
atlas_dir = os.path.join(root, "..", "output", "21_molecule_atlas_maps")
cache_dir = os.path.join(root, "..", "tmp", "19_trials", "B2_cache")
out_dir = os.path.join(root, "..", "tmp", "19_trials", "C5_som")
os.makedirs(out_dir, exist_ok=True)
POPCOUNT = np.array([bin(i).count("1") for i in range(256)], dtype=np.uint8)
PER_CELL = 150

parser = argparse.ArgumentParser()
parser.add_argument("--lattices", nargs="*", type=int, default=[8, 12])
args = parser.parse_args()


def tanimoto(fps, q, rows):
    """Tanimoto of fingerprint row ``q`` to ``rows``."""
    inter = POPCOUNT[fps[rows] & fps[q]].sum(axis=1).astype(float)
    union = POPCOUNT[fps[rows]].sum(axis=1) + POPCOUNT[fps[q]].sum() - inter
    return inter / np.maximum(union, 1)


def score(fps, fp_row, ok, joint, w, key_rows, rng):
    """Median Spearman of -distance vs true cell chemistry over the molecules, and same-cell coherence."""
    cell = cKDTree(w).query(joint)[1]
    cell[~ok] = -1
    members = [np.flatnonzero(cell == c) for c in range(len(w))]
    rhos = []
    for i in key_rows:
        truth = np.array(
            [
                tanimoto(fps, fp_row[i], fp_row[rng.choice(mem, min(PER_CELL, len(mem)), replace=False)]).mean()
                if len(mem)
                else np.nan
                for mem in members
            ]
        )
        good = ~np.isnan(truth)
        d = np.sqrt(((w - joint[i]) ** 2).sum(axis=1))
        rhos.append(spearmanr(-d[good], truth[good])[0])
    return float(np.median(rhos)), int(sum(len(m) == 0 for m in members))


def main():
    fps = np.load(os.path.join(cache_dir, "library_morgan2_2048.npy"))
    lib = pd.read_csv(lib_path)
    smi_keys = lib["input"].map(lambda s: hashlib.md5(str(s).encode()).hexdigest()).to_numpy()
    pos = pd.Series(np.arange(len(smi_keys)), index=smi_keys)
    mols = pd.read_csv(os.path.join(atlas_dir, "21_molecules.csv"))
    rows = []
    for province, model in ATLAS_CHEM_PROVINCES:
        library, blocks = load_chem_blocks(processed_dir, {model: ATLAS_CHEM_MODELS[model]})
        fp_row = pos.reindex(library["key"]).to_numpy()
        ok = ~np.isnan(fp_row)
        fp_row = np.nan_to_num(fp_row).astype(int)
        kidx = pd.Series(np.arange(len(library)), index=library["key"])
        key_rows = [kidx[k] for k in mols["key"] if k in kidx.index and ok[kidx[k]]]
        keep = [(b, x, y) for b, x, y in blocks if not b.endswith(":pca")]
        z6 = joint_frame([library[[x, y]].to_numpy(float) for _, x, y in keep])
        for side in args.lattices:
            lattice = np.array([(r, c) for r in range(side) for c in range(side)])
            sigma = (max(3.0, 0.6 * side), 1.0)
            w = train_som(z6, lattice, ATLAS_SOM_EPOCHS, sigma, ATLAS_SOM_TRAIN_N, RANDOM_SEED)
            q = som_quality(w, lattice, z6, seed=RANDOM_SEED)
            rho, empty = score(fps, fp_row, ok, z6, w, key_rows, np.random.default_rng(RANDOM_SEED))
            rows.append({"province": province, "som": f"no-PCA {side}x{side}", "spearman": rho, "empty_cells": empty, "topographic_error": q["topographic_error"], "quantization_error": q["quantization_error"]})
            np.savez_compressed(os.path.join(out_dir, f"C5_{model}_{side}.npz"), weights=w, lattice=lattice)
            print(rows[-1], flush=True)
        # reference: the current 8x8 SOM, scored on all 8 dimensions
        cw = pd.read_csv(os.path.join(atlas_dir, f"21_som_cells_{model}.csv"))
        w0 = cw[[c for c in cw.columns if c.startswith("weight_")]].to_numpy(float)
        z8 = joint_frame([library[[x, y]].to_numpy(float) for _, x, y in blocks])
        rho, empty = score(fps, fp_row, ok, z8, w0, key_rows, np.random.default_rng(RANDOM_SEED))
        rows.append({"province": province, "som": "current 8x8 (with PCA)", "spearman": rho, "empty_cells": empty})
        print(rows[-1], flush=True)
    table = pd.DataFrame(rows)
    table.to_csv(os.path.join(out_dir, "C5_quality.csv"), index=False)
    print(table.round(3).to_string(index=False))


if __name__ == "__main__":
    main()

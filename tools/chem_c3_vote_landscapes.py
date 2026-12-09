"""Part C3 (trial) — can 2D projections alone reproduce a molecule's chemical landscape over the SOM cells?

Ground truth (used only for scoring, never to build a map): per molecule and cell, the mean Morgan Tanimoto between the
molecule and a seeded sample of the cell's library compounds. Candidate landscapes use 2D projections only:
``v0`` the stored percentile (distance in the joined 8-D space); ``vote:<projection>`` the K nearest library compounds
in one projection, their cells, lift vs the library share (alpha pseudo-neighbours); ``mix`` the mean of the shares of
several projections' votes. Score = Spearman correlation across cells with the ground truth (median over molecules),
and the ground-truth value of the landscape's best cell relative to the best possible.
Writes ``tmp/19_trials/C3_vote_scores.csv``. Nothing canonical changes.

    python tools/chem_c3_vote_landscapes.py
"""

import hashlib
import os
import sys

import numpy as np
import pandas as pd
from scipy.spatial import cKDTree
from scipy.stats import spearmanr

root = os.path.dirname(os.path.abspath(__file__))
sys.path.append(os.path.join(root, "..", "src"))

from atlas_som import joint_frame, standard_frame  # noqa: E402
from default import ATLAS_CHEM_MODELS, ATLAS_CHEM_PROVINCES, RANDOM_SEED  # noqa: E402
from eval_projection import load_chem_blocks  # noqa: E402

lib_path = os.path.join(root, "..", "data", "raw", "compound_lists", "reference_library_smiles.csv")
processed_dir = os.path.join(root, "..", "data", "processed")
atlas_dir = os.path.join(root, "..", "output", "21_molecule_atlas_maps")
cache_dir = os.path.join(root, "..", "tmp", "19_trials", "B2_cache")
out_path = os.path.join(root, "..", "tmp", "19_trials", "C3_vote_scores.csv")
POPCOUNT = np.array([bin(i).count("1") for i in range(256)], dtype=np.uint8)
K, ALPHA, PER_CELL = 200, 5.0, 150


def tanimoto(fps, q, rows):
    """Tanimoto of fingerprint row ``q`` to ``rows``."""
    inter = POPCOUNT[fps[rows] & fps[q]].sum(axis=1).astype(float)
    union = POPCOUNT[fps[rows]].sum(axis=1) + POPCOUNT[fps[q]].sum() - inter
    return inter / np.maximum(union, 1)


def vote(cell_of, nn, lib_share, n_cells):
    """Share of the neighbours per cell with ``ALPHA`` pseudo-neighbours at the library share."""
    c = cell_of[nn]
    c = c[c >= 0]
    return (np.bincount(c, minlength=n_cells) + ALPHA * lib_share) / (len(c) + ALPHA)


def main():
    rng = np.random.default_rng(RANDOM_SEED)
    fps = np.load(os.path.join(cache_dir, "library_morgan2_2048.npy"))
    lib = pd.read_csv(lib_path)
    smi_keys = lib["input"].map(lambda s: hashlib.md5(str(s).encode()).hexdigest()).to_numpy()
    pos = pd.Series(np.arange(len(smi_keys)), index=smi_keys)
    mols = pd.read_csv(os.path.join(atlas_dir, "21_molecules.csv"))
    pct = pd.read_csv(os.path.join(atlas_dir, "21_percentiles.csv"), index_col=0).loc[mols["key"]]
    out = []
    for province, model in ATLAS_CHEM_PROVINCES:
        library, blocks = load_chem_blocks(processed_dir, {model: ATLAS_CHEM_MODELS[model]})
        fp_row = pos.reindex(library["key"]).to_numpy()
        ok = ~np.isnan(fp_row)
        fp_row = np.nan_to_num(fp_row).astype(int)
        joint = joint_frame([library[[x, y]].to_numpy(float) for _, x, y in blocks])
        cw = pd.read_csv(os.path.join(atlas_dir, f"21_som_cells_{model}.csv"))
        w = cw[[c for c in cw.columns if c.startswith("weight_")]].to_numpy(float)
        n_cells = len(w)
        cell = cKDTree(w).query(joint)[1]
        cell[~ok] = -1
        lib_share = np.bincount(cell[cell >= 0], minlength=n_cells) / (cell >= 0).sum()
        members = [np.flatnonzero(cell == c) for c in range(n_cells)]
        trees = {
            b.split(":")[1]: (cKDTree(z := standard_frame(library[[x, y]].to_numpy(float))), z)
            for b, x, y in blocks
            if not b.endswith("pca")
        }
        pcols = [f"chem:{model}:{i}" for i in range(n_cells)]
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
            cands = {"v0": pct.loc[key, pcols].to_numpy(float)}
            shares = {}
            for name, (tree, z) in trees.items():
                nn = tree.query(z[i], k=K + 1)[1]
                nn = nn[nn != i][:K]
                shares[name] = vote(cell, nn, lib_share, n_cells)
                cands[f"vote:{name}"] = shares[name] / np.maximum(lib_share, 1e-9)
            nonpca = [n for n in shares if n != "pca"]
            cands["mix"] = np.mean([shares[n] for n in nonpca], axis=0) / np.maximum(lib_share, 1e-9)
            good = ~np.isnan(truth)
            best_truth = np.nanmax(truth)
            for name, v in cands.items():
                rho = spearmanr(v[good], truth[good])[0]
                out.append(
                    {
                        "province": province,
                        "molecule": mols["name"][m],
                        "landscape": name,
                        "spearman": rho,
                        "best_cell_truth_ratio": truth[int(np.nanargmax(np.where(good, v, -np.inf)))] / best_truth,
                    }
                )
        print(province, flush=True)
    table = pd.DataFrame(out)
    table.to_csv(out_path, index=False)
    print(table.groupby(["province", "landscape"])[["spearman", "best_cell_truth_ratio"]].median().round(3).to_string())


if __name__ == "__main__":
    main()

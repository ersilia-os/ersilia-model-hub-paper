"""Part C2 (trial) — SOM on the one informative 2D projection of each province instead of all four joined.

C1 showed PCA, UMAP and t-SNE neighbours of a molecule are no more similar to it than random compounds, while TMAP
(lazychemvis) and MolCompass neighbours are. Here each province's SOM is trained on that single projection (TMAP for the
three lazychemvis spaces, MolCompass for ChEMBL) at several lattice sizes, and compared with the current joint SOM on
chemistry coherence (mean Tanimoto of same-cell pairs minus random pairs), empty cells and SOM quality.
Writes ``tmp/19_trials/C2_som/C2_quality.csv`` and per-province weights/cells (npz). Nothing canonical changes.

    python tools/chem_c2_single_projection_som.py [--lattices 8 12 16]
"""

import argparse
import hashlib
import os
import sys

import numpy as np
import pandas as pd
from scipy.spatial import cKDTree

root = os.path.dirname(os.path.abspath(__file__))
sys.path.append(os.path.join(root, "..", "src"))

from atlas_som import som_quality, standard_frame, train_som  # noqa: E402
from default import ATLAS_CHEM_MODELS, ATLAS_CHEM_PROVINCES, ATLAS_SOM_EPOCHS, ATLAS_SOM_TRAIN_N, RANDOM_SEED  # noqa: E402
from eval_projection import load_chem_blocks  # noqa: E402

lib_path = os.path.join(root, "..", "data", "raw", "compound_lists", "reference_library_smiles.csv")
processed_dir = os.path.join(root, "..", "data", "processed")
cache_dir = os.path.join(root, "..", "tmp", "19_trials", "B2_cache")
out_dir = os.path.join(root, "..", "tmp", "19_trials", "C2_som")
os.makedirs(out_dir, exist_ok=True)
POPCOUNT = np.array([bin(i).count("1") for i in range(256)], dtype=np.uint8)
BLOCK = {"eos26a4": "tmap", "eos1klk": "tmap", "eos45di": "tmap", "eos19dk": "molcompass"}

parser = argparse.ArgumentParser()
parser.add_argument("--lattices", nargs="*", type=int, default=[8, 12, 16])
args = parser.parse_args()


def coherence(fps, cell_of, n_pairs=50_000, seed=0):
    """Mean Tanimoto of random same-cell pairs and of random pairs overall."""
    rng = np.random.default_rng(seed)
    order = np.argsort(cell_of, kind="stable")
    cells = cell_of[order]
    start = np.r_[0, np.flatnonzero(np.diff(cells)) + 1]
    size = np.diff(np.r_[start, len(cells)])
    keep = size >= 2
    pick = rng.choice(np.flatnonzero(keep), n_pairs, p=size[keep] / size[keep].sum())
    a = order[start[pick] + (rng.random(n_pairs) * size[pick]).astype(int)]
    b = order[start[pick] + (rng.random(n_pairs) * size[pick]).astype(int)]
    ok = a != b
    a, b = a[ok], b[ok]
    c, d = rng.integers(0, len(fps), n_pairs), rng.integers(0, len(fps), n_pairs)

    def tani(i, j):
        inter = POPCOUNT[fps[i] & fps[j]].sum(axis=1).astype(float)
        union = POPCOUNT[fps[i]].sum(axis=1) + POPCOUNT[fps[j]].sum(axis=1) - inter
        return float((inter / np.maximum(union, 1)).mean())

    return tani(a, b), tani(c, d)


def main():
    fps = np.load(os.path.join(cache_dir, "library_morgan2_2048.npy"))
    lib = pd.read_csv(lib_path)
    keys = lib["input"].map(lambda s: hashlib.md5(str(s).encode()).hexdigest()).to_numpy()
    pos = pd.Series(np.arange(len(keys)), index=keys)
    rows = []
    for province, model in ATLAS_CHEM_PROVINCES:
        spec = {model: {**ATLAS_CHEM_MODELS[model], "blocks": {BLOCK[model]: ATLAS_CHEM_MODELS[model]["blocks"][BLOCK[model]]}}}
        library, blocks = load_chem_blocks(processed_dir, spec)
        _, x, y = blocks[0]
        z = standard_frame(library[[x, y]].to_numpy(float))
        fp_row = pos.reindex(library["key"]).to_numpy()
        ok = ~np.isnan(fp_row)
        fp = fps[fp_row[ok].astype(int)]
        for side in args.lattices:
            lattice = np.array([(r, c) for r in range(side) for c in range(side)])
            sigma = (max(3.0, 0.6 * side), 1.0)
            w = train_som(z, lattice, ATLAS_SOM_EPOCHS, sigma, ATLAS_SOM_TRAIN_N, RANDOM_SEED)
            q = som_quality(w, lattice, z, seed=RANDOM_SEED)
            best = cKDTree(w).query(z)[1]
            same, rand = coherence(fp, best[ok])
            counts = np.bincount(best, minlength=len(w))
            rows.append(
                {
                    "province": province,
                    "projection": BLOCK[model],
                    "lattice": side,
                    "coherence": same - rand,
                    "same_cell_tanimoto": same,
                    "empty_cells": int((counts == 0).sum()),
                    "cell_min": int(counts.min()),
                    "cell_max": int(counts.max()),
                    "topographic_error": q["topographic_error"],
                    "quantization_error": q["quantization_error"],
                }
            )
            np.savez_compressed(os.path.join(out_dir, f"C2_{model}_{side}.npz"), weights=w, lattice=lattice)
            print(rows[-1], flush=True)
    table = pd.DataFrame(rows)
    table.to_csv(os.path.join(out_dir, "C2_quality.csv"), index=False)
    print(table.round(3).to_string(index=False))


if __name__ == "__main__":
    main()

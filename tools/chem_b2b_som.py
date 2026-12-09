"""Part B2b (trial) — a SOM trained on chemistry instead of on 2D projections, and how coherent its cells are.

Current provinces: a SOM on the 2D projections of one reference space (step 18). Here: the Morgan fingerprints of
the 1.355 M library (cached by ``chem_b2_neighbours.py``) reduced to ``N_PC`` principal components, then the same
batch SOM (``src/atlas_som.train_som``) on several lattice sizes. The measure of how much chemistry a cell carries is

    coherence = mean Tanimoto of random compound pairs that share a cell, minus that of random pairs overall,

computed for the current SOMs (from their stored weights) and for the new ones. Also reported: quantization and
topographic error, empty cells and the spread of compounds per cell.

Writes ``tmp/19_trials/B2b_som/B2b_quality.csv`` and the weights/cell assignments (npz). Nothing canonical changes.

    python tools/chem_b2b_som.py [--lattices 8 16 24]
"""

import argparse
import os
import sys

import numpy as np
import pandas as pd
from scipy.spatial import cKDTree

root = os.path.dirname(os.path.abspath(__file__))
sys.path.append(os.path.join(root, "..", "src"))

from atlas_som import joint_frame, som_quality, train_som  # noqa: E402
from default import ATLAS_CHEM_MODELS, ATLAS_CHEM_PROVINCES, ATLAS_SOM_EPOCHS, ATLAS_SOM_TRAIN_N, RANDOM_SEED  # noqa: E402
from eval_projection import load_chem_blocks  # noqa: E402

lib_path = os.path.join(root, "..", "data", "raw", "compound_lists", "reference_library_smiles.csv")
processed_dir = os.path.join(root, "..", "data", "processed")
atlas_dir = os.path.join(root, "..", "output", "21_molecule_atlas_maps")
cache_dir = os.path.join(root, "..", "tmp", "19_trials", "B2_cache")
out_dir = os.path.join(root, "..", "tmp", "19_trials", "B2b_som")
os.makedirs(out_dir, exist_ok=True)

N_PC = 50  # principal components of the fingerprint bits (trial value)
POPCOUNT = np.array([bin(i).count("1") for i in range(256)], dtype=np.uint8)

parser = argparse.ArgumentParser()
parser.add_argument("--lattices", nargs="*", type=int, default=[8, 16, 24])
args = parser.parse_args()


def pca_scores(fps, n_pc, seed):
    """Principal-component scores of the unpacked fingerprint bits (covariance eigenvectors of a seeded sample)."""
    rng = np.random.default_rng(seed)
    sample = np.unpackbits(fps[rng.choice(len(fps), 100_000, replace=False)], axis=1).astype(np.float32)
    mean = sample.mean(axis=0)
    cov = np.cov(sample - mean, rowvar=False)
    vals, vecs = np.linalg.eigh(cov)
    comps = vecs[:, ::-1][:, :n_pc].astype(np.float32)
    print(f"{n_pc} components keep {vals[::-1][:n_pc].sum() / vals.sum():.1%} of the variance")
    out = np.empty((len(fps), n_pc), dtype=np.float32)
    for a in range(0, len(fps), 100_000):
        out[a : a + 100_000] = (np.unpackbits(fps[a : a + 100_000], axis=1).astype(np.float32) - mean) @ comps
    return out / out.std()


def coherence(fps, cell_of, n_pairs=50_000, seed=0):
    """Mean Tanimoto of random same-cell pairs and of random pairs overall (both ``n_pairs``)."""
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
    c = rng.integers(0, len(fps), n_pairs)
    d = rng.integers(0, len(fps), n_pairs)

    def tani(i, j):
        inter = POPCOUNT[fps[i] & fps[j]].sum(axis=1).astype(float)
        union = POPCOUNT[fps[i]].sum(axis=1) + POPCOUNT[fps[j]].sum(axis=1) - inter
        return float((inter / np.maximum(union, 1)).mean())

    return tani(a, b), tani(c, d)


def main():
    fps = np.load(os.path.join(cache_dir, "library_morgan2_2048.npy"))
    lib = pd.read_csv(lib_path)
    keys = lib["input"].map(lambda s: __import__("hashlib").md5(str(s).encode()).hexdigest()).to_numpy()
    rows = []

    # Current provinces: cells of the stored SOMs, in the SMILES-file order.
    for province, model in ATLAS_CHEM_PROVINCES:
        library, blocks = load_chem_blocks(processed_dir, {model: ATLAS_CHEM_MODELS[model]})
        xy = joint_frame([library[[x, y]].to_numpy(float) for _, x, y in blocks])
        cells = pd.read_csv(os.path.join(atlas_dir, f"21_som_cells_{model}.csv"))
        w = cells[[c for c in cells.columns if c.startswith("weight_")]].to_numpy(float)
        best = pd.Series(cKDTree(w).query(xy)[1], index=library["key"]).reindex(keys).to_numpy()
        ok = ~np.isnan(best)
        same, rand = coherence(fps[ok], best[ok].astype(int))
        counts = np.bincount(best[ok].astype(int), minlength=len(w))
        rows.append(
            {
                "map": f"current {province}",
                "cells": len(w),
                "same_cell_tanimoto": same,
                "random_tanimoto": rand,
                "coherence": same - rand,
                "empty_cells": int((counts == 0).sum()),
                "cell_min": int(counts.min()),
                "cell_max": int(counts.max()),
            }
        )
        print(rows[-1], flush=True)

    # New SOMs on fingerprint principal components.
    z = pca_scores(fps, N_PC, RANDOM_SEED)
    for side in args.lattices:
        lattice = np.array([(r, c) for r in range(side) for c in range(side)])
        sigma = (max(3.0, 0.6 * side), 1.0)
        w = train_som(z, lattice, ATLAS_SOM_EPOCHS, sigma, ATLAS_SOM_TRAIN_N, RANDOM_SEED)
        q = som_quality(w, lattice, z, seed=RANDOM_SEED)
        best = cKDTree(w).query(z)[1]
        same, rand = coherence(fps, best)
        counts = np.bincount(best, minlength=len(w))
        rows.append(
            {
                "map": f"fingerprint SOM {side}x{side}",
                "cells": len(w),
                "same_cell_tanimoto": same,
                "random_tanimoto": rand,
                "coherence": same - rand,
                "empty_cells": int((counts == 0).sum()),
                "cell_min": int(counts.min()),
                "cell_max": int(counts.max()),
                "topographic_error": q["topographic_error"],
                "quantization_error": q["quantization_error"],
            }
        )
        np.savez_compressed(os.path.join(out_dir, f"B2b_som_{side}.npz"), weights=w, lattice=lattice, best=best.astype(np.int32))
        print(rows[-1], flush=True)
    table = pd.DataFrame(rows)
    table.to_csv(os.path.join(out_dir, "B2b_quality.csv"), index=False)
    print(table.round(3).to_string(index=False))


if __name__ == "__main__":
    main()

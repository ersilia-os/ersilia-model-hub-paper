"""Part C (trial) — export the Chemical space values of every example molecule for the insights artifact.

Per molecule and per cell (4 provinces x 64 cells of the current SOMs, plus the 256 cells of the fingerprint SOM
of ``chem_b2b_som.py``): the current percentile (step 18) and the neighbour-lift value for K = 50, 200, 1000
(``chem_b2_neighbours.py`` definition, from the cache of ``chem_b2c_cache.py``), as bytes 0-255 in one base64 block
per variant. Writes ``tmp/19_trials/artifact/partC.json``. Nothing canonical changes.

    python tools/export_chem_insights.py
"""

import base64
import hashlib
import json
import os
import sys

import numpy as np
import pandas as pd
from scipy.spatial import cKDTree

root = os.path.dirname(os.path.abspath(__file__))
sys.path.append(os.path.join(root, "..", "src"))

from atlas_som import joint_frame  # noqa: E402
from default import ATLAS_CHEM_MODELS, ATLAS_CHEM_PROVINCES  # noqa: E402
from eval_projection import load_chem_blocks  # noqa: E402

lib_path = os.path.join(root, "..", "data", "raw", "compound_lists", "reference_library_smiles.csv")
processed_dir = os.path.join(root, "..", "data", "processed")
atlas_dir = os.path.join(root, "..", "output", "21_molecule_atlas_maps")
cache_dir = os.path.join(root, "..", "tmp", "19_trials", "B2_cache")
som_dir = os.path.join(root, "..", "tmp", "19_trials", "B2b_som")
out_path = os.path.join(root, "..", "tmp", "19_trials", "artifact", "partC.json")
KS = (50, 200, 1000)
ALPHAS = (0, 5)  # pseudo-neighbours for shrinkage (trial values; see chem_b2e_stability.py)


def b64(a):
    """Bytes of a uint8 array, base64."""
    return base64.b64encode(np.ascontiguousarray(a, dtype=np.uint8).tobytes()).decode()


def lift_values(cell_of, idx, n_cells, k, alpha=0.0, start=0):
    """Neighbour-lift value lift / (1 + lift) per molecule and cell for neighbours ``start`` to ``k``.

    ``alpha`` pseudo-neighbours drawn from the library's own cell shares shrink the lift of rare cells towards 1
    (0 = the plain share).

    Parameters
    ----------
    cell_of : numpy.ndarray
        Cell of every library compound (NaN if unknown).
    idx : numpy.ndarray
        ``(molecules, K)`` library rows of the neighbours, nearest first.
    n_cells : int
        Number of cells of the map.
    k, start : int
        Neighbours ``start`` to ``k`` (exclusive) are used.
    alpha : float
        Pseudo-neighbours for shrinkage.

    Returns
    -------
    numpy.ndarray
        ``(molecules, n_cells)`` values in (0, 1); 0.5 means neighbours are spread like the library.
    """
    ok = ~np.isnan(cell_of)
    lib = np.bincount(cell_of[ok].astype(int), minlength=n_cells) / ok.sum()
    out = np.zeros((len(idx), n_cells))
    for j in range(len(idx)):
        c = cell_of[idx[j, start:k]]
        c = c[~np.isnan(c)].astype(int)
        count = np.bincount(c, minlength=n_cells)
        share = (count + alpha * lib) / (max(len(c), 1) + alpha)
        lift = share / np.maximum(lib, 1e-9)
        out[j] = lift / (1 + lift)
    return out


def cell_assignments():
    """Cell of every library compound (SMILES-file order, NaN if unknown) for the four provinces and the fingerprint SOM.

    Returns
    -------
    tuple
        ``(cells, fp_best)``: list of ``(cell_of, n_cells)`` per province, and the 16 x 16 fingerprint-SOM cells.
    """
    lib = pd.read_csv(lib_path)
    keys = lib["input"].map(lambda s: hashlib.md5(str(s).encode()).hexdigest()).to_numpy()
    cells = []
    for _, model in ATLAS_CHEM_PROVINCES:
        library, bl = load_chem_blocks(processed_dir, {model: ATLAS_CHEM_MODELS[model]})
        xy = joint_frame([library[[x, y]].to_numpy(float) for _, x, y in bl])
        cw = pd.read_csv(os.path.join(atlas_dir, f"21_som_cells_{model}.csv"))
        w = cw[[c for c in cw.columns if c.startswith("weight_")]].to_numpy(float)
        best = pd.Series(cKDTree(w).query(xy)[1], index=library["key"]).reindex(keys).to_numpy()
        cells.append((best.astype(float), 64))
    fp_best = np.load(os.path.join(som_dir, "B2b_som_16.npz"))["best"].astype(float)
    return cells, fp_best


def main():
    mols = pd.read_csv(os.path.join(atlas_dir, "21_molecules.csv"))
    nb = np.load(os.path.join(cache_dir, "neighbours_k1000.npz"), allow_pickle=True)
    assert list(nb["keys"]) == list(mols["key"])
    idx, sim = nb["idx"], nb["sim"].astype(float)
    pct = pd.read_csv(os.path.join(atlas_dir, "21_percentiles.csv"), index_col=0).loc[mols["key"]]
    prov_names = [p for p, _ in ATLAS_CHEM_PROVINCES]
    cols = [f"chem:{m}:{i}" for _, m in ATLAS_CHEM_PROVINCES for i in range(64)]
    blocks = {"v0": pct[cols].to_numpy()}
    cells, fp_best = cell_assignments()
    for k in KS:
        for a in ALPHAS:
            blocks[f"k{k}a{a}"] = np.hstack([lift_values(c, idx, n, k, a) for c, n in cells])
            blocks[f"fp{k}a{a}"] = lift_values(fp_best, idx, 256, k, a)
    data = {
        "names": [n.title() for n in mols["name"]],
        "chembl": list(mols["chembl_id"]),
        "groups": [str(g) for g in mols["group"]],
        "provinces": prov_names,
        "nn_sim_max": [round(float(s[0]), 2) for s in sim],
        "nn_sim_k200": [round(float(s[199]), 2) for s in sim],
        "blocks": {k: b64(np.round(np.clip(v, 0, 1) * 255)) for k, v in blocks.items()},
        "block_width": {k: int(v.shape[1]) for k, v in blocks.items()},
    }
    with open(out_path, "w") as f:
        json.dump(data, f, separators=(",", ":"))
    print("wrote", out_path, os.path.getsize(out_path) // 1024, "KB;", {k: v.shape for k, v in blocks.items()})


if __name__ == "__main__":
    main()

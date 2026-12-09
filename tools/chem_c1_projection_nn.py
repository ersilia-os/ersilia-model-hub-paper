"""Part C1 (trial) — are the 2D projections informative about chemistry, and does the SOM lose it?

For every example molecule and province: the K nearest library compounds *in the 2D projection(s)* (each projection
alone, and the four joined as the SOM sees them), and the molecule's own SOM-cell members. Reported: the mean Morgan
Tanimoto of those compounds to the molecule (random library pairs: ~0.114; fingerprint neighbours: the ceiling).
Writes ``tmp/19_trials/C1_projection_nn.csv``. Nothing canonical changes.

    python tools/chem_c1_projection_nn.py [--k 200]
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

from atlas_som import joint_frame, standard_frame  # noqa: E402
from default import ATLAS_CHEM_MODELS, ATLAS_CHEM_PROVINCES, RANDOM_SEED  # noqa: E402
from eval_projection import load_chem_blocks  # noqa: E402

lib_path = os.path.join(root, "..", "data", "raw", "compound_lists", "reference_library_smiles.csv")
processed_dir = os.path.join(root, "..", "data", "processed")
atlas_dir = os.path.join(root, "..", "output", "21_molecule_atlas_maps")
cache_dir = os.path.join(root, "..", "tmp", "19_trials", "B2_cache")
out_path = os.path.join(root, "..", "tmp", "19_trials", "C1_projection_nn.csv")
POPCOUNT = np.array([bin(i).count("1") for i in range(256)], dtype=np.uint8)

parser = argparse.ArgumentParser()
parser.add_argument("--k", type=int, default=200)
args = parser.parse_args()


def tanimoto(fps, q, rows):
    """Tanimoto of fingerprint row ``q`` to the rows ``rows``."""
    inter = POPCOUNT[fps[rows] & fps[q]].sum(axis=1).astype(float)
    union = POPCOUNT[fps[rows]].sum(axis=1) + POPCOUNT[fps[q]].sum() - inter
    return inter / np.maximum(union, 1)


def main():
    rng = np.random.default_rng(RANDOM_SEED)
    fps = np.load(os.path.join(cache_dir, "library_morgan2_2048.npy"))
    lib = pd.read_csv(lib_path)
    smi_keys = lib["input"].map(lambda s: hashlib.md5(str(s).encode()).hexdigest()).to_numpy()
    pos = pd.Series(np.arange(len(smi_keys)), index=smi_keys)
    mols = pd.read_csv(os.path.join(atlas_dir, "21_molecules.csv"))
    nb = np.load(os.path.join(cache_dir, "neighbours_k1000.npz"), allow_pickle=True)
    fp_ceiling = nb["sim"].astype(float)[:, : args.k].mean(axis=1)
    rows = []
    for province, model in ATLAS_CHEM_PROVINCES:
        library, blocks = load_chem_blocks(processed_dir, {model: ATLAS_CHEM_MODELS[model]})
        fp_row = pos.reindex(library["key"]).to_numpy()  # SMILES-file row of each library row
        ok = ~np.isnan(fp_row)
        fp_row = fp_row.astype(int)
        spaces = {b: standard_frame(library[[x, y]].to_numpy(float)) for b, x, y in blocks}
        if len(blocks) > 1:
            spaces["joint"] = joint_frame([library[[x, y]].to_numpy(float) for _, x, y in blocks])
        trees = {b: cKDTree(v) for b, v in spaces.items()}
        cw = pd.read_csv(os.path.join(atlas_dir, f"21_som_cells_{model}.csv"))
        w = cw[[c for c in cw.columns if c.startswith("weight_")]].to_numpy(float)
        joint_key = "joint" if "joint" in spaces else next(iter(spaces))
        cell = cKDTree(w).query(spaces[joint_key])[1]
        kidx = pd.Series(np.arange(len(library)), index=library["key"])
        for m, key in enumerate(mols["key"]):
            if key not in kidx.index or not ok[kidx[key]]:
                continue
            i = kidx[key]
            q = fp_row[i]
            rec = {"province": province, "molecule": mols["name"][m], "fingerprint_nn": fp_ceiling[m]}
            for b, tree in trees.items():
                d, nn = tree.query(spaces[b][i], k=args.k + 1)
                nn = nn[nn != i][: args.k]
                nn = nn[ok[nn]]
                rec[f"nn_{b}"] = tanimoto(fps, q, fp_row[nn]).mean()
                rec[f"dist_{b}"] = float(d[1:].mean())
            members = np.flatnonzero((cell == cell[i]) & ok)
            members = members[members != i]
            pick = rng.choice(members, min(args.k, len(members)), replace=False)
            rec["same_cell"] = tanimoto(fps, q, fp_row[pick]).mean()
            rec["cell_size"] = len(members)
            rows.append(rec)
        print(province, flush=True)
    table = pd.DataFrame(rows)
    table.to_csv(out_path, index=False)
    print(table.drop(columns="molecule").groupby("province").median().round(3).T.to_string())


if __name__ == "__main__":
    main()

"""Part B2c (trial) — cache the 1,000 nearest library neighbours (Morgan r2, 2048 bits, Tanimoto) of every example molecule.

Prefixes of the sorted lists give any smaller K (50, 200, ...), so every neighbour-based Chemical space variant can be
derived from this one file without searching again. Written to ``tmp/19_trials/B2_cache/neighbours_k1000.npz`` with the
molecule keys, the library row of each neighbour and its similarity. Nothing canonical changes.

    python tools/chem_b2c_cache.py
"""

import hashlib
import os
import sys

import numpy as np
import pandas as pd

root = os.path.dirname(os.path.abspath(__file__))
sys.path.append(root)
sys.argv = sys.argv[:1]  # chem_b2_neighbours parses the command line at import

import chem_b2_neighbours as b2  # noqa: E402

K_MAX = 1000


def main():
    mols = pd.read_csv(os.path.join(b2.atlas_dir, "21_molecules.csv"))
    lib = pd.read_csv(b2.lib_path)
    keys = lib["input"].map(lambda s: hashlib.md5(str(s).encode()).hexdigest()).to_numpy()
    row = pd.Series(np.arange(len(keys)), index=keys)
    fps = b2.library_fingerprints()
    counts = b2.POPCOUNT[fps].sum(axis=1).astype(np.int32)
    idx_all = np.zeros((len(mols), K_MAX), dtype=np.int32)
    sim_all = np.zeros((len(mols), K_MAX), dtype=np.float16)
    for j, k in enumerate(mols["key"]):
        i = int(row[k])
        idx, sim = b2.top_neighbours(fps, counts, fps[i], K_MAX + 1)
        keep = idx != i
        idx_all[j], sim_all[j] = idx[keep][:K_MAX], sim[keep][:K_MAX]
        if j % 20 == 0:
            print(j, flush=True)
    np.savez_compressed(
        os.path.join(b2.cache_dir, "neighbours_k1000.npz"), keys=mols["key"].to_numpy(), idx=idx_all, sim=sim_all
    )
    print("done", idx_all.shape)


if __name__ == "__main__":
    main()

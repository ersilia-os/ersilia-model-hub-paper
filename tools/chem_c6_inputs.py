"""Part C6 (trial) — step-19 inputs with the no-PCA 8x8 SOM and two cell-value transforms of its distance field.

``rank``: closeness rank of the cell among the province's 64 cells (1 = nearest cell, 0 = farthest).
``minmax``: (d_max - d) / (d_max - d_min) over the province's cells.
Both are per molecule and province, so the terrain always has relief; neither uses fingerprints. Writes
``tmp/19_trials/C6_terrain/inputs_<variant>/`` (a copy of the stored step-18/19 inputs with the chem columns replaced).

    python tools/chem_c6_inputs.py
"""

import os
import shutil
import sys

import numpy as np
import pandas as pd
from scipy.stats import rankdata

root = os.path.dirname(os.path.abspath(__file__))
sys.path.append(os.path.join(root, "..", "src"))

from atlas_som import joint_frame  # noqa: E402
from default import ATLAS_CHEM_MODELS, ATLAS_CHEM_PROVINCES  # noqa: E402
from eval_projection import load_chem_blocks  # noqa: E402

processed_dir = os.path.join(root, "..", "data", "processed")
atlas_dir = os.path.join(root, "..", "output", "18_molecule_atlas_maps")
base = os.path.join(root, "..", "tmp", "19_trials", "B3_terrain", "inputs_clip")
som_dir = os.path.join(root, "..", "tmp", "19_trials", "C5_som")
out = os.path.join(root, "..", "tmp", "19_trials", "C6_terrain")


def main():
    mols = pd.read_csv(os.path.join(atlas_dir, "18_molecules.csv"))
    pct = pd.read_csv(os.path.join(base, "18_percentiles.csv"), index_col=0)
    variants = {"rank": pct.copy(), "minmax": pct.copy()}
    for _, model in ATLAS_CHEM_PROVINCES:
        library, blocks = load_chem_blocks(processed_dir, {model: ATLAS_CHEM_MODELS[model]})
        keep = [(b, x, y) for b, x, y in blocks if not b.endswith(":pca")]
        z = pd.DataFrame(joint_frame([library[[x, y]].to_numpy(float) for _, x, y in keep]), index=library["key"])
        w = np.load(os.path.join(som_dir, f"C5_{model}_8.npz"))["weights"]
        cols = [f"chem:{model}:{i}" for i in range(len(w))]
        for key in mols["key"]:
            d = np.sqrt(((w - z.loc[key].to_numpy()) ** 2).sum(axis=1))
            variants["rank"].loc[key, cols] = 1 - (rankdata(d) - 1) / (len(d) - 1)
            variants["minmax"].loc[key, cols] = (d.max() - d) / (d.max() - d.min())
    for name, df in variants.items():
        folder = os.path.join(out, f"inputs_{name}")
        shutil.copytree(base, folder, dirs_exist_ok=True)
        df.to_csv(os.path.join(folder, "18_percentiles.csv"))
        print("wrote", folder)


if __name__ == "__main__":
    main()

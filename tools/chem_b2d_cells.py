"""Part B2d (trial) — annotate the cells of the fingerprint SOM (16 x 16, ``chem_b2b_som.py``) with readable chemistry.

For each cell: number of library compounds, the medoid of a seeded sample of its members (the compound with the highest
mean Tanimoto to the others, drawn as an SVG), the mean pairwise Tanimoto of the sample (coherence) and mean molecular
weight and Crippen logP of the sample. Writes ``tmp/19_trials/B2b_som/B2d_cells_16.json``. Nothing canonical changes.

    python tools/chem_b2d_cells.py
"""

import json
import os

import numpy as np
import pandas as pd
from rdkit import Chem, RDLogger
from rdkit.Chem import Crippen, Descriptors
from rdkit.Chem.Draw import rdMolDraw2D

root = os.path.dirname(os.path.abspath(__file__))
cache_dir = os.path.join(root, "..", "tmp", "19_trials", "B2_cache")
som_dir = os.path.join(root, "..", "tmp", "19_trials", "B2b_som")
lib_path = os.path.join(root, "..", "data", "raw", "compound_lists", "reference_library_smiles.csv")
RANDOM_SEED = 42
SAMPLE = 300  # members sampled per cell
POPCOUNT = np.array([bin(i).count("1") for i in range(256)], dtype=np.uint8)


def pairwise_tanimoto(fp):
    """Square Tanimoto matrix of packed fingerprints."""
    n = len(fp)
    inter = np.zeros((n, n))
    for i in range(n):
        inter[i] = POPCOUNT[fp & fp[i]].sum(axis=1)
    pop = POPCOUNT[fp].sum(axis=1)
    return inter / np.maximum(pop[:, None] + pop[None, :] - inter, 1)


def svg(smiles):
    """Small SVG of one molecule."""
    m = Chem.MolFromSmiles(smiles)
    d = rdMolDraw2D.MolDraw2DSVG(150, 110)
    d.drawOptions().clearBackground = False
    d.DrawMolecule(m)
    d.FinishDrawing()
    return d.GetDrawingText().split("?>", 1)[-1].strip()


def main():
    RDLogger.DisableLog("rdApp.*")
    fps = np.load(os.path.join(cache_dir, "library_morgan2_2048.npy"))
    smi = pd.read_csv(lib_path)["input"].astype(str).to_numpy()
    best = np.load(os.path.join(som_dir, "B2b_som_16.npz"))["best"]
    rng = np.random.default_rng(RANDOM_SEED)
    out = []
    for c in range(256):
        members = np.flatnonzero(best == c)
        pick = rng.choice(members, min(SAMPLE, len(members)), replace=False)
        t = pairwise_tanimoto(fps[pick])
        np.fill_diagonal(t, np.nan)
        med = int(np.nanmean(t, axis=1).argmax())
        mols = [Chem.MolFromSmiles(s) for s in smi[pick]]
        mols = [m for m in mols if m is not None]
        out.append(
            {
                "n": int(len(members)),
                "coh": round(float(np.nanmean(t)), 3),
                "mw": round(float(np.mean([Descriptors.MolWt(m) for m in mols])), 1),
                "logp": round(float(np.mean([Crippen.MolLogP(m) for m in mols])), 2),
                "smi": smi[pick[med]],
                "svg": svg(smi[pick[med]]),
            }
        )
        if c % 32 == 0:
            print(c, flush=True)
    with open(os.path.join(som_dir, "B2d_cells_16.json"), "w") as f:
        json.dump(out, f, separators=(",", ":"))
    print("done", len(out))


if __name__ == "__main__":
    main()

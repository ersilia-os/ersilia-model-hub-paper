"""Part B2a (trial) — a chemistry-based value per Chemical space cell: where a molecule's chemical neighbours live.

The four Chemical space provinces keep their SOMs (step 18). What changes is the value of a cell for a molecule.
Instead of the distance of the molecule's own 2D position to the cell (one hill, flat when the molecule is outside the
reference space), the value comes from the molecule's ``K`` nearest neighbours in fingerprint space among the 1.355 M
library compounds (Morgan radius 2, 2048 bits, Tanimoto): each neighbour sits in some cell of the province's SOM, and

    lift  = (share of the neighbours in the cell) / (share of the library in the cell)
    value = lift / (1 + lift)        (0.5 = neighbours spread like the library, 1 = only there, 0 = none there)

Neighbours of one molecule can fall in several separate cells, so a province shows several hills, each a region
of that reference space where the molecule's analogues are; it is never flat. ``K`` is a trial constant.

Caches the packed fingerprints in ``tmp/19_trials/B2_cache`` (about 350 MB). Writes tables and lattice figures to
``tmp/19_trials/B2_neighbours/``. Nothing canonical changes.

    python tools/chem_b2_neighbours.py [--k 200]
"""

import argparse
import os
import sys
from multiprocessing import Pool

import numpy as np
import pandas as pd
import stylia
from rdkit import Chem, RDLogger
from rdkit.Chem import rdFingerprintGenerator
from scipy.spatial import cKDTree

root = os.path.dirname(os.path.abspath(__file__))
sys.path.append(os.path.join(root, "..", "src"))

from atlas_som import joint_frame  # noqa: E402
from default import ATLAS_CHEM_LATTICE, ATLAS_CHEM_MODELS, ATLAS_CHEM_PROVINCES, RANDOM_SEED  # noqa: E402
from eval_projection import load_chem_blocks  # noqa: E402

# Format: print | Style: article (paper figure) - change with stylia.set_format() / stylia.set_style()
stylia.set_format("print")
stylia.set_style("article")

lib_path = os.path.join(root, "..", "data", "raw", "compound_lists", "reference_library_smiles.csv")
processed_dir = os.path.join(root, "..", "data", "processed")
atlas_dir = os.path.join(root, "..", "output", "18_molecule_atlas_maps")
cache_dir = os.path.join(root, "..", "tmp", "19_trials", "B2_cache")
out_dir = os.path.join(root, "..", "tmp", "19_trials", "B2_neighbours")
os.makedirs(cache_dir, exist_ok=True)
os.makedirs(out_dir, exist_ok=True)

NAMES = ["MILTEFOSINE", "CIPROFLOXACIN", "ALBENDAZOLE", "FLUCONAZOLE", "RIFAMYCIN", "ARTESUNATE"]
SIDE = ATLAS_CHEM_LATTICE
NBITS = 2048
POPCOUNT = np.array([bin(i).count("1") for i in range(256)], dtype=np.uint8)

parser = argparse.ArgumentParser()
parser.add_argument("--k", type=int, default=200, help="Neighbours per molecule (trial value).")
parser.add_argument("--all", action="store_true", help="All example molecules (no figure); writes the chem columns for step 19.")
args = parser.parse_args()


def _fp_chunk(smiles):
    """Packed Morgan fingerprints (radius 2, 2048 bits) of a list of SMILES; unparsable ones are all zero."""
    RDLogger.DisableLog("rdApp.*")
    gen = rdFingerprintGenerator.GetMorganGenerator(radius=2, fpSize=NBITS)
    out = np.zeros((len(smiles), NBITS // 8), dtype=np.uint8)
    for i, s in enumerate(smiles):
        m = Chem.MolFromSmiles(s)
        if m is not None:
            out[i] = np.packbits(gen.GetFingerprintAsNumPy(m).astype(np.uint8))
    return out


def library_fingerprints():
    """Packed fingerprints of the reference library, in the order of the SMILES file (cached)."""
    path = os.path.join(cache_dir, "library_morgan2_2048.npy")
    if os.path.exists(path):
        return np.load(path)
    smi = pd.read_csv(lib_path)["input"].astype(str).tolist()
    chunks = [smi[i : i + 5000] for i in range(0, len(smi), 5000)]
    with Pool(max(os.cpu_count() - 2, 1)) as pool:
        fps = np.vstack(pool.map(_fp_chunk, chunks))
    np.save(path, fps)
    return fps


def top_neighbours(fps, counts, query, k):
    """Indices and Tanimoto similarities of the ``k`` nearest library compounds to one packed fingerprint."""
    inter = np.empty(len(fps), dtype=np.int32)
    step = 200_000
    for a in range(0, len(fps), step):
        inter[a : a + step] = POPCOUNT[fps[a : a + step] & query].sum(axis=1)
    nq = int(POPCOUNT[query].sum())
    sim = inter / np.maximum(counts + nq - inter, 1)
    idx = np.argpartition(-sim, k + 1)[: k + 1]
    idx = idx[np.argsort(-sim[idx], kind="stable")]
    return idx, sim[idx]


def draw_lattice(ax, values, cm):
    """One lattice as coloured squares."""
    rgb = np.asarray(cm.transform(values.ravel()))[:, :3].reshape(SIDE, SIDE, 3)
    ax.imshow(rgb, interpolation="nearest")
    ax.set_xticks([])
    ax.set_yticks([])
    stylia.label(ax, xlabel="", ylabel="")


def main():
    allm = pd.read_csv(os.path.join(atlas_dir, "18_molecules.csv"))
    mols = allm.set_index("key", drop=False) if args.all else allm.set_index("name").loc[NAMES]
    labels = list(mols["key"]) if args.all else NAMES
    lib = pd.read_csv(lib_path)
    keys = lib["input"].map(lambda s: __import__("hashlib").md5(str(s).encode()).hexdigest())
    fps = library_fingerprints()
    counts = POPCOUNT[fps].sum(axis=1).astype(np.int32)
    print(f"{len(fps)} fingerprints; empty (unparsable) {int((counts == 0).sum())}")
    row = pd.Series(np.arange(len(keys)), index=keys.to_numpy())
    nn = {}
    for n in labels:
        i = int(row[n if args.all else mols.loc[n, "key"]])
        idx, sim = top_neighbours(fps, counts, fps[i], args.k)
        idx, sim = idx[idx != i][: args.k], sim[idx != i][: args.k]
        nn[n] = (idx, sim)
        if not args.all:
            print(f"{n}: neighbours Tanimoto max {sim.max():.2f}, median {np.median(sim):.2f}, min {sim.min():.2f}")
    if args.all:
        print(f"neighbours found for {len(nn)} molecules")

    tables, rows = {}, []
    for province, model in ATLAS_CHEM_PROVINCES:
        library, blocks = load_chem_blocks(processed_dir, {model: ATLAS_CHEM_MODELS[model]})
        xy = joint_frame([library[[x, y]].to_numpy(float) for _, x, y in blocks])
        cells = pd.read_csv(os.path.join(atlas_dir, f"18_som_cells_{model}.csv"))
        weights = cells[[c for c in cells.columns if c.startswith("weight_")]].to_numpy(float)
        best_by_key = pd.Series(cKDTree(weights).query(xy)[1], index=library["key"])
        cell_of = best_by_key.reindex(keys.to_numpy()).to_numpy()  # per library row (SMILES-file order)
        ok = ~np.isnan(cell_of)
        share_lib = np.bincount(cell_of[ok].astype(int), minlength=SIDE * SIDE) / ok.sum()
        vals = np.zeros((len(labels), SIDE * SIDE))
        for j, n in enumerate(labels):
            c = cell_of[nn[n][0]]
            c = c[~np.isnan(c)].astype(int)
            share = np.bincount(c, minlength=SIDE * SIDE) / max(len(c), 1)
            lift = share / np.maximum(share_lib, 1e-9)
            vals[j] = lift / (1 + lift)
            p = share[share > 0]
            rows.append(
                {
                    "province": province,
                    "molecule": n,
                    "cells_with_neighbours": int((share > 0).sum()),
                    "entropy_bits": float(-(p * np.log2(p)).sum()),
                    "top_cell_share": float(share.max()),
                    "cells_value_above_0.5": int((vals[j] > 0.5).sum()),
                    "value_min": float(vals[j].min()),
                    "value_max": float(vals[j].max()),
                }
            )
        tables[province] = (vals, model)
        print(f"{province}: done")
    if args.all:
        cols = pd.concat(
            [pd.DataFrame(v, index=labels, columns=[f"chem:{m}:{i}" for i in range(SIDE * SIDE)]) for v, m in tables.values()], axis=1
        )
        cols.index.name = "key"
        cols.to_csv(os.path.join(out_dir, f"B2a_chem_columns_k{args.k}.csv"))
        print("wrote", cols.shape)
        return
    tables = {p: v for p, (v, _) in tables.items()}
    summary = pd.DataFrame(rows)
    summary.to_csv(os.path.join(out_dir, f"B2a_summary_k{args.k}.csv"), index=False)
    print(summary.round(3).to_string(index=False))

    fig, axs = stylia.create_figure(len(NAMES), len(ATLAS_CHEM_PROVINCES))
    cm = stylia.FadingColormap("plum")
    cm.fit(np.array([0.0, 1.0]))
    for j in range(len(NAMES)):
        for province, _ in ATLAS_CHEM_PROVINCES:
            draw_lattice(axs.next(), tables[province][j], cm)
    stylia.save_figure(os.path.join(out_dir, f"B2a_lattices_k{args.k}.png"))
    pd.concat({p: pd.DataFrame(v, index=NAMES) for p, v in tables.items()}, axis=1).to_csv(
        os.path.join(out_dir, f"B2a_values_k{args.k}.csv")
    )
    print("seed", RANDOM_SEED, "(deterministic: no sampling)")


if __name__ == "__main__":
    main()

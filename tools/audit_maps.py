"""Audit (trial) — do the atlas maps of the example molecules agree with what is known about them?

Ground truth is knowledge outside the maps: the therapeutic group of each molecule (``config/atlas_molecules.csv`` via
``21_molecules.csv``), its ATC class and whether it was withdrawn or carries a black-box warning. Checks (all written to
``tmp/19_trials/audit/``):

1. ``audit_group_vs_province.csv``  AUROC of each therapeutic group (one vs the other molecules) against the province score
   (mean percentile of the province's tiles), the expected pattern being a strong diagonal.
2. ``audit_chem_knn.csv``  how well the Chemical space landscape (the 4 x 64 cell values of a molecule) finds molecules of the
   same group and of the same ATC class (leave-one-out nearest neighbours by correlation of landscapes), for the new
   maps, the previous maps (``tmp/19_trials/baseline_outputs``) and a Morgan-fingerprint reference.
3. ``audit_top_tiles.csv``  for named molecules, the tiles with the highest percentiles and their provinces.

    python tools/audit_maps.py
"""

import os
import sys

import numpy as np
import pandas as pd
from rdkit import Chem, DataStructs
from rdkit.Chem import rdFingerprintGenerator
from scipy.stats import rankdata

root = os.path.dirname(os.path.abspath(__file__))
sys.path.append(os.path.join(root, "..", "src"))

new_dir = os.path.join(root, "..", "output")
old_dir = os.path.join(root, "..", "tmp", "19_trials", "baseline_outputs")
out_dir = os.path.join(root, "..", "tmp", "19_trials", "audit")
os.makedirs(out_dir, exist_ok=True)


def auroc(score, positive):
    """AUROC of ``score`` for the boolean ``positive`` (ties share the mean rank)."""
    r = rankdata(score)
    n1, n0 = positive.sum(), (~positive).sum()
    return float((r[positive].sum() - n1 * (n1 + 1) / 2) / (n1 * n0))


def landscapes(path, kind):
    """Molecule x (4 x 64 cells) matrix of Chemical space values from ``21_percentiles.csv``."""
    p = pd.read_csv(path, index_col=0)
    return p[[c for c in p.columns if c.startswith("chem:")]]


def loo_nn(sim, labels, min_size=2):
    """Leave-one-out nearest-neighbour agreement of ``labels`` and the share of molecules that have a same-label partner."""
    sim = sim.copy()
    np.fill_diagonal(sim, -np.inf)
    nn = sim.argmax(axis=1)
    lab = np.asarray(labels, dtype=object)
    counts = pd.Series(lab).value_counts()
    ok = np.array([isinstance(v, str) and counts[v] >= min_size for v in lab])
    hit = np.array([lab[i] == lab[nn[i]] for i in range(len(lab))])
    return float(hit[ok].mean()), int(ok.sum())


def main():
    mols = pd.read_csv(os.path.join(new_dir, "21_molecule_atlas_maps", "21_molecules.csv"))
    # 21_molecules.csv from before the comment fix has SMILES cut at '#': take them from the config file instead.
    cfg = pd.read_csv(os.path.join(root, "..", "config", "atlas_molecules.csv"), skiprows=1).set_index("key")
    mols["smiles"] = mols["key"].map(cfg["smiles"])
    keys = list(mols["key"])
    tiles = pd.read_csv(os.path.join(new_dir, "20_endpoint_atlas_layout", "20_tiles.csv"))
    pct = pd.read_csv(os.path.join(new_dir, "21_molecule_atlas_maps", "21_percentiles.csv"), index_col=0).loc[keys]
    pct = pct[[c for c in pct.columns if c.startswith("tile")]]
    tiles["unit"] = tiles["country"] + " / " + tiles["province"].fillna("")
    groups = {
        "antibacterial": mols["group"].fillna("").str.contains("antibacterial"),
        "antimycobacterial": mols["group"].fillna("").str.contains("antimycobacterial"),
        "antifungal": mols["group"].fillna("").str.contains("antifungal"),
        "antiprotozoal": mols["group"].fillna("").str.contains("antiprotozoal"),
        "anthelmintic": mols["group"].fillna("").str.contains("anthelmintic"),
        "withdrawn / black box": mols["role"].eq("withdrawn-or-black-box"),
        "other approved (not anti-infective)": mols["role"].eq("other-approved"),
    }
    rows = []
    for unit, g in tiles.groupby("unit"):
        score = (pct[g["tile"]] * g["weight"].to_numpy()).sum(axis=1) / g["weight"].sum()
        for name, pos in groups.items():
            rows.append({"unit": unit, "country": g["country"].iloc[0], "group": name, "n_group": int(pos.sum()), "n_tiles": len(g), "auroc": auroc(score.to_numpy(), pos.to_numpy())})
    gp = pd.DataFrame(rows)
    gp.to_csv(os.path.join(out_dir, "audit_group_vs_province.csv"), index=False)

    # Chemical space: nearest neighbours by correlation of landscapes.
    atc = mols["atc"].fillna("").str.split(";").str[0].str[:5].where(lambda s: s.str.len() == 5)
    grp = mols["group"].fillna("")
    out = []
    for name, d in (("new (no-PCA SOM, rank)", new_dir), ("previous (4 projections, percentile)", old_dir)):
        x = landscapes(os.path.join(d, "21_molecule_atlas_maps", "21_percentiles.csv"), name).loc[keys].to_numpy(float)
        x = np.nan_to_num(x - np.nanmean(x, axis=1, keepdims=True))
        x /= np.linalg.norm(x, axis=1, keepdims=True) + 1e-12
        sim = x @ x.T
        a, na = loo_nn(sim, grp)
        b, nb = loo_nn(sim, atc)
        out.append({"map": name, "same_group_nn": a, "n_group": na, "same_atc4_nn": b, "n_atc4": nb})
    fp = rdFingerprintGenerator.GetMorganGenerator(radius=2, fpSize=2048)
    fps = [fp.GetFingerprint(Chem.MolFromSmiles(s)) for s in mols["smiles"]]
    sim = np.array([DataStructs.BulkTanimotoSimilarity(f, fps) for f in fps])
    a, na = loo_nn(sim, grp)
    b, nb = loo_nn(sim, atc)
    out.append({"map": "Morgan fingerprint (reference, not a map)", "same_group_nn": a, "n_group": na, "same_atc4_nn": b, "n_atc4": nb})
    rng = np.random.default_rng(0)
    base = []
    for lab in (grp, atc):
        v = [loo_nn(rng.random((len(lab), len(lab))), lab.sample(frac=1, random_state=s).to_numpy())[0] for s in range(200)]
        base.append(float(np.mean(v)))
    out.append({"map": "random landscapes (chance)", "same_group_nn": base[0], "n_group": na, "same_atc4_nn": base[1], "n_atc4": nb})
    ck = pd.DataFrame(out)
    ck.to_csv(os.path.join(out_dir, "audit_chem_knn.csv"), index=False)
    print(ck.round(3).to_string(index=False))

    # Top tiles for named molecules.
    cols = pd.read_csv(os.path.join(new_dir, "20_endpoint_atlas_layout", "20_tile_members.csv"))
    rows = []
    for name in ("RIFAMYCIN", "CIPROFLOXACIN", "ARTESUNATE", "MILTEFOSINE", "ALBENDAZOLE", "FLUCONAZOLE", "AZTREONAM", "PRAZIQUANTEL"):
        i = mols.index[mols["name"] == name]
        if len(i) == 0:
            continue
        s = pct.iloc[i[0]].sort_values(ascending=False).head(12)
        for t, v in s.items():
            tr = tiles[tiles["tile"] == t].iloc[0]
            rows.append({"molecule": name, "tile": t, "percentile": v, "unit": tr["unit"], "models": ", ".join(sorted(set(cols.loc[cols["tile"] == t, "endpoint"].str.split(":").str[0]))[:4])})
    pd.DataFrame(rows).to_csv(os.path.join(out_dir, "audit_top_tiles.csv"), index=False)

    d = gp.pivot(index="unit", columns="group", values="auroc")
    pd.set_option("display.width", 250)
    print(d.round(2).to_string())


if __name__ == "__main__":
    main()

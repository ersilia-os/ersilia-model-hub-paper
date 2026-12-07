"""Audit (trial) — do molecules of one chemical class land in the same Chemical space cells?

Classes are ATC level 4 (first five characters of the first ATC code) with at least four example molecules (e.g. J01D
cephalosporins, J01M quinolones, J01E sulfonamides, D01A topical antifungals). For each province and class: the share of
members whose best cell (the highest value of the 64) is the class's most common one, and the mean correlation of the
members' 64-cell landscapes within the class versus between classes. New maps vs the previous ones
(``tmp/19_trials/baseline_outputs``). Also writes the best cell of every molecule for the audit page.
Writes ``tmp/19_trials/audit/audit_chem_classes.csv`` and ``audit_best_cells.csv``.

    python tools/audit_chem_classes.py
"""

import os
import sys

import numpy as np
import pandas as pd

root = os.path.dirname(os.path.abspath(__file__))
sys.path.append(os.path.join(root, "..", "src"))

from default import ATLAS_CHEM_PROVINCES  # noqa: E402

new_dir = os.path.join(root, "..", "output")
old_dir = os.path.join(root, "..", "tmp", "19_trials", "baseline_outputs")
out_dir = os.path.join(root, "..", "tmp", "19_trials", "audit")

ATC4_NAMES = {
    "J01C": "penicillins",
    "J01D": "cephalosporins and carbapenems",
    "J01M": "quinolones",
    "J01E": "sulfonamides and trimethoprim",
    "J01A": "tetracyclines",
    "D01A": "topical antifungals",
    "J02A": "systemic antifungals",
    "P01B": "antimalarials",
    "P02C": "benzimidazole anthelmintics",
    "A07A": "intestinal anti-infectives",
}


def main():
    mols = pd.read_csv(os.path.join(new_dir, "21_molecule_atlas_maps", "21_molecules.csv"))
    first = mols["atc"].fillna("").str.split(";").str[0]
    mols["atc4"] = first.str[:4].where(first.str.len() >= 4)
    classes = [c for c, n in mols["atc4"].value_counts().items() if n >= 4]
    rows, best_rows = [], []
    for label, d in (("new", new_dir), ("previous", old_dir)):
        p = pd.read_csv(os.path.join(d, "21_molecule_atlas_maps", "21_percentiles.csv"), index_col=0).loc[mols["key"]]
        for province, model in ATLAS_CHEM_PROVINCES:
            x = p[[f"chem:{model}:{i}" for i in range(64)]].to_numpy(float)
            best = x.argmax(axis=1)
            xc = x - x.mean(axis=1, keepdims=True)
            xc /= np.linalg.norm(xc, axis=1, keepdims=True) + 1e-12
            corr = xc @ xc.T
            for i, name in enumerate(mols["name"]):
                best_rows.append({"map": label, "province": province, "molecule": name, "atc4": mols["atc4"][i], "group": mols["group"][i], "best_cell": int(best[i])})
            for c in classes:
                idx = np.flatnonzero((mols["atc4"] == c).to_numpy())
                other = np.flatnonzero((mols["atc4"] != c).to_numpy())
                mode = np.bincount(best[idx], minlength=64).max()
                within = corr[np.ix_(idx, idx)][np.triu_indices(len(idx), 1)].mean()
                between = corr[np.ix_(idx, other)].mean()
                rows.append({"map": label, "province": province, "atc4": c, "class": ATC4_NAMES.get(c, ""), "n": len(idx), "modal_cell_share": mode / len(idx), "within_corr": within, "between_corr": between})
    out = pd.DataFrame(rows)
    out.to_csv(os.path.join(out_dir, "audit_chem_classes.csv"), index=False)
    pd.DataFrame(best_rows).to_csv(os.path.join(out_dir, "audit_best_cells.csv"), index=False)
    s = out.groupby(["map", "atc4", "class", "n"])[["modal_cell_share", "within_corr", "between_corr"]].mean().round(2)
    print(s.unstack("map").to_string())


if __name__ == "__main__":
    main()

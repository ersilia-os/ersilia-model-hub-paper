"""Audit (trial) — textbook facts the maps should reproduce, checked province by province.

Facts used (general pharmacology, not taken from the atlas): antibiotics whose activity is mainly against Gram-positive
bacteria and ones mainly against Gram-negative bacteria; where the antimycobacterial, antiprotozoal, anthelmintic and
antifungal drugs of the example set should rank in their own province; and sulfonamides (weak in vitro potency).
Writes ``tmp/19_trials/audit/audit_spectrum.csv`` (Gram-negative minus Gram-positive score per antibacterial) and
``audit_ranks.csv`` (rank of each expected drug among the 214 molecules in its province).

    python tools/audit_spectrum.py
"""

import os

import numpy as np
import pandas as pd
from scipy.stats import rankdata

root = os.path.dirname(os.path.abspath(__file__))
new_dir = os.path.join(root, "..", "output")
out_dir = os.path.join(root, "..", "tmp", "19_trials", "audit")

GRAM_POS = ["METHICILLIN", "NAFCILLIN", "CLOXACILLIN", "DICLOXACILLIN", "PENICILLIN G", "PENICILLIN V", "LINEZOLID", "TEDIZOLID", "CLINDAMYCIN", "LINCOMYCIN", "FUSIDIC ACID"]
GRAM_NEG = ["AZTREONAM", "CEFTAZIDIME", "CEFEPIME", "CEFIXIME", "CEFTIBUTEN", "CEFPODOXIME", "PIPERACILLIN", "AZLOCILLIN", "MEZLOCILLIN", "TICARCILLIN", "CARBENICILLIN INDANYL", "AMDINOCILLIN", "NALIDIXIC ACID", "CINOXACIN", "CEFTIZOXIME", "CEFOTAXIME"]


def main():
    mols = pd.read_csv(os.path.join(new_dir, "21_molecule_atlas_maps", "21_molecules.csv"))
    tiles = pd.read_csv(os.path.join(new_dir, "20_endpoint_atlas_layout", "20_tiles.csv"))
    pct = pd.read_csv(os.path.join(new_dir, "21_molecule_atlas_maps", "21_percentiles.csv"), index_col=0).loc[mols["key"]]
    pct.index = mols["name"]

    def score(country, province=None):
        t = tiles[(tiles["country"] == country) & ((tiles["province"] == province) if province else True)]
        return (pct[t["tile"]] * t["weight"].to_numpy()).sum(axis=1) / t["weight"].sum()

    neg, pos = score("Antibacterial", "Gram-negative"), score("Antibacterial", "Gram-positive")
    d = pd.DataFrame({"gram_negative": neg, "gram_positive": pos})
    d["neg_minus_pos"] = d["gram_negative"] - d["gram_positive"]
    d["expected"] = np.where(d.index.isin(GRAM_POS), "Gram-positive", np.where(d.index.isin(GRAM_NEG), "Gram-negative", ""))
    sub = d[d["expected"] != ""].copy()
    d.reset_index().to_csv(os.path.join(out_dir, "audit_spectrum.csv"), index=False)
    pos_mask = (sub["expected"] == "Gram-negative").to_numpy()
    r = rankdata(sub["neg_minus_pos"])
    n1, n0 = pos_mask.sum(), (~pos_mask).sum()
    print(f"Gram-negative-biased (n={n1}) vs Gram-positive-biased (n={n0}): AUROC of neg - pos = {(r[pos_mask].sum() - n1 * (n1 + 1) / 2) / (n1 * n0):.2f}")
    print(sub.sort_values("neg_minus_pos").round(2).to_string())

    checks = {
        "Antimycobacterial in Mycobacteria": (mols["group"].fillna("").str.contains("antimycobacterial"), score("Antibacterial", "Mycobacteria")),
        "Antiprotozoal in Protozoa": (mols["group"].fillna("").str.contains("antiprotozoal"), score("Antiparasitic", "Protozoa")),
        "Anthelmintic in Helminths": (mols["group"].fillna("").str.contains("anthelmintic"), score("Antiparasitic", "Helminths")),
        "Antifungal in Antifungal": (mols["group"].fillna("").str.contains("antifungal"), score("Antifungal")),
        "Antibacterial in Broad-spectrum": (mols["group"].fillna("").str.contains("antibacterial"), score("Antibacterial", "Broad-spectrum")),
    }
    rows = []
    for name, (mask, s) in checks.items():
        rk = s.rank(ascending=False)
        for n in mols.loc[mask.to_numpy(), "name"]:
            rows.append({"check": name, "molecule": n, "score": s[n], "rank_of_214": int(rk[n])})
    rk = pd.DataFrame(rows)
    rk.to_csv(os.path.join(out_dir, "audit_ranks.csv"), index=False)
    for name, g in rk.groupby("check", sort=False):
        print("\n", name, "median rank", int(g["rank_of_214"].median()), "of 214; best", g.nsmallest(3, "rank_of_214")["molecule"].tolist(), "worst", g.nlargest(3, "rank_of_214")["molecule"].tolist())
    sul = mols["name"].str.startswith("SULFA") | mols["name"].isin(["SULFISOXAZOLE", "SULFISOMIDINE"])
    ceph = mols["name"].str.startswith(("CEF", "CEPH"))
    for lab, mask in (("sulfonamides", sul), ("cephalosporins", ceph)):
        print(f"\n{lab} (n={int(mask.sum())}): mean Gram-negative {neg[mols.loc[mask, 'name']].mean():.2f}, Gram-positive {pos[mols.loc[mask, 'name']].mean():.2f}")


if __name__ == "__main__":
    main()

"""Audit (trial) - does tile quality justify tile weight? Held-out check of a conservative down-weighting rule.

For tiles in an expected-therapeutic-group province (``tmp/19_trials/audit/audit_tiles.csv``), the molecules are split
in two random halves. A tile is flagged "anti-informative" on half A if its AUROC is below 0.5; we then measure the
same tile on half B. If flags persist, the audit signal is real rather than noise. Reports tier medians and flag
persistence. Writes ``tmp/19_trials/audit/audit_refine.csv``. Nothing canonical changes.

    python tools/audit_refine.py
"""

import os
import sys

import numpy as np
import pandas as pd

root = os.path.dirname(os.path.abspath(__file__))
sys.path.append(root)

from audit_models import auroc  # noqa: E402

atlas_dir = os.path.join(root, "..", "output", "21_molecule_atlas_maps")
audit_dir = os.path.join(root, "..", "tmp", "19_trials", "audit")
GROUPS = (
    "antibacterial",
    "antimycobacterial",
    "antifungal",
    "antiprotozoal",
    "anthelmintic",
)
N_SPLITS = 50
SEED = 0


def main():
    tiles = pd.read_csv(os.path.join(audit_dir, "audit_tiles.csv"))
    mols = (
        pd.read_csv(os.path.join(atlas_dir, "21_molecules.csv"), skiprows=1)
        if False
        else pd.read_csv(os.path.join(atlas_dir, "21_molecules.csv"))
    )
    grp = mols["group"].fillna("")
    lab = {g: grp.str.contains(g).to_numpy() for g in GROUPS}
    pct = pd.read_csv(os.path.join(atlas_dir, "21_percentiles.csv"), index_col=0).loc[
        mols["key"]
    ]
    rng = np.random.default_rng(SEED)
    rows = []
    for s in range(N_SPLITS):
        idx = rng.permutation(len(mols))
        a, b = idx[: len(idx) // 2], idx[len(idx) // 2 :]
        for r in tiles.itertuples():
            x, y = pct[r.tile].to_numpy(float), lab[r.group]
            if y[a].sum() < 3 or y[b].sum() < 3:
                continue
            rows.append(
                (s, r.tile, r.tier, r.model, auroc(x[a], y[a]), auroc(x[b], y[b]))
            )
    d = pd.DataFrame(
        rows, columns=["split", "tile", "tier", "model", "auc_a", "auc_b"]
    ).dropna()
    d.to_csv(os.path.join(audit_dir, "audit_refine.csv"), index=False)
    flag = d[d.auc_a < 0.5]
    print("flag rate (AUROC_A < 0.5): %.1f%%" % (100 * len(flag) / len(d)))
    print(
        "flagged tiles: mean AUROC on A %.3f -> on B %.3f"
        % (flag.auc_a.mean(), flag.auc_b.mean())
    )
    print("unflagged tiles: mean AUROC on B %.3f" % d[d.auc_a >= 0.5].auc_b.mean())
    print(
        "P(AUROC_B < 0.5 | flagged) = %.2f ; P(AUROC_B < 0.5 | unflagged) = %.2f"
        % ((flag.auc_b < 0.5).mean(), (d[d.auc_a >= 0.5].auc_b < 0.5).mean())
    )
    print(d.groupby("tier")[["auc_a", "auc_b"]].median())
    m = (
        d.groupby("model")
        .agg(n=("tile", "nunique"), auc=("auc_b", "mean"))
        .query("n>=3")
        .sort_values("auc")
    )
    print(m.head(8))
    print(m.tail(5))


if __name__ == "__main__":
    main()

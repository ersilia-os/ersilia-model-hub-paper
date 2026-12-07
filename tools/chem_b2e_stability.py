"""Part B2e (trial) — how stable is the neighbour-lift landscape, and does shrinking towards the library help?

Split-half reliability: for every example molecule the cell values from its neighbours ranked 1-100 are correlated
(Spearman, over cells) with those from ranks 101-200 (and 1-500 against 501-1000). A landscape that is a property of the
molecule's chemistry should agree with itself; one dominated by single neighbours in rare cells will not. ``alpha``
pseudo-neighbours drawn from the library's cell shares (``export_chem_insights.lift_values``) shrink rare cells'
lift towards 1. Writes ``tmp/19_trials/B2e_stability.csv``. Nothing canonical changes.

    python tools/chem_b2e_stability.py
"""

import os
import sys

import numpy as np
import pandas as pd
from scipy.stats import spearmanr

root = os.path.dirname(os.path.abspath(__file__))
sys.path.append(root)

import export_chem_insights as ex  # noqa: E402

ALPHAS = (0, 2, 5, 10, 20)


def main():
    nb = np.load(os.path.join(ex.cache_dir, "neighbours_k1000.npz"), allow_pickle=True)
    idx = nb["idx"]
    cells, fp_best = ex.cell_assignments()
    maps = [(p, c, n) for (p, _), (c, n) in zip(__import__("default").ATLAS_CHEM_PROVINCES, cells)] + [("fingerprint SOM 16x16", fp_best, 256)]
    rows = []
    for name, cell_of, n in maps:
        for alpha in ALPHAS:
            for lo, mid, hi in ((0, 100, 200), (0, 500, 1000)):
                a = ex.lift_values(cell_of, idx, n, mid, alpha, lo)
                b = ex.lift_values(cell_of, idx, n, hi, alpha, mid)
                rho = [spearmanr(a[j], b[j])[0] for j in range(len(idx))]
                rows.append({"map": name, "alpha": alpha, "split": f"{mid} vs {hi - mid} neighbours", "mean_rho": float(np.nanmean(rho)), "median_rho": float(np.nanmedian(rho))})
        print(name, flush=True)
    table = pd.DataFrame(rows)
    table.to_csv(os.path.join(ex.root, "..", "tmp", "19_trials", "B2e_stability.csv"), index=False)
    print(table.pivot_table(index=["map", "split"], columns="alpha", values="mean_rho").round(2).to_string())


if __name__ == "__main__":
    main()

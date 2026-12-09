"""Part A2/A3 (trial) — alternative tile-size schemes for the endpoints atlas, compared with the current one.

Tile membership (clusters, step 17) is kept; only the column weights change. A tile's weight is the sum of
its columns' weights, each ``base * multiplier / cluster size``, and cells follow ``allocate_cells`` exactly
as in step 17. Every multiplier below is a PROPOSAL for the user to accept, change or reject: nothing here
changes ``config/atlas_tiers.csv`` or any output of steps 17 to 19.

    python tools/atlas_weight_schemes.py

Schemes
    S0  current: tier weight 4 / 2 / 1.
    S1  S0 x quality multiplier from step 09 (``auroc_out_same_median``: how well the endpoint's top hits agree
        with those of the other same-organism endpoints; 222 columns), 1 where not measured.
    S2  S0 x headline multiplier for the paper's headline columns (the 15 priority-pathogen models, the curated
        antibiotic-resemblance and cytotoxicity lists), 1 elsewhere.
    S4  model-aware: S0 with each model's column count damped (weight ~ columns**(1-DAMP) per model, so a model
        with 50 sub-assays no longer outweighs a headline model with 10) and raised by its footprint in the
        paper (``fp_n_steps``: analysis steps whose outputs name the model).
    S3  S1 x coverage multiplier from step 16 (``inner_median``: similarity of the library to the training
        set, 230 columns), 1 where not measured.
"""

import os
import sys

import numpy as np
import pandas as pd

root = os.path.dirname(os.path.abspath(__file__))
sys.path.append(os.path.join(root, "..", "src"))
sys.path.append(root)

from atlas_tiles import allocate_cells  # noqa: E402
from atlas_weight_evidence import atlas_dir, load_evidence, out_dir  # noqa: E402
from default import ATLAS_TIER_WEIGHTS  # noqa: E402

# Proposed constants (all to be signed off by the user).
QUAL_REF = 0.75  # step 09 AUROC of the median column
QUAL_SLOPE = 4.0  # multiplier change per unit AUROC
MULT_MIN, MULT_MAX = 0.5, 1.5  # clip of the quality multiplier
HEADLINE_BOOST = 1.5
COV_REF = 0.67  # median inner_median of step 16
COV_SLOPE = 2.0
COV_MIN, COV_MAX = 0.75, 1.25
DAMP = 0.5  # S4: a model's weight grows with its number of columns to the power 1 - DAMP (0 = as now, 1 = one share per model)
FP_GAIN = 0.25  # S4: weight x (1 + FP_GAIN x steps of the paper that name the model)


def column_multipliers(ev):
    """Per-column multipliers of the three evidence-based schemes.

    Parameters
    ----------
    ev : pandas.DataFrame
        From :func:`atlas_weight_evidence.load_evidence`.

    Returns
    -------
    pandas.DataFrame
        ``quality``, ``headline``, ``coverage`` multipliers (1 where there is no evidence).
    """
    q = ev["s09_auroc_out_same_median"]
    quality = (1.0 + QUAL_SLOPE * (q - QUAL_REF)).clip(MULT_MIN, MULT_MAX).fillna(1.0)
    head = (
        ev["in_priority_pathogen_model"].astype(bool)
        | ev["list_abx_selected"].eq("Yes")
        | ev["list_cytotox_selected"].eq("Yes")
    )
    headline = pd.Series(np.where(head, HEADLINE_BOOST, 1.0), index=ev.index)
    cov = (1.0 + COV_SLOPE * (ev["s16_inner_median"] - COV_REF)).clip(COV_MIN, COV_MAX).fillna(1.0)
    nm = ev.groupby("model_id")["model_id"].transform("size")
    damp = (nm.astype(float) ** -DAMP) * (1.0 + FP_GAIN * ev["fp_n_steps"])
    return pd.DataFrame({"quality": quality, "headline": headline, "coverage": cov, "model_aware": damp})


def scheme_tiles(members, ev, mult, scheme, total):
    """Tile weights and cells for one scheme.

    Parameters
    ----------
    members : pandas.DataFrame
        ``20_tile_members.csv`` indexed by endpoint (``tile``, ``tier``, ``country``, ``province``).
    ev : pandas.DataFrame
        Evidence table (unused columns ignored).
    mult : pandas.DataFrame
        From :func:`column_multipliers`.
    scheme : str
        ``S0`` to ``S3``.
    total : int
        Cells to fill (those of the current atlas).

    Returns
    -------
    pandas.DataFrame
        One row per tile: ``tile``, ``country``, ``province``, ``n_columns``, ``weight``, ``cells``.
    """
    m = members.copy()
    m["province"] = m["province"].fillna("")  # groupby would drop columns without a province
    base = m["tier"].map(ATLAS_TIER_WEIGHTS).astype(float)
    size = m.groupby("tile")["tile"].transform("size")
    f = {
        "S0": 1.0,
        "S1": mult["quality"].reindex(m.index),
        "S2": mult["headline"].reindex(m.index),
        "S3": (mult["quality"] * mult["coverage"]).reindex(m.index),
        "S4": mult["model_aware"].reindex(m.index),
    }[scheme]
    m["w"] = base * f / size
    rows = []
    for t, g in m.groupby("tile", sort=True):
        by = g.groupby(["country", "province"])["w"].sum().sort_values(ascending=False, kind="stable")
        rows.append(
            {
                "tile": t,
                "country": by.index[0][0],
                "province": by.index[0][1],
                "n_columns": len(g),
                "weight": g["w"].sum(),
            }
        )
    tiles = pd.DataFrame(rows)
    tiles["cells"] = allocate_cells(tiles, total)
    return tiles


if __name__ == "__main__":
    ev = load_evidence()
    mult = column_multipliers(ev)
    mem = pd.read_csv(os.path.join(atlas_dir, "20_tile_members.csv")).set_index("endpoint")
    tiles0 = pd.read_csv(os.path.join(atlas_dir, "20_tiles.csv"))
    total = int(tiles0["cells"].sum())
    out = {s: scheme_tiles(mem, ev, mult, s, total) for s in ("S0", "S1", "S2", "S3", "S4")}
    chk = (out["S0"]["cells"].to_numpy() == tiles0["cells"].to_numpy()).all()
    print(f"{total} cells, {len(tiles0)} tiles; S0 reproduces the stored cells: {chk}")
    if not chk:
        diff = (out["S0"]["cells"].to_numpy() != tiles0["cells"].to_numpy()).sum()
        print(f"  WARNING {diff} tiles differ from 20_tiles.csv")
    for s, t in out.items():
        t.to_csv(os.path.join(out_dir, f"A2_tiles_{s}.csv"), index=False)

    print("\nmultipliers (columns with a value different from 1):")
    for c in mult:
        v = mult[c]
        print(f"  {c:9s} {int((v != 1).sum()):4d} columns, range {v.min():.2f} to {v.max():.2f}")

    cty = pd.DataFrame({s: t.groupby("country")["cells"].sum() for s, t in out.items()})
    print("\ncells per country (of %d):" % total)
    print(cty.assign(**{"S1-S0": cty["S1"] - cty["S0"], "S2-S0": cty["S2"] - cty["S0"], "S3-S0": cty["S3"] - cty["S0"], "S4-S0": cty["S4"] - cty["S0"]}).to_string())

    prov = pd.DataFrame({s: t.groupby(["country", "province"])["cells"].sum() for s, t in out.items()}).fillna(0).astype(int)
    prov["S2-S0"] = prov["S2"] - prov["S0"]
    prov["S1-S0"] = prov["S1"] - prov["S0"]
    print("\nlargest province changes (S1, S2):")
    print(prov.reindex(prov["S1-S0"].abs().sort_values(ascending=False).index).head(8).to_string())
    print(prov.reindex(prov["S2-S0"].abs().sort_values(ascending=False).index).head(8).to_string())

    for s in ("S1", "S2", "S3", "S4"):
        a, b = out["S0"]["cells"].to_numpy(), out[s]["cells"].to_numpy()
        rho = pd.Series(a).corr(pd.Series(b), method="spearman")
        moved = int(np.abs(a - b).sum() // 2)
        print(f"\n{s}: Spearman of tile cells vs S0 {rho:.3f}; cells moved {moved}; tiles changed {(a != b).sum()} of {len(a)}")
        t = out[s].assign(d=b - a, cells0=a)
        t["members"] = [", ".join(mem.index[mem["tile"] == k][:2]) for k in t["tile"]]
        print(t.reindex(t["d"].abs().sort_values(ascending=False).index).head(8)[["tile", "province", "n_columns", "cells0", "cells", "members"]].to_string(index=False))

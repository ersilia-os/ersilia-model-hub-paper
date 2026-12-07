"""Compare Hub recognition across a novelty gradient of literature compounds.

The ``gradient`` run of steps 24-25 holds same-era (2024-2026) literature compounds in three
tiers (``config/24_literature_runs.csv``):

* ``seen`` - molecules already reported as pathogen actives in ChEMBL, so likely in training;
* ``established_class`` - new molecules of an already-known chemotype;
* ``new_class`` - new molecules of a new class (plus one ``ambiguous`` case, reported apart).

For each compound the primary readout is fixed in advance in
``config/24_literature_own_models.csv``: its percentile on the Ersilia ChEMBL model(s) of its own
pathogen, averaged when there is more than one. Two further readouts are computed:

* **Specificity** - own-pathogen percentile minus the mean over the other ChEMBL pathogen models,
  with the share of the 1.36 M reference-library compounds whose own-minus-others residual is at
  least as large (``spec_library_share``; lower = more unusual). This controls for compounds that
  score high on every pathogen model.
* **Tier contrast** - a one-sided Mann-Whitney U test of ``seen`` > ``new_class`` on the primary
  readout. With 4 seen compounds this is descriptive only; no significance threshold is applied.

Inputs
------
output/25_literature_percentiles/gradient/literature_percentiles.csv
config/24_literature_runs.csv, config/24_literature_own_models.csv
data/processed/annotation_preds_ref_library/{model_id}_{vMajor}.csv  (15 ChEMBL pathogen models)

Outputs
-------
output/26_literature_novelty_gradient/compound_summary.csv
output/26_literature_novelty_gradient/tier_summary.csv
"""

import glob
import os
import sys

root = os.path.dirname(os.path.abspath(__file__))
sys.path.append(os.path.join(root, "..", "src"))

import numpy as np
import pandas as pd
from scipy.stats import mannwhitneyu, rankdata

from default import ANNOTATION_PREDS_SUBDIR, ERSILIA_MODEL_IDS

RUN = "gradient"
config_dir = os.path.join(root, "..", "config")
pct_csv = os.path.join(
    root, "..", "output", "25_literature_percentiles", RUN, "literature_percentiles.csv"
)
ref_preds_dir = os.path.join(root, "..", "data", "processed", ANNOTATION_PREDS_SUBDIR)
output_dir = os.path.join(root, "..", "output", "26_literature_novelty_gradient")
os.makedirs(output_dir, exist_ok=True)

TIER_ORDER = ["seen", "established_class", "new_class", "ambiguous"]


def library_percentiles(values: np.ndarray) -> np.ndarray:
    """Mid-rank percentile among non-NaN values (NaN kept), the step-25 definition."""
    out = np.full(len(values), np.nan)
    ok = ~np.isnan(values)
    out[ok] = (rankdata(values[ok], method="average") - 0.5) / ok.sum() * 100
    return out


def headline_column(model_id: str) -> tuple[str, str]:
    """Return (reference file, headline column) for a ChEMBL pathogen model."""
    path = glob.glob(os.path.join(ref_preds_dir, f"{model_id}_v*.csv"))[0]
    cols = pd.read_csv(path, nrows=0).columns
    return (
        path,
        "consensus_score" if "consensus_score" in cols else "chembl_dose_response_0",
    )


def main() -> None:
    """Build per-compound and per-tier summaries for the gradient run."""
    pct = pd.read_csv(pct_csv)
    pct = pct[pct["rank_on"] == "yes"].copy()
    runs = pd.read_csv(os.path.join(config_dir, "24_literature_runs.csv"))
    runs = runs[runs["run"] == RUN].copy()
    own = pd.read_csv(os.path.join(config_dir, "24_literature_own_models.csv"))

    # Library matrix over the 15 ChEMBL pathogen models' headline columns (shared row order).
    models = list(ERSILIA_MODEL_IDS.values())
    heads, lib = {}, []
    for m in models:
        path, col = headline_column(m)
        heads[m] = col
        lib.append(
            library_percentiles(pd.read_csv(path, usecols=[col])[col].to_numpy(float))
        )
    lib = np.column_stack(lib)

    def compound_pct(cid: str, model: str, col: str) -> float:
        x = pct[
            (pct.compound_id == cid) & (pct.model_id == model) & (pct.column == col)
        ]
        return float(x["percentile"].iloc[0]) if len(x) else np.nan

    rows = []
    for _, r in runs.iterrows():
        cid = r["compound_id"]
        name = pct.loc[pct.compound_id == cid, "compound_name"].iloc[0]
        mine = own[own.compound_id == cid]
        rec = {
            "compound_id": cid,
            "compound_name": name,
            "tier": r["tier"],
            "own_models": " ".join(mine["model_id"]),
            "own_pct": np.nan,
            "others_pct": np.nan,
            "spec_residual": np.nan,
            "spec_library_share": np.nan,
        }
        if len(mine):
            own_vals = [
                compound_pct(cid, m, c) for m, c in zip(mine.model_id, mine.column)
            ]
            oi = [models.index(m) for m in mine.model_id]
            ri = [i for i in range(len(models)) if i not in oi]
            others = [compound_pct(cid, models[i], heads[models[i]]) for i in ri]
            resid = np.mean(own_vals) - np.mean(others)
            null = lib[:, oi].mean(1) - lib[:, ri].mean(1)
            null = null[~np.isnan(null)]
            rec.update(
                own_pct=np.mean(own_vals),
                others_pct=np.mean(others),
                spec_residual=resid,
                spec_library_share=(null >= resid).mean() * 100,
            )
        rows.append(rec)
    comp = pd.DataFrame(rows)
    comp["tier"] = pd.Categorical(comp["tier"], TIER_ORDER, ordered=True)
    comp = comp.sort_values(["tier", "own_pct"], ascending=[True, False])
    comp.to_csv(os.path.join(output_dir, "compound_summary.csv"), index=False)

    tiers = (
        comp.dropna(subset=["own_pct"])
        .groupby("tier", observed=True)
        .agg(
            n=("own_pct", "size"),
            own_pct_median=("own_pct", "median"),
            own_pct_min=("own_pct", "min"),
            own_pct_max=("own_pct", "max"),
            spec_share_median=("spec_library_share", "median"),
        )
        .reset_index()
    )
    seen = comp.loc[comp.tier == "seen", "own_pct"].dropna()
    new = comp.loc[comp.tier == "new_class", "own_pct"].dropna()
    u = mannwhitneyu(seen, new, alternative="greater")
    tiers["mwu_seen_gt_new_p"] = np.where(tiers.tier == "seen", u.pvalue, np.nan)
    tiers.to_csv(os.path.join(output_dir, "tier_summary.csv"), index=False)

    pd.set_option("display.width", 200)
    print(comp.round(1).to_string(index=False))
    print()
    print(tiers.round(3).to_string(index=False))
    print(
        f"\nMann-Whitney seen > new_class on own_pct: U={u.statistic:.0f}, one-sided p={u.pvalue:.3f}"
        f" (n={len(seen)} vs {len(new)}; descriptive, no threshold applied)"
    )


if __name__ == "__main__":
    main()

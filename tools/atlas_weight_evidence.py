"""Part A1 (trial) — per-column evidence that could inform tile size in the endpoints atlas.

Joins the measurable evidence of the other analysis steps to the 686 tiered atlas columns and prints how
many columns each source covers. Also checks that the current weights (tier weight / cluster size) are
reproduced from ``20_tile_members.csv``, so alternative schemes can be trusted. Nothing canonical is written:
the table goes to ``tmp/19_trials/A_weights/``.

    python tools/atlas_weight_evidence.py
"""

import glob
import os
import re
import sys

import numpy as np
import pandas as pd

root = os.path.dirname(os.path.abspath(__file__))
sys.path.append(os.path.join(root, "..", "src"))

from default import ATLAS_TIER_WEIGHTS  # noqa: E402

atlas_dir = os.path.join(root, "..", "output", "20_endpoint_atlas_layout")
out_dir = os.path.join(root, "..", "tmp", "19_trials", "A_weights")
os.makedirs(out_dir, exist_ok=True)

cfg = os.path.join(root, "..", "config")
outp = os.path.join(root, "..", "output")


# Steps whose outputs name Hub models by ``eos`` id (steps 01 to 03 and 10 mostly use names or matrices).
FOOTPRINT_STEPS = [
    "05_euopenscreen_validation",
    "06_coadd_validation",
    "09_bioactivity_endpoints",
    "10_auroc_matrix",
    "12_abx_projection",
    "13_toxicity_projection",
    "14_confounder_analysis",
    "15_pathogen_endpoint_matrix",
    "16_eosquality_training",
]


def paper_footprint(models):
    """Number of analysis steps whose outputs mention each model id (file names or CSV/TSV text).

    A crude, objective measure of how much the paper relies on a model; it is a floor (a model can matter
    without being named by id) and says nothing about quality.

    Parameters
    ----------
    models : iterable of str
        Atlas model ids.

    Returns
    -------
    pandas.Series
        Steps mentioning the model, indexed by model id.
    """
    rx = re.compile(rb"eos[0-9][a-z0-9]{3}")
    seen = {}
    for step in FOOTPRINT_STEPS:
        ids = set()
        for f in glob.glob(os.path.join(outp, step, "**", "*"), recursive=True):
            if not os.path.isfile(f) or f.endswith((".png", ".pdf", ".h5", ".npy", ".json")):
                continue
            if os.path.getsize(f) > 150e6:
                continue
            ids |= {m.decode() for m in rx.findall(os.path.basename(f).encode())}
            if f.endswith((".csv", ".tsv", ".txt", ".md")):
                with open(f, "rb") as fh:
                    ids |= {m.decode() for m in rx.findall(fh.read())}
        seen[step] = ids
    return pd.Series({m: sum(m in v for v in seen.values()) for m in models})


def load_evidence():
    """One row per tiered atlas column with the evidence columns of the other steps.

    Returns
    -------
    pandas.DataFrame
        Indexed by endpoint (``model_id:column_name``); see the column list in the module docstring of
        the sources. Missing evidence is NaN.
    """
    tiers = pd.read_csv(os.path.join(cfg, "atlas_tiers.csv"))
    tiers["endpoint"] = tiers["model_id"] + ":" + tiers["column_name"]
    ev = tiers.set_index("endpoint")[["model_id", "column_name", "tier", "role", "reason"]].copy()

    # Step 09: cross-endpoint validation of the predictor on same-organism target endpoints.
    q = pd.read_csv(os.path.join(outp, "09_bioactivity_endpoints", "09_endpoint_quality.csv"))
    q["endpoint"] = q["model_id"] + ":" + q["column_name"]
    q = q.drop_duplicates("endpoint").set_index("endpoint")
    for c in ("auroc_out_same_median", "auroc_out_specificity", "bedroc_out_specificity", "is_consensus"):
        ev["s09_" + c] = q[c].reindex(ev.index)

    # Step 16: training size and similarity of the library to the training set.
    c16 = pd.read_csv(os.path.join(outp, "16_eosquality_training", "16_columns.csv"))
    c16["endpoint"] = c16["model"] + ":" + c16["column"]
    c16 = c16.drop_duplicates("endpoint").set_index("endpoint")
    ev["s16_n_training_rows"] = c16["n_training_rows"].reindex(ev.index)
    ev["s16_inner_median"] = c16["inner_median"].reindex(ev.index)

    # Model-level: scaffold-split CV AUROC (mean over the model's datasets), CO-ADD AUROC, training size.
    ps = pd.read_csv(os.path.join(outp, "xx_pathogen_model_summary_table", "pathogen_model_summary_table.csv"))
    ev["model_cv_auroc_scaffold"] = ev["model_id"].map(ps.groupby("eos_id")["auroc_mean_scaffold"].mean())
    co = pd.read_csv(os.path.join(outp, "06_coadd_validation", "06_coadd_auroc.csv"))
    co = co[co["set"] == "dedup"]
    ev["model_coadd_auroc"] = ev["model_id"].map(co.groupby("eosid")["auroc"].mean())
    ev["model_coadd_bedroc"] = ev["model_id"].map(co.groupby("eosid")["bedroc"].mean())
    ts = pd.read_csv(os.path.join(cfg, "model_training_sizes.csv"))
    ev["model_training_size"] = ev["model_id"].map(ts.groupby("eosid")["training_size"].sum())

    # Curated lists and priority pathogens.
    poi = pd.read_csv(os.path.join(cfg, "pathogens_of_interest.csv"))
    ev["in_priority_pathogen_model"] = ev["model_id"].isin(poi["eosid"])
    sel = pd.read_csv(os.path.join(cfg, "08_endpoint_selection.csv"))
    sel["endpoint"] = sel["model_id"] + ":" + sel["column_name"]
    ev["list08_selected"] = sel.drop_duplicates("endpoint").set_index("endpoint")["selected"].reindex(ev.index)
    for name, f in (("abx", "antibiotic_resemblance.csv"), ("cytotox", "cytotoxicity_models.csv")):
        d = pd.read_csv(os.path.join(cfg, f))
        d["endpoint"] = d["model_id"] + ":" + d["column_name"]
        ev["list_" + name + "_selected"] = d.drop_duplicates("endpoint").set_index("endpoint")["selected"].reindex(ev.index)
    ev["fp_n_steps"] = ev["model_id"].map(paper_footprint(sorted(ev["model_id"].unique())))
    return ev


def check_current_weights(ev):
    """Reproduce the stored tile weights from tier and cluster size; returns the max absolute error."""
    mem = pd.read_csv(os.path.join(atlas_dir, "20_tile_members.csv")).set_index("endpoint")
    size = mem.groupby("tile")["tile"].transform("size")
    w = mem["tier"].map(ATLAS_TIER_WEIGHTS) / size
    err = (w - mem["weight"]).abs().max()
    tiles = pd.read_csv(os.path.join(atlas_dir, "20_tiles.csv")).set_index("tile")
    tw = w.groupby(mem["tile"]).sum().reindex(tiles.index)
    return err, (tw - tiles["weight"]).abs().max(), len(mem), tiles.shape[0]


if __name__ == "__main__":
    ev = load_evidence()
    ev.to_csv(os.path.join(out_dir, "A1_evidence.csv"))
    n = len(ev)
    print(f"{n} tiered columns, {ev['model_id'].nunique()} models")
    err, terr, nm, nt = check_current_weights(ev)
    print(f"current weights reproduced: max |column weight error| {err:.2g}, max |tile weight error| {terr:.2g} ({nm} columns, {nt} tiles)")
    print("\ncoverage (columns with a value):")
    for c in [c for c in ev.columns if c.startswith(("s09_", "s16_", "model_"))]:
        print(f"  {c:32s} {int(ev[c].notna().sum()):4d}  ({ev[c].dropna().nunique()} distinct)")
    for c in ("in_priority_pathogen_model", "list08_selected", "list_abx_selected", "list_cytotox_selected"):
        print(f"  {c:32s} {int(ev[c].eq(True).sum() + ev[c].eq('Yes').sum()):4d} yes")
    print("\ntier x reason:")
    print(ev.groupby(["tier", "reason"]).size().to_string())
    print(f"  {'fp_n_steps > 0':32s} {int((ev['fp_n_steps'] > 0).sum()):4d} columns, {int((ev.groupby('model_id')['fp_n_steps'].first() > 0).sum())} models")
    q = ev["s09_auroc_out_same_median"].dropna()
    print(f"\ns09 auroc_out_same_median: n {len(q)}, quantiles {np.round(q.quantile([0, .1, .25, .5, .75, .9, 1]).to_numpy(), 2)}")
    print(ev.groupby("tier")["s09_auroc_out_same_median"].agg(["count", "median"]).to_string())

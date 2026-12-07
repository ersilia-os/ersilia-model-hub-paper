"""Build ``config/atlas_endpoint_factors.csv``: a per-endpoint importance factor for the atlas tile weights.

Evidence only from the paper's own analysis, never from the example molecules (their labels are partly in the training
data of the models). Factors multiply (then are clipped to ``[FACTOR_MIN, FACTOR_MAX]``):

- consensus column (role ``consensus``): x2.0. Steps 09, 10, 12, 15 and 16 treat it as the per-model headline readout.
- curated in the paper's selection lists (step 08 endpoint list, abx list, cytotoxicity list) ``Yes``: x1.5; considered
  and left out (``No``): x0.7.
- name appears in at least ``MIN_SCRIPTS`` distinct analysis scripts (unique column names only): x1.25.
- training rows (step 16): below ``TRAIN_LOW`` x0.5, below ``TRAIN_MID`` x0.75; unknown stays neutral.
- agreement with the other endpoints of the same organism (step 09 median AUROC): below 0.5 x0.5, below 0.6 x0.75.

The values are decisions taken on 2026-12-03 (see ``docs/2026-12-03_atlas_tile_size_and_chemical_space_trials.md``).
Needs ``tmp/19_trials/A_weights/A4_evidence2.csv`` (``tools/atlas_weight_evidence2.py``) and the usage counts it computes.

    python tools/build_atlas_endpoint_factors.py
"""

import glob
import os
import re

import numpy as np
import pandas as pd

root = os.path.dirname(os.path.abspath(__file__))
evidence_path = os.path.join(
    root, "..", "tmp", "19_trials", "A_weights", "A4_evidence2.csv"
)
out_path = os.path.join(root, "..", "config", "atlas_endpoint_factors.csv")

CONSENSUS = 2.0
CURATED_YES = 1.5
CURATED_NO = 0.7
NAMED = 1.25
MIN_SCRIPTS = 2
TRAIN_LOW, TRAIN_LOW_F = 350, 0.5  # bottom decile of training rows
TRAIN_MID, TRAIN_MID_F = 700, 0.75  # bottom quartile
S09_LOW, S09_LOW_F = (
    0.5,
    0.5,
)  # the endpoint ranks the library against its same-organism peers
S09_MID, S09_MID_F = 0.6, 0.75
FACTOR_MIN, FACTOR_MAX = 0.25, 2.5


def scripts_naming(columns):
    """Number of distinct step scripts (01 to 16, no ``xx_``) naming each column as a whole token.

    Parameters
    ----------
    columns : iterable of str
        Column names.

    Returns
    -------
    dict
        Column name -> number of scripts.
    """
    wanted = set(columns)
    count = {c: 0 for c in wanted}
    for f in sorted(glob.glob(os.path.join(root, "..", "scripts", "*.py"))):
        name = os.path.basename(f)
        if not re.match(r"\d\d", name) or int(name[:2]) > 16:
            continue
        with open(f, errors="ignore") as fh:
            for tok in wanted & set(re.findall(r"[A-Za-z0-9_]+", fh.read())):
                count[tok] += 1
    return count


def main():
    ev = pd.read_csv(evidence_path)
    unique = ev["column_name"].map(ev["column_name"].value_counts()) == 1
    named = scripts_naming(
        ev.loc[unique & (ev["column_name"].str.len() > 5), "column_name"]
    )
    factor, why = [], []
    for r in ev.itertuples():
        f, reasons = 1.0, []
        if r.role == "consensus":
            f *= CONSENSUS
            reasons.append("consensus")
        flags = [
            x
            for x in (r.list08_selected, r.list_abx_selected, r.list_cytotox_selected)
            if isinstance(x, str)
        ]
        if "Yes" in flags:
            f *= CURATED_YES
            reasons.append("curated")
        elif "No" in flags:
            f *= CURATED_NO
            reasons.append("left out of curated list")
        if named.get(r.column_name, 0) >= MIN_SCRIPTS and r.role != "consensus":
            f *= NAMED
            reasons.append("named in scripts")
        if r.s16_n_training_rows < TRAIN_LOW:
            f *= TRAIN_LOW_F
            reasons.append("few training rows")
        elif r.s16_n_training_rows < TRAIN_MID:
            f *= TRAIN_MID_F
            reasons.append("fewer training rows")
        if r.s09_auroc_out_same_median < S09_LOW:
            f *= S09_LOW_F
            reasons.append("disagrees with same-organism peers")
        elif r.s09_auroc_out_same_median < S09_MID:
            f *= S09_MID_F
            reasons.append("weak agreement with peers")
        factor.append(float(np.clip(f, FACTOR_MIN, FACTOR_MAX)))
        why.append("; ".join(reasons))
    out = pd.DataFrame(
        {"endpoint": ev["endpoint"], "factor": np.round(factor, 3), "reasons": why}
    )
    out.to_csv(out_path, index=False)
    print(
        len(out),
        "endpoints;",
        int((out["factor"] != 1).sum()),
        "with a factor other than 1",
    )
    print(out["factor"].value_counts().sort_index().to_string())


if __name__ == "__main__":
    main()

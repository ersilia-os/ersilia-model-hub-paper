"""Part A4 (trial) - column-level importance evidence: manuscript mentions plus the A1 evidence per column.

Counts how often each atlas column name and model id appears (as a whole token) in the analysis scripts, config files,
docs and small outputs of steps 01 to 16 (outputs of steps 17 to 19 and atlas files are excluded, and files over 5 MB,
which are matrices). Writes ``tmp/19_trials/A_weights/A4_evidence2.csv``. Nothing canonical changes.

    python tools/atlas_weight_evidence2.py
"""

import glob
import os
import re
from collections import Counter

import pandas as pd

root = os.path.dirname(os.path.abspath(__file__))
trial_dir = os.path.join(root, "..", "tmp", "19_trials", "A_weights")
members = os.path.join(
    root, "..", "output", "20_endpoint_atlas_layout", "20_tile_members.csv"
)
SKIP = ("17_", "18_", "19_", "atlas")
MAX_BYTES = 5e6


def main():
    ev = pd.read_csv(os.path.join(trial_dir, "A1_evidence.csv"))
    mem = pd.read_csv(members)
    ev = ev.merge(mem[["endpoint", "tile", "weight"]], on="endpoint", how="left")
    patterns = [
        "scripts/*.py",
        "config/*",
        "output/*/*.csv",
        "output/*/*.tsv",
        "docs/*.md",
    ]
    files = [f for p in patterns for f in glob.glob(os.path.join(root, "..", p))]
    files = [
        f
        for f in files
        if not any(k in os.path.basename(f) for k in SKIP)
        and os.path.getsize(f) < MAX_BYTES
    ]
    tokens = Counter()
    for f in files:
        with open(f, errors="ignore") as fh:
            tokens.update(re.findall(r"[A-Za-z0-9_]+", fh.read()))
    ev["col_mentions"] = [
        tokens.get(c, 0) if len(c) > 5 else 0 for c in ev["column_name"]
    ]
    ev["model_mentions"] = [tokens.get(m, 0) for m in ev["model_id"]]
    ev.to_csv(os.path.join(trial_dir, "A4_evidence2.csv"), index=False)
    print(len(files), "files;", int((ev["col_mentions"] > 0).sum()), "columns named")
    cols = [
        "s09_auroc_out_same_median",
        "s09_auroc_out_specificity",
        "s16_n_training_rows",
        "s16_inner_median",
        "model_training_size",
    ]
    for c in cols:
        print(
            c,
            int(ev[c].notna().sum()),
            ev[c].quantile([0, 0.1, 0.25, 0.5, 0.75, 1]).round(2).tolist(),
        )
    print(ev["s09_is_consensus"].value_counts(dropna=False).to_dict())
    print(
        ev.sort_values("col_mentions", ascending=False)[
            ["endpoint", "col_mentions", "tier", "role"]
        ]
        .head(12)
        .to_string(index=False)
    )


if __name__ == "__main__":
    main()

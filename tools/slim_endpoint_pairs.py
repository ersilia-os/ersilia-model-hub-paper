"""One-off helper: reduce the full endpoint-pair matrix to the columns the endpoints atlas reads.

The matrix of overlaps and correlations between every Model Hub endpoint (Annotation and
Projection; Sampling and Featurization are not in it) was received on 2026-12-01 as
``endpoint_pairs_all.csv.gz``: 2,329,561 pairs of 2,159 endpoints, 46 statistics per pair, 1.1 GB. Step 17
uses only |Spearman| and the top-10,000 enrichment, so this writes just those, plus the pair keys
and a constant-endpoint flag, to ``data/raw/endpoint_pairs_slim.csv.gz``. Nothing is filtered:
every pair and every endpoint of the input is kept.

The input has no ``kind_*`` column (the previous file did, to tell PCA components from original
outputs); a constant ``original`` is written so the step-17 loaders read both files alike.

    python slim_endpoint_pairs.py ~/Downloads/endpoint_pairs_all.csv.gz
"""

import os
import sys

import pandas as pd

root = os.path.dirname(os.path.abspath(__file__))
data_dir = os.path.join(root, "..", "data", "raw")
output_path = os.path.join(data_dir, "endpoint_pairs_slim.csv.gz")

KEEP = [
    "endpoint_a",
    "model_a",
    "endpoint_b",
    "model_b",
    "constant_a",
    "constant_b",
    "spearman",
    "prevalence_k10000",
    "enrich_a_top_in_b_top_k10000",
    "enrich_b_top_in_a_top_k10000",
]


def main(path):
    """Read the full pair matrix, keep the atlas columns and write the slim file."""
    df = pd.read_csv(path, usecols=KEEP)
    df.insert(2, "kind_a", "original")
    df.insert(5, "kind_b", "original")
    os.makedirs(data_dir, exist_ok=True)
    df.to_csv(output_path, index=False, float_format="%.6g")
    endpoints = len(set(df["endpoint_a"]) | set(df["endpoint_b"]))
    print(f"{len(df)} pairs, {endpoints} endpoints -> {output_path}")


if __name__ == "__main__":
    if len(sys.argv) != 2:
        raise SystemExit(__doc__)
    main(sys.argv[1])

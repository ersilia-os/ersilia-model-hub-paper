"""Proposal (trial) - merge provinces that the endpoint correlations do not support, or that are too small to read.

Iterates inside each country: a province is merged into its best-correlated sibling when (a) the mean affinity
between its tiles (cell-weighted, top-tail k = 10,000) is lower than its affinity to that sibling, or (b) it holds fewer than
``MIN_CELLS`` cells. The weakest province goes first and affinities are recomputed after every merge. Prints the
merge log and writes ``tmp/19_trials/provinces/merge_proposal.csv`` (country, province, merged_into). Nothing canonical changes.

    python tools/propose_province_merges.py
"""

import os
import sys

import numpy as np
import pandas as pd

root = os.path.dirname(os.path.abspath(__file__))
sys.path.append(root)

from audit_provinces import out_dir, tile_affinity  # noqa: E402

MIN_CELLS = 12  # a province below this cannot be read or labelled on the map (about 0.8% of 1,444 cells)


def mean_aff(a, w, i, j):
    """Cell-weighted mean affinity of tile pairs between index sets ``i`` and ``j`` (diagonal excluded when equal)."""
    ww = np.outer(w[i], w[j])
    if np.array_equal(i, j):
        np.fill_diagonal(ww, 0)
    return float((a[np.ix_(i, j)] * ww).sum() / ww.sum()) if ww.sum() else 0.0


def main():
    tiles, _, ta = tile_affinity()
    tiles["province"] = tiles["province"].fillna("")
    a = ta.loc[tiles["tile"], tiles["tile"]].to_numpy(float)
    w = tiles["cells"].to_numpy(float)
    unit = (tiles["country"] + " / " + tiles["province"]).to_numpy(object)
    origin = unit.copy()
    log = []
    while True:
        best = None
        for c in tiles["country"].unique():
            us = sorted(set(unit[tiles["country"] == c]))
            if len(us) < 2:
                continue
            idx = {u: np.flatnonzero(unit == u) for u in us}
            for u in us:
                within = mean_aff(a, w, idx[u], idx[u])
                sib = {v: mean_aff(a, w, idx[u], idx[v]) for v in us if v != u}
                v = max(sib, key=sib.get)
                size = w[idx[u]].sum()
                weak = within < sib[v]
                if weak or size < MIN_CELLS:
                    gap = sib[v] - within
                    key = (size < MIN_CELLS, gap)
                    if best is None or key > best[0]:
                        best = (
                            key,
                            u,
                            v,
                            within,
                            sib[v],
                            size,
                            "small" if size < MIN_CELLS else "unsupported",
                        )
        if best is None:
            break
        _, u, v, within, between, size, why = best
        log.append((u, v, round(within, 3), round(between, 3), int(size), why))
        unit[unit == u] = v
    for entry in log:
        print("merge %s -> %s (within %.3f, to sibling %.3f, %d cells, %s)" % entry)
    rows = sorted(
        {
            (o.split(" / ")[0], o.split(" / ")[1], n.split(" / ")[1])
            for o, n in zip(origin, unit)
        }
    )
    pd.DataFrame(rows, columns=["country", "province", "merged_into"]).to_csv(
        os.path.join(out_dir, "merge_proposal.csv"), index=False
    )
    final = (
        pd.DataFrame({"unit": unit, "cells": w})
        .groupby("unit")
        .cells.sum()
        .sort_values()
    )
    print(final.to_string())


if __name__ == "__main__":
    main()

"""Supplementary x04 — audit of the endpoint atlas layout (step 20): merges, tile sizes, arrangement, borders.

Read-only check of the step 20 outputs, made to answer four questions (user, 2026-12-15):

1. Merges: which endpoint columns share a tile, how strongly they agree, and which tiles mix provinces.
2. Pure copies: columns of one model that are a transform of another of its columns (proposed for removal).
3. Sizes: every factor behind a tile's area (tier, model damping, paper footprint, endpoint factor, cluster
   divisor, cap), and how much each moves the map.
4. Arrangement: neighbour affinity against shuffled layouts, decay with distance, robustness to noise and to
   another affinity (|Spearman|), agreement across province borders, and columns whose closest partners sit in
   another province (possible misplacements, by the layout or by the curated categories).

Models: none run here; inputs are the step 19 pair statistics and the step 20 outputs.

    python x04_atlas_layout_audit.py [--layout-dir output/20_endpoint_atlas_layout] [--out-name current]

Outputs (output/x04_atlas_layout_audit/<out-name>/)
    x04_merged_tiles.csv        tile, endpoint, own province, tile province, mean and min affinity in the tile
    x04_pure_copies.csv         copy pairs within a model, with the column proposed to keep
    x04_tile_size_factors.csv   per column: tier weight, damping, footprint, endpoint factor, divisor, cap
    x04_size_variance.csv       share of the variance of log weight that each factor carries
    x04_arrangement.csv         neighbour affinity, the two shuffle nulls, robustness Jaccards
    x04_decay.csv               mean affinity by grid distance between tile centres
    x04_borders.csv             adjacent province pairs: touching-pair against all-pair affinity
    x04_province_neighbours.csv per province: its most similar provinces, and whether they touch
    x04_misplaced.csv           columns whose top partners mostly sit in another province
    x04_summary.json            the headline numbers
"""

import argparse
import importlib.util
import json
import os
import sys

import numpy as np
import pandas as pd

root = os.path.dirname(os.path.abspath(__file__))
sys.path.append(os.path.join(root, "..", "src"))

from atlas_tiles import neighbour_affinity
from default import (
    ATLAS_CORRELATIONS_FILE,
    ATLAS_DECAY_MAX_DIST,
    ATLAS_ENDPOINT_FACTORS_FILE,
    ATLAS_FOOTPRINT_FILE,
    ATLAS_FOOTPRINT_GAIN,
    ATLAS_MODEL_DAMPING,
    ATLAS_REDUNDANCY_AFFINITY,
    ATLAS_TIER_WEIGHTS,
    ATLAS_TIERS_FILE,
    RANDOM_SEED,
)
from eval_atlas_layout import load_rho, load_tail_affinity

parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
parser.add_argument(
    "--layout-dir",
    default=os.path.join(root, "..", "output", "20_endpoint_atlas_layout"),
)
parser.add_argument(
    "--out-name",
    default="current",
    help="Subfolder of the outputs (e.g. current, one_per_tile).",
)
parser.add_argument(
    "--no-reruns",
    action="store_true",
    help="Skip the robustness re-layouts (the slow part).",
)
args = parser.parse_args()

config_dir = os.path.join(root, "..", "config")
pairs_dir = os.path.join(root, "..", "output", "19_endpoint_pairs")
output_dir = os.path.join(root, "..", "output", "x04_atlas_layout_audit", args.out_name)
os.makedirs(output_dir, exist_ok=True)

TAIL_K = 10_000
N_SHUFFLES = 200  # shuffled layouts per null
NOISE = 0.05  # robustness: affinities times 1 +- this (uniform), symmetrised
N_NOISE = 3  # noisy re-layouts
COPY_SPEARMAN = (
    0.999  # |Spearman| at or above this, within one model, marks a pure copy
)
COPY_TAIL = 0.99  # or a top-tail affinity at or above this
TOP_PARTNERS = 10  # misplacement: the column's closest partners of other models


def load_step20():
    """The step 20 module, for its layout function (so re-layouts follow the same code)."""
    spec = importlib.util.spec_from_file_location(
        "s20", os.path.join(root, "20_endpoint_atlas_layout.py")
    )
    mod = importlib.util.module_from_spec(spec)
    argv, sys.argv = sys.argv, sys.argv[:1]
    try:
        spec.loader.exec_module(mod)
    finally:
        sys.argv = argv
    return mod


def tile_matrix(aff, members, tiles):
    """Tile x tile affinity: mean over member pairs (NaN as 0), as in ``atlas_tiles.build_tiles``."""
    eps = list(members["endpoint"])
    a = np.nan_to_num(aff.loc[eps, eps].to_numpy(float), nan=0.0)
    a = np.clip((a + a.T) / 2.0, 0.0, 1.0)
    np.fill_diagonal(a, 1.0)
    idx = {t: i for i, t in enumerate(tiles["tile"])}
    ti = members["tile"].map(idx).to_numpy()
    onehot = np.zeros((len(eps), len(tiles)))
    onehot[np.arange(len(eps)), ti] = 1.0
    size = onehot.sum(axis=0)
    ta = (onehot.T @ a @ onehot) / np.outer(size, size)
    np.fill_diagonal(ta, 1.0)
    return pd.DataFrame(ta, index=tiles["tile"], columns=tiles["tile"])


def neighbour_sets(layout):
    """Tiles touching each tile (4-neighbourhood on the grid)."""
    cell = {(r, c): t for t, r, c in zip(layout["tile"], layout["row"], layout["col"])}
    out = {}
    for (r, c), t in cell.items():
        for step in ((r + 1, c), (r, c + 1), (r - 1, c), (r, c - 1)):
            u = cell.get(step)
            if u is not None and u != t:
                out.setdefault(t, set()).add(u)
    return out


def touching_pairs(layout):
    """Distinct pairs of tiles that touch, as sorted tuples."""
    return {
        tuple(sorted((t, u))) for t, us in neighbour_sets(layout).items() for u in us
    }


def merges(members, aff, tiles):
    """Every multi-column tile with its members, provinces and inner affinity."""
    rows = []
    for t, g in members.groupby("tile"):
        if len(g) < 2:
            continue
        eps = list(g["endpoint"])
        a = np.nan_to_num(aff.loc[eps, eps].to_numpy(float), nan=0.0)
        iu = np.triu_indices(len(eps), 1)
        tp = tiles.set_index("tile").loc[t, "province"]
        for e, p in zip(g["endpoint"], g["province"]):
            rows.append(
                {
                    "tile": t,
                    "n_columns": len(g),
                    "endpoint": e,
                    "province": p,
                    "tile_province": tp,
                    "moved": p != tp,
                    "mean_affinity": a[iu].mean(),
                    "min_affinity": a[iu].min(),
                }
            )
    return pd.DataFrame(rows)


def pure_copies(members, aff, rho, tiers):
    """Pairs of columns of one model that are a transform of each other."""
    m = members.assign(model=members["endpoint"].str.split(":").str[0])
    tier = dict(zip(tiers["model_id"] + ":" + tiers["column_name"], tiers["tier"]))
    rows = []
    for model, g in m.groupby("model"):
        eps = sorted(g["endpoint"])
        for i, a in enumerate(eps):
            for b in eps[i + 1 :]:
                r, t = rho.at[a, b], aff.at[a, b]
                if (np.isfinite(r) and r >= COPY_SPEARMAN) or (
                    np.isfinite(t) and t >= COPY_TAIL
                ):
                    rows.append(
                        {
                            "model": model,
                            "a": a,
                            "b": b,
                            "abs_spearman": r,
                            "tail_affinity": t,
                            "tier_a": tier.get(a),
                            "tier_b": tier.get(b),
                        }
                    )
    df = pd.DataFrame(rows)
    if df.empty:
        return df
    # Group copies transitively, then keep one per group: the best tier, then a name without a transform
    # suffix, then the shortest name.
    parent = {}

    def find(x):
        while parent.get(x, x) != x:
            x = parent[x]
        return x

    for a, b in zip(df["a"], df["b"]):
        parent[find(a)] = find(b)
    suffixes = ("_norm", "_percentile", "_rank", "_pct", "_scaled", "_log", "_z")

    def score(e):
        col = e.split(":", 1)[1]
        return (tier.get(e, 9), any(s in col for s in suffixes), len(col), col)

    keep = {}
    for e in set(df["a"]) | set(df["b"]):
        keep.setdefault(find(e), []).append(e)
    keep = {g: min(v, key=score) for g, v in keep.items()}
    df["group_keep"] = [keep[find(a)] for a in df["a"]]
    return df


def size_factors(members, tiers):
    """Each factor of a column's weight, as in ``atlas_tiles.build_tiles``."""
    if (
        "tier_weight" in members
    ):  # one tile per column (2026-12-15): step 20 writes the terms itself
        df = members[
            [
                "endpoint",
                "tile",
                "tier",
                "tier_weight",
                "damping",
                "footprint",
                "endpoint_factor",
                "summary",
                "weight",
            ]
        ].copy()
        df["model"] = df["endpoint"].str.split(":").str[0]
        df["cluster_size"] = 1.0
        raw = (
            df["tier_weight"] * df["damping"] * df["footprint"] * df["endpoint_factor"]
        )
        df["summary_boost"] = np.where(df["summary"], df["weight"] / raw, np.nan)
        df["normaliser_and_cap"] = np.where(df["summary"], 1.0, df["weight"] / raw)
        norm = df.loc[~df["summary"], "normaliser_and_cap"].median()
        df["summary_boost"] /= norm
        df["normaliser_and_cap"] = np.where(
            df["summary"], norm, df["normaliser_and_cap"]
        )
        listed = pd.read_csv(os.path.join(config_dir, ATLAS_ENDPOINT_FACTORS_FILE))[
            "endpoint"
        ]
        df["endpoint_factor_listed"] = df["endpoint"].isin(set(listed))
        return df
    t = tiers.copy()
    t["endpoint"] = t["model_id"] + ":" + t["column_name"]
    t = t.set_index("endpoint").loc[members["endpoint"]]
    footprint = pd.read_csv(os.path.join(config_dir, ATLAS_FOOTPRINT_FILE)).set_index(
        "model_id"
    )["steps"]
    factor = pd.read_csv(
        os.path.join(config_dir, ATLAS_ENDPOINT_FACTORS_FILE)
    ).set_index("endpoint")["factor"]
    n_model = t.groupby("model_id")["model_id"].transform("size").to_numpy(float)
    size = members.groupby("tile")["tile"].transform("size").to_numpy(float)
    df = pd.DataFrame(
        {
            "endpoint": members["endpoint"].to_numpy(),
            "tile": members["tile"].to_numpy(),
            "model": t["model_id"].to_numpy(),
            "tier": t["tier"].to_numpy(),
            "tier_weight": t["tier"].map(ATLAS_TIER_WEIGHTS).to_numpy(float),
            "model_columns": n_model,
            "damping": n_model**-ATLAS_MODEL_DAMPING,
            "paper_steps": t["model_id"].map(footprint).fillna(0).to_numpy(float),
            "endpoint_factor": t.index.map(factor).fillna(1.0).to_numpy(float),
            "endpoint_factor_listed": t.index.isin(factor.index),
            "cluster_size": size,
            "weight": members["weight"].to_numpy(float),
        }
    )
    df["footprint"] = 1.0 + ATLAS_FOOTPRINT_GAIN * df["paper_steps"]
    raw = (
        df["tier_weight"]
        * df["damping"]
        * df["footprint"]
        * df["endpoint_factor"]
        / df["cluster_size"]
    )
    df["normaliser_and_cap"] = (
        df["weight"] / raw
    )  # global renormalisation times the tile cap (1 when not capped)
    return df


def size_variance(df):
    """Share of the variance of log weight carried by each factor (factors as log terms; covariances split)."""
    terms = {
        "tier": np.log(df["tier_weight"]),
        "model damping": np.log(df["damping"]),
        "paper footprint": np.log(df["footprint"]),
        "endpoint factor": np.log(df["endpoint_factor"]),
        "cluster divisor": -np.log(df["cluster_size"]),
        "summary boost": np.log(df["summary_boost"].fillna(1.0))
        if "summary_boost" in df
        else 0.0 * df["weight"],
        "cap and normaliser": np.log(df["normaliser_and_cap"]),
    }
    y = np.log(df["weight"])
    total = y.var()
    # cov(term, y) / var(y) sums to 1 over the terms: each factor's share, covariances split evenly.
    return pd.DataFrame(
        [
            {
                "factor": k,
                "share": float(np.cov(v, y)[0, 1] / total),
                "sd_log": float(v.std()),
            }
            for k, v in terms.items()
        ]
    )


def shuffle_null(layout, ta, groups, rng):
    """Neighbour affinity when tiles are shuffled among each other, within the given groups."""
    pairs = list(touching_pairs(layout))
    names = np.array(ta.index)
    m = ta.to_numpy()
    pos = {t: i for i, t in enumerate(names)}
    a = np.array([pos[p] for p, _ in pairs])
    b = np.array([pos[q] for _, q in pairs])
    out = []
    for _ in range(N_SHUFFLES):
        perm = np.arange(len(names))
        for idx in groups:
            perm[idx] = rng.permutation(perm[idx])
        out.append(m[perm[a], perm[b]].mean())
    return np.array(out)


def decay(layout, ta):
    """Mean affinity of tile pairs by the grid distance between their centres (rounded)."""
    c = layout.groupby("tile")[["row", "col"]].mean().loc[ta.index].to_numpy()
    d = np.sqrt(((c[:, None, :] - c[None, :, :]) ** 2).sum(-1))
    iu = np.triu_indices(len(c), 1)
    df = pd.DataFrame({"dist": np.round(d[iu]).astype(int), "aff": ta.to_numpy()[iu]})
    out = df.groupby("dist")["aff"].agg(["mean", "size"]).reset_index()
    return out[out["dist"] <= max(ATLAS_DECAY_MAX_DIST, 12)]


def borders(layout, ta, tiles):
    """Adjacent province pairs: affinity of the tile pairs that touch against all pairs of the two provinces."""
    prov = tiles.set_index("tile")["province"]
    country = tiles.set_index("tile")["country"]
    touch = touching_pairs(layout)
    m = ta
    rows = []
    by_pair = {}
    for t, u in touch:
        p, q = prov[t], prov[u]
        if p == q:
            continue
        by_pair.setdefault(tuple(sorted((p, q))), []).append(m.at[t, u])
    for (p, q), vals in sorted(by_pair.items()):
        tp, tq = prov.index[prov == p], prov.index[prov == q]
        allv = m.loc[tp, tq].to_numpy().ravel()
        cp, cq = country[tp[0]], country[tq[0]]
        rows.append(
            {
                "province_a": p,
                "province_b": q,
                "country_a": cp,
                "country_b": cq,
                "same_country": cp == cq,
                "touching_pairs": len(vals),
                "touching_mean": float(np.mean(vals)),
                "all_pairs_mean": float(allv.mean()),
                "lift": float(np.mean(vals) - allv.mean()),
            }
        )
    return pd.DataFrame(rows)


def province_neighbours(layout, ta, tiles):
    """For each province, the provinces most similar to it and whether they touch it on the map."""
    prov = tiles.set_index("tile")["province"]
    names = sorted(prov.unique())
    touch = {
        tuple(sorted((prov[t], prov[u])))
        for t, u in touching_pairs(layout)
        if prov[t] != prov[u]
    }
    rows = []
    for p in names:
        sims = {
            q: float(
                ta.loc[prov.index[prov == p], prov.index[prov == q]].to_numpy().mean()
            )
            for q in names
            if q != p
        }
        order = sorted(sims, key=sims.get, reverse=True)
        for rank, q in enumerate(order[:3], 1):
            rows.append(
                {
                    "province": p,
                    "rank": rank,
                    "similar": q,
                    "affinity": sims[q],
                    "touches": tuple(sorted((p, q))) in touch,
                }
            )
    return pd.DataFrame(rows)


def misplaced(members, aff):
    """Columns that agree more with another province than with their own, beyond what that province shares with all.

    For each column, the mean affinity to the columns of every province, leaving out the column's own model
    (a model's columns share a province by curation, so they would only confirm it). Some provinces agree with
    almost everything (Broad-spectrum, Helminths), so each mean is taken as a lift over that province's mean
    affinity to all columns. A column is listed when another province's lift is higher than its own
    province's; ``margin`` is the difference.
    """
    eps = list(members["endpoint"])
    a = aff.loc[eps, eps].to_numpy(float)
    a = np.nan_to_num(np.fmax(a, a.T), nan=0.0)
    model = members["endpoint"].str.split(":").str[0].to_numpy()
    prov = members["province"].to_numpy()
    names = np.unique(prov)
    off = a.copy()
    np.fill_diagonal(off, np.nan)
    level = {p: np.nanmean(off[:, prov == p]) for p in names}
    rows = []
    for i, e in enumerate(eps):
        other = model != model[i]
        means = {
            p: a[i, other & (prov == p)].mean() - level[p]
            for p in names
            if (other & (prov == p)).any()
        }
        own = means.get(prov[i], np.nan)
        best = max(means, key=means.get)
        if best == prov[i] or not np.isfinite(own):
            continue
        top = np.flatnonzero(other)[np.argsort(-a[i, other])[:5]]
        rows.append(
            {
                "endpoint": e,
                "province": prov[i],
                "own_lift": float(own),
                "best_province": best,
                "best_lift": float(means[best]),
                "margin": float(means[best] - own),
                "top_partners": "; ".join(
                    f"{eps[j]} ({prov[j]}, {a[i, j]:.2f})" for j in top
                ),
            }
        )
    df = pd.DataFrame(rows)
    return df.sort_values("margin", ascending=False) if len(df) else df


def jaccard(a, b):
    """Mean over tiles of the Jaccard index of their neighbour sets in two layouts."""
    vals = [
        len(a.get(t, set()) & b.get(t, set()))
        / max(1, len(a.get(t, set()) | b.get(t, set())))
        for t in set(a) | set(b)
        if not t.startswith("chem:")
    ]
    return float(np.mean(vals))


def main():
    rng = np.random.default_rng(RANDOM_SEED)
    pairs = os.path.join(pairs_dir, ATLAS_CORRELATIONS_FILE)
    aff, _ = load_tail_affinity(pairs, TAIL_K)
    rho, _ = load_rho(pairs)
    tiles = pd.read_csv(os.path.join(args.layout_dir, "20_tiles.csv"))
    members = pd.read_csv(os.path.join(args.layout_dir, "20_tile_members.csv"))
    # Same affinity as step 20: sparse columns re-scored on their positive compounds (cached by step 20).
    sparse_cache = os.path.join(args.layout_dir, "20_sparse_affinity.csv")
    if os.path.exists(sparse_cache):
        for r in pd.read_csv(sparse_cache).itertuples():
            aff.loc[r.endpoint_a, r.endpoint_b] = r.affinity
            aff.loc[r.endpoint_b, r.endpoint_a] = r.affinity
    # A country without provinces (Antifungal) is its own province here.
    members["province"] = members["province"].fillna(members["country"])
    tiles["province"] = tiles["province"].fillna(tiles["country"])
    layout = pd.read_csv(os.path.join(args.layout_dir, "20_atlas_layout.csv"))
    # Since 2026-12-15 the layout is in sub-cells (row and col in cells, ``size`` the sub-cell side); adjacency is
    # taken on the sub-cell grid, and distances are reported in cells.
    cell = float(layout["size"].iloc[0]) if "size" in layout else 1.0
    centres = layout.assign(row=layout["row"] + cell / 2, col=layout["col"] + cell / 2)
    layout = layout.assign(
        row=np.rint(layout["row"] / cell).astype(int),
        col=np.rint(layout["col"] / cell).astype(int),
    )
    tiers = pd.read_csv(os.path.join(config_dir, ATLAS_TIERS_FILE))
    real = layout[~layout["tile"].str.startswith("chem:")]
    ta = tile_matrix(aff, members, tiles)
    summary = {
        "columns": len(members),
        "tiles": len(tiles),
        "mixed_tiles": int(tiles["mixed"].sum()),
        "redundancy_cut": ATLAS_REDUNDANCY_AFFINITY,
    }

    mg = merges(members, aff, tiles)
    mg.round(4).to_csv(os.path.join(output_dir, "x04_merged_tiles.csv"), index=False)
    summary["multi_column_tiles"] = int(mg["tile"].nunique()) if len(mg) else 0
    summary["columns_in_multi_column_tiles"] = len(mg)
    summary["columns_moved_to_another_province"] = (
        int(mg["moved"].sum()) if len(mg) else 0
    )

    pc = pure_copies(members, aff, rho, tiers)
    pc.round(5).to_csv(os.path.join(output_dir, "x04_pure_copies.csv"), index=False)
    drop = (set(pc["a"]) | set(pc["b"])) - set(pc["group_keep"]) if len(pc) else set()
    summary["pure_copy_pairs"] = len(pc)
    summary["pure_copies_to_drop"] = len(drop)

    sf = size_factors(members, tiers)
    sf.round(5).to_csv(
        os.path.join(output_dir, "x04_tile_size_factors.csv"), index=False
    )
    sv = size_variance(sf)
    sv.round(4).to_csv(os.path.join(output_dir, "x04_size_variance.csv"), index=False)
    cells = tiles.set_index("tile")["cells"]
    summary["cells_min_max"] = [int(cells.min()), int(cells.max())]
    summary["tiles_at_one_cell"] = int((cells == 1).sum())
    summary["columns_without_endpoint_factor"] = int(
        (~sf["endpoint_factor_listed"]).sum()
    )

    obs = neighbour_affinity(real, ta)
    names = np.array(ta.index)
    prov = tiles.set_index("tile").loc[names, "province"].to_numpy()
    null_all = shuffle_null(real, ta, [np.arange(len(names))], rng)
    null_prov = shuffle_null(
        real, ta, [np.flatnonzero(prov == p) for p in np.unique(prov)], rng
    )
    arr = {
        "neighbours": obs["neighbours"],
        "baseline": obs["baseline"],
        "n_pairs": obs["n_pairs"],
        "null_all_mean": float(null_all.mean()),
        "null_all_p95": float(np.quantile(null_all, 0.95)),
        "null_province_mean": float(null_prov.mean()),
        "null_province_p95": float(np.quantile(null_prov, 0.95)),
        "z_within_province": float(
            (obs["neighbours"] - null_prov.mean()) / null_prov.std()
        ),
    }
    np.savetxt(os.path.join(output_dir, "x04_null_within_province.txt"), null_prov)

    if not args.no_reruns:
        s20 = load_step20()
        base_nb = neighbour_sets(layout)
        own, _, _ = s20.atlas_layout(tiles.drop(columns="cells"), ta)
        arr["jaccard_rerun_vs_file"] = jaccard(
            base_nb, neighbour_sets(own)
        )  # sanity: about 1 if nothing changed
        for i in range(N_NOISE):
            noise = rng.uniform(1 - NOISE, 1 + NOISE, ta.shape)
            noisy = ta * np.triu(noise) + ta * np.triu(noise, 1).T
            lay, _, _ = s20.atlas_layout(tiles.drop(columns="cells"), noisy.clip(0, 1))
            arr[f"jaccard_noise_{i + 1}"] = jaccard(
                neighbour_sets(own), neighbour_sets(lay)
            )
        lay, _, _ = s20.atlas_layout(
            tiles.drop(columns="cells"), tile_matrix(rho, members, tiles)
        )
        arr["jaccard_spearman"] = jaccard(neighbour_sets(own), neighbour_sets(lay))
        arr["neighbours_spearman_layout_tail_affinity"] = neighbour_affinity(
            lay[~lay["tile"].str.startswith("chem:")], ta
        )["neighbours"]
    pd.DataFrame([arr]).round(4).to_csv(
        os.path.join(output_dir, "x04_arrangement.csv"), index=False
    )
    summary.update(
        {k: (round(v, 4) if isinstance(v, float) else v) for k, v in arr.items()}
    )

    decay(centres[~centres["tile"].str.startswith("chem:")], ta).round(4).to_csv(
        os.path.join(output_dir, "x04_decay.csv"), index=False
    )
    bd = borders(real, ta, tiles)
    bd.round(4).to_csv(os.path.join(output_dir, "x04_borders.csv"), index=False)
    summary["border_pairs"] = len(bd)
    summary["border_pairs_positive_lift"] = int((bd["lift"] > 0).sum())
    pn = province_neighbours(real, ta, tiles)
    pn.round(4).to_csv(
        os.path.join(output_dir, "x04_province_neighbours.csv"), index=False
    )
    summary["most_similar_province_touches"] = int(
        pn.loc[pn["rank"] == 1, "touches"].sum()
    )
    summary["provinces"] = int(pn["province"].nunique())

    mp = misplaced(members, aff)
    mp.round(3).to_csv(os.path.join(output_dir, "x04_misplaced.csv"), index=False)
    summary["misplaced_columns"] = len(mp)
    summary["misplaced_margin_over_0.1"] = (
        int((mp["margin"] > 0.1).sum()) if len(mp) else 0
    )
    with open(os.path.join(output_dir, "x04_summary.json"), "w") as f:
        json.dump(summary, f, indent=1)
    print(json.dumps(summary, indent=1))


if __name__ == "__main__":
    main()

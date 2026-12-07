"""Pair statistics of every pair of cached endpoints on the reference library, for a job array.

Second stage of the endpoint-correlation analysis, after 18_endpoint_cache.py. Every unordered
pair of cached endpoints is compared once (never an endpoint with itself; pairs within one model
included). Only compounds with a value in both endpoints count; no endpoint and no compound is
filtered out. "Top" always means the largest values. For each pair:

- Pearson and Spearman correlations (empty when either endpoint is constant);
- for each top size k in TOP_KS: the overlaps of the k largest ("top") and smallest ("bottom")
  compounds of A and B; AUROC and AUPR of one endpoint's values scoring the other's top or bottom
  k, in both directions (negated for the bottom, so above 0.5 means agreement); how many times
  more often than by chance the top or bottom k of one fall in the top or bottom BAND_FRACTION of
  the other; and the number of compounds tied at each k-th value.

Ties: each endpoint has one random order for its tied values (RANDOM_SEED and the endpoint's
file name, so it is the same in every task and run). The top k are the last k compounds of the
ranking by (value, random order) and the bottom k the first k, so a top or bottom set always has
exactly k compounds and tied ones enter it at random, independently of the other endpoint. The
rank bands of the enrichments follow the same ranking. A constant endpoint (over the compounds of
the pair) has no ranking: every number that needs its top or bottom set or band is left empty.
AUROC and AUPR need only the set of the endpoint that is scored against: the scoring endpoint may
have ties (they count one half), and a constant one gives AUROC 0.5. For a heavily tied endpoint
the sets are largely random, so its top-k numbers sit near chance; the ``tied_`` columns count
the compounds sharing each k-th value.

Steps
-----
plan       lists the pairs that have no result yet and splits them into batches of --batch-size
           pairs (the last one may be smaller): one array task each, at most MAX_BATCHES
run        computes one batch and writes one CSV for it
slim       writes endpoint_pairs_slim.csv.gz (the columns step 20 reads) from the merged matrix
validate   checks random and edge-case pairs against a plain reference implementation

Running ``plan`` again after a failure, or after new endpoints are cached, schedules only the
pairs that are in no result CSV. A pair is identified by model, model version and endpoint name.
If the values of a model change without a new version, delete its result CSVs.

All result CSVs have the same header and no pair is in two of them, so they are joined by keeping
one header, e.g.  awk 'FNR > 1 || NR == 1' output/19_endpoint_pairs/*.csv > pairs.csv

The script is self-contained (numpy and pandas; scipy and scikit-learn only for ``validate``), so
it can be copied to a cluster together with the endpoint cache.

Usage
-----
    python 19_endpoint_pairs.py validate --n 10
    python 19_endpoint_pairs.py plan
    python 19_endpoint_pairs.py run --batch 0 --workers 8

All steps accept --cache-dir; plan and run also --work-dir and --output-dir.

Output
------
tmp/endpoint_pairs/plan/                            (batches still to compute)
output/19_endpoint_pairs/pairs_<plan>_<batch>.csv   (one per batch, one row per pair)
"""

import os

# One thread per process: the parallelism is across processes (set before numpy is imported).
for _var in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ.setdefault(_var, "1")

import argparse
import glob
import hashlib
import json
import math
import multiprocessing
import socket
import sys
import time
from concurrent.futures import ProcessPoolExecutor, ThreadPoolExecutor

import numpy as np
import pandas as pd

# Kept here, not in src/default.py, so the script runs on its own on a cluster.
TOP_KS = (100, 1_000, 10_000, 100_000)
BAND_FRACTION = 0.01
RANDOM_SEED = 42
BATCH_SIZE = 10_000
MAX_BATCHES = 1_000
# Pairs are ordered by blocks of this many endpoints, so a batch touches few endpoints.
TILE = 100

SIDES = ("top", "bottom")
DIRECTIONS = (("a", "b", "a_to_b"), ("b", "a", "b_to_a"))

root = os.path.dirname(os.path.abspath(__file__))
default_cache_dir = os.path.join(
    root, "..", "data", "processed", "isaura_endpoint_cache"
)
default_work_dir = os.path.join(root, "..", "tmp", "endpoint_pairs")
default_output_dir = os.path.join(root, "..", "output", "19_endpoint_pairs")


def result_columns() -> list[str]:
    """Names of the statistics of one pair, in the order they are stored."""
    cols = ["n_both", "pearson", "spearman", "band_size"]
    for k in TOP_KS:
        cols.append(f"prevalence_k{k}")
        cols += [f"overlap_{a}_{b}_k{k}" for a in SIDES for b in SIDES]
        cols += [
            f"{metric}_{side}_{name}_k{k}"
            for side in SIDES
            for *_, name in DIRECTIONS
            for metric in ("auroc", "aupr")
        ]
        cols += [
            f"enrich_{src}_{s}_in_{dst}_{d}_k{k}"
            for src, dst, _ in DIRECTIONS
            for s in SIDES
            for d in SIDES
        ]
        cols += [f"tied_{side}_{e}_k{k}" for e in ("a", "b") for side in SIDES]
    return cols


COLUMNS = result_columns()
COLUMN_INDEX = {c: i for i, c in enumerate(COLUMNS)}


# =============================================================================
# Fast implementation
# =============================================================================
def tie_order(path: str, n: int) -> np.ndarray:
    """The endpoint's random order of the compounds, which decides how its ties are ranked.

    Seeded with RANDOM_SEED and the last two parts of the .npy path (model folder and file), so it
    does not depend on where the cache is.
    """
    name = "/".join(os.path.normpath(path).split(os.sep)[-2:])
    seed = int.from_bytes(hashlib.sha1(name.encode()).digest()[:8], "big")
    return np.random.default_rng([RANDOM_SEED, seed]).permutation(n)


def orders(values: np.ndarray, shuffle: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Compounds ranked by value, ties in the order of ``shuffle``, upwards and downwards.

    The downward order is the upward one reversed (missing values stay last in both).
    """
    asc = shuffle[np.argsort(values[shuffle], kind="stable")].astype(np.int32)
    n_valid = len(values) - int(np.isnan(values).sum())
    desc = np.concatenate([asc[:n_valid][::-1], asc[n_valid:]])
    return asc, desc


def zscore(v: np.ndarray) -> np.ndarray:
    return (v - v.mean()) / v.std()


class Ranked:
    """Ranks, top / bottom sets and z-scores of one endpoint over a given set of compounds.

    Everything a pair needs from one side. For endpoints without gaps it is computed once and
    reused with every partner; otherwise it is recomputed on the compounds the pair shares.
    """

    def __init__(self, x: np.ndarray, asc: np.ndarray, desc: np.ndarray):
        m = len(x)
        self.m = m
        sorted_x = x[asc]
        new_group = np.ones(m, dtype=bool)
        np.not_equal(sorted_x[1:], sorted_x[:-1], out=new_group[1:])
        starts = np.flatnonzero(new_group).astype(np.int32)
        ends = np.append(starts[1:], np.int32(m))
        group = np.cumsum(new_group, dtype=np.int32) - 1
        # le / ge: how many compounds have a value <= / >= each compound's value.
        self.le = np.empty(m, dtype=np.int32)
        self.le[asc] = ends[group]
        less = np.empty(m, dtype=np.int32)
        less[asc] = starts[group]
        self.ge = m - less
        self.constant = len(starts) < 2
        self.z = self.zr = None
        if not self.constant:
            self.z = zscore(x)
            self.zr = zscore((less + 1 + self.le) / 2.0)  # mid-ranks (ties averaged)
        self.band = max(1, math.ceil(BAND_FRACTION * m))
        ends_of = {"top": desc, "bottom": asc}
        # Sets are stored sorted by compound index: only membership matters, and it reads faster.
        self.bands = {s: np.sort(ends_of[s][: self.band]) for s in SIDES}
        self.sets = {
            (s, k): np.sort(ends_of[s][:k]) for s in SIDES for k in TOP_KS if k < m
        }
        self.tied = {}
        for s in SIDES:
            for k in TOP_KS:
                if k < m:
                    cutoff = ends_of[s][k - 1]
                    self.tied[(s, k)] = int(self.le[cutoff]) + int(self.ge[cutoff]) - m


class Endpoint:
    """One cached endpoint: values on disk, orders in memory, and its Ranked if without gaps."""

    def __init__(self, path: str):
        self.values = np.load(path, mmap_mode="r")
        x = np.array(self.values, dtype=np.float64)
        self.present = ~np.isnan(x)
        self.complete = bool(self.present.all())
        self.asc, self.desc = orders(x, tie_order(path, len(x)))
        self.full = Ranked(x, self.asc, self.desc) if self.complete else None

    def restricted(self, shared: np.ndarray, position: np.ndarray) -> Ranked:
        """Ranked over the shared compounds only, in their own coordinates."""
        x = np.array(self.values[shared], dtype=np.float64)
        asc = position[self.asc[shared[self.asc]]]
        desc = position[self.desc[shared[self.desc]]]
        return Ranked(x, asc, desc)


def auc_ap(positives: np.ndarray, score: Ranked, side: str) -> tuple[float, float]:
    """AUROC and AUPR of ``score`` (negated for the bottom) for the positive compounds.

    AUROC from the mid-ranks (Mann-Whitney U, ties count one half) and AUPR as scikit-learn's
    average precision (one step per distinct score).
    """
    m, npos = score.m, len(positives)
    le, ge = score.le[positives], score.ge[positives]
    mid_sum = (
        npos * (m + 1) - int(ge.sum(dtype=np.int64)) + int(le.sum(dtype=np.int64))
    ) / 2
    if side == "bottom":
        mid_sum = npos * (m + 1) - mid_sum
    auroc = (mid_sum - npos * (npos + 1) / 2) / (npos * (m - npos))
    above = np.sort(
        le if side == "bottom" else ge
    )  # compounds scoring at least as well
    last = np.append(np.flatnonzero(above[1:] != above[:-1]), npos - 1)
    cumulative = last + 1
    counts = np.diff(cumulative, prepend=0)
    aupr = float(np.dot(counts / npos, cumulative / above[last]))
    return float(auroc), aupr


def compare(ra: Ranked, rb: Ranked, mask: np.ndarray) -> np.ndarray:
    """All statistics of a pair, ordered as COLUMNS. ``mask`` is an all-False scratch array."""
    m = ra.m
    out = np.full(len(COLUMNS), np.nan)

    def put(name, value):
        out[COLUMN_INDEX[name]] = value

    put("n_both", m)
    put("band_size", ra.band)
    if not (ra.constant or rb.constant):
        put("pearson", float(np.dot(ra.z, rb.z)) / m)
        put("spearman", float(np.dot(ra.zr, rb.zr)) / m)
    ranked = {"a": ra, "b": rb}
    chance = ra.band / m
    for k in TOP_KS:
        put(f"prevalence_k{k}", k / m)
        if k >= m:
            continue
        if not (ra.constant or rb.constant):
            for sb in SIDES:
                mask[rb.sets[(sb, k)]] = True
                for sa in SIDES:
                    hits = np.count_nonzero(mask[ra.sets[(sa, k)]])
                    put(f"overlap_{sa}_{sb}_k{k}", hits / k)
                mask[rb.sets[(sb, k)]] = False
        for src, dst, name in DIRECTIONS:
            source, target = ranked[src], ranked[dst]
            if source.constant:
                continue
            for side in SIDES:
                auroc, aupr = auc_ap(source.sets[(side, k)], target, side)
                put(f"auroc_{side}_{name}_k{k}", auroc)
                put(f"aupr_{side}_{name}_k{k}", aupr)
            if target.constant:
                continue
            for d in SIDES:
                mask[target.bands[d]] = True
                for sd in SIDES:
                    hit = np.count_nonzero(mask[source.sets[(sd, k)]]) / k
                    put(f"enrich_{src}_{sd}_in_{dst}_{d}_k{k}", hit / chance)
                mask[target.bands[d]] = False
        for e, r in ranked.items():
            for side in SIDES:
                put(f"tied_{side}_{e}_k{k}", r.tied[(side, k)])
    return out


def compare_endpoints(a: Endpoint, b: Endpoint, mask: np.ndarray) -> np.ndarray:
    """Statistics of two endpoints over the compounds where both have a value."""
    if a.complete and b.complete:
        return compare(a.full, b.full, mask)
    shared = a.present & b.present
    if shared.sum() < 2:
        out = np.full(len(COLUMNS), np.nan)
        out[COLUMN_INDEX["n_both"]] = shared.sum()
        return out
    position = (np.cumsum(shared) - 1).astype(np.int32)
    return compare(a.restricted(shared, position), b.restricted(shared, position), mask)


# =============================================================================
# Endpoints, results and plan
# =============================================================================
def endpoint_table(cache_dir: str) -> pd.DataFrame:
    """The cached endpoints, indexed by ``<model>_<version>:<endpoint>`` and sorted by it."""
    path = os.path.join(cache_dir, "endpoints_all.csv")
    if not os.path.exists(path):
        sys.exit(f"ERROR: {path} not found. Run 18_endpoint_cache.py first.")
    table = pd.read_csv(path, keep_default_na=False, na_values=[""])
    table = table[table["use"].astype(str) == "True"].copy()
    if "file" not in table or table["file"].isna().any():
        sys.exit(
            "ERROR: some used endpoints are not cached. Run 18_endpoint_cache.py first."
        )
    table["id"] = table["model_id"] + "_" + table["version"] + ":" + table["endpoint"]
    if table["id"].duplicated().any():
        sys.exit("ERROR: repeated endpoint ids in the table")
    return table.set_index("id").sort_index()


def save_npz(path: str, **arrays) -> None:
    """Save under a temporary name first, so an interrupted job never leaves half a file."""
    tmp = f"{path[:-4]}.{socket.gethostname()}.{os.getpid()}.partial.npz"
    np.savez(tmp, **arrays)
    os.replace(tmp, path)


INTEGER_PREFIXES = ("n_both", "band_size", "tied_")
META = ["endpoint", "model", "version", "n", "constant"]
HEADER = [f"{c}_{side}" for side in ("a", "b") for c in META] + ["same_model", *COLUMNS]


def result_files(output_dir: str) -> list[str]:
    return sorted(glob.glob(os.path.join(output_dir, "pairs_*.csv")))


def done_pairs(output_dir: str, index_of: dict) -> np.ndarray:
    """Boolean matrix [i, j], i < j, of the current pairs that are already in a result CSV."""
    n = len(index_of)
    done = np.zeros((n, n), dtype=bool)
    for path in result_files(output_dir):
        if pd.read_csv(path, nrows=0).columns.tolist() != HEADER:
            sys.exit(f"ERROR: {path} holds different columns; use another --output-dir")
        cols = [f"{c}_{side}" for side in ("a", "b") for c in META[:3]]
        df = pd.read_csv(path, usecols=cols, dtype=str)
        sides = []
        for side in ("a", "b"):
            name = df[f"endpoint_{side}"].str.split(":", n=1).str[1]
            ids = df[f"model_{side}"] + "_" + df[f"version_{side}"] + ":" + name
            sides.append(ids.map(index_of).fillna(-1).to_numpy().astype(np.int64))
        a, b = sides
        known = (a >= 0) & (b >= 0)
        done[np.minimum(a, b)[known], np.maximum(a, b)[known]] = True
    return done


def order_pairs(i: np.ndarray, j: np.ndarray, n: int) -> np.ndarray:
    """Order pairs by blocks of endpoints, so that consecutive pairs share endpoints.

    Endpoints with most missing pairs are put first, so newly added endpoints end up together.
    """
    pending = np.bincount(i, minlength=n) + np.bincount(j, minlength=n)
    rank = np.empty(n, dtype=np.int64)
    rank[np.argsort(-pending, kind="stable")] = np.arange(n)
    tiles = rank // TILE
    lo, hi = np.minimum(tiles[i], tiles[j]), np.maximum(tiles[i], tiles[j])
    return np.lexsort((j, i, hi, lo))


def plan(args) -> None:
    table = endpoint_table(args.cache_dir)
    ids = table.index.tolist()
    n = len(ids)
    index_of = {e: k for k, e in enumerate(ids)}
    plan_dir = os.path.join(args.work_dir, "plan")
    os.makedirs(plan_dir, exist_ok=True)

    done = done_pairs(args.output_dir, index_of)
    i, j = np.nonzero(np.triu(~done, k=1))
    total = n * (n - 1) // 2
    print(
        f"{n:,} endpoints, {total:,} pairs: {total - len(i):,} done, {len(i):,} to compute"
    )

    n_batches = math.ceil(len(i) / args.batch_size)
    if n_batches > MAX_BATCHES:
        sys.exit(
            f"ERROR: {n_batches} batches, more than {MAX_BATCHES}; raise --batch-size"
        )
    for old in glob.glob(os.path.join(plan_dir, "batch_*.npz")):
        os.remove(old)
    digest = hashlib.sha1("\n".join(ids).encode())
    digest.update(i.tobytes() + j.tobytes())
    meta = {
        "plan_id": digest.hexdigest()[:10],
        "n_batches": n_batches,
        "n_pairs": len(i),
    }

    if n_batches:
        n_library = len(
            np.load(os.path.join(args.cache_dir, table["file"].iloc[0]), mmap_mode="r")
        )
        columns = {
            "endpoint": (table["model_id"] + ":" + table["endpoint"]).to_numpy(str),
            "model": table["model_id"].to_numpy(str),
            "version": table["version"].to_numpy(str),
            "n": n_library - table["n_missing"].to_numpy().astype(int),
            "constant": table["n_distinct"].to_numpy().astype(int) <= 1,
            "files": table["file"].to_numpy(str),
        }
        order = order_pairs(i, j, n)
    most = 0
    for k in range(n_batches):
        batch = order[k * args.batch_size : (k + 1) * args.batch_size]
        a, b = i[batch], j[batch]
        used, inverse = np.unique(np.concatenate([a, b]), return_inverse=True)
        most = max(most, len(used))
        save_npz(
            os.path.join(plan_dir, f"batch_{k:04d}.npz"),
            a=inverse[: len(a)].astype(np.int32),
            b=inverse[len(a) :].astype(np.int32),
            plan_id=np.array(meta["plan_id"]),
            **{name: values[used] for name, values in columns.items()},
        )
    with open(os.path.join(plan_dir, "plan.json"), "w") as f:
        json.dump(meta, f)
    if n_batches:
        print(
            f"{n_batches} batches of {args.batch_size:,} pairs (the last one "
            f"{len(i) - (n_batches - 1) * args.batch_size:,}), at most {most} endpoints "
            f"each. Array indices 0-{n_batches - 1}."
        )
    else:
        print("Nothing to compute.")


# =============================================================================
# Run one batch
# =============================================================================
# Filled by the parent before the workers are forked, so they share it without copying.
LOADED: list = []


def compute_chunk(pairs: np.ndarray) -> np.ndarray:
    """Statistics of some pairs (rows of indices into LOADED)."""
    mask = np.zeros(len(LOADED[pairs[0, 0]].present), dtype=bool)
    return np.array([compare_endpoints(LOADED[a], LOADED[b], mask) for a, b in pairs])


def run(args) -> None:
    global LOADED
    plan_dir = os.path.join(args.work_dir, "plan")
    path = os.path.join(plan_dir, f"batch_{args.batch:04d}.npz")
    if not os.path.exists(path):
        print(f"No batch {args.batch} in {plan_dir}; nothing to do.")
        return
    with np.load(path) as z:
        batch = {name: z[name] for name in z.files}
    pairs = np.column_stack([batch["a"], batch["b"]])
    os.makedirs(args.output_dir, exist_ok=True)
    out = os.path.join(
        args.output_dir, f"pairs_{batch['plan_id']}_{args.batch:04d}.csv"
    )
    if os.path.exists(out):
        print(f"Batch {args.batch}: already done ({out}).")
        return

    began = time.time()
    files = batch["files"].tolist()
    with ThreadPoolExecutor(args.workers) as pool:
        LOADED = list(
            pool.map(lambda f: Endpoint(os.path.join(args.cache_dir, f)), files)
        )
    print(
        f"Batch {args.batch}: {len(pairs):,} pairs, {len(files)} endpoints loaded in "
        f"{time.time() - began:.0f}s, {args.workers} workers",
        flush=True,
    )

    context = multiprocessing.get_context("fork")
    step = max(1, len(pairs) // (args.workers * 20))
    pieces = [pairs[s : s + step] for s in range(0, len(pairs), step)]
    results, done, began = [], 0, time.time()
    with ProcessPoolExecutor(args.workers, mp_context=context) as pool:
        for k, data in enumerate(pool.map(compute_chunk, pieces), 1):
            results.append(data)
            done += len(data)
            if k % args.workers == 0 or k == len(pieces):
                rate = done / (time.time() - began)
                print(
                    f"  {done:,}/{len(pairs):,} pairs, {rate:.0f} pairs/s", flush=True
                )

    stats = pd.DataFrame(np.vstack(results), columns=COLUMNS)
    integers = [c for c in COLUMNS if c.startswith(INTEGER_PREFIXES)]
    stats[integers] = stats[integers].astype("Int64")
    head = pd.DataFrame(
        {
            f"{name}_{side}": batch[name][batch[side]]
            for side in ("a", "b")
            for name in META
        }
    )
    head["same_model"] = head["model_a"] == head["model_b"]
    # Written under a temporary name first, so an interrupted task leaves no half file behind.
    tmp = f"{out}.{socket.gethostname()}.{os.getpid()}.partial"
    pd.concat([head, stats], axis=1).to_csv(tmp, index=False)
    os.replace(tmp, out)
    print(f"{len(pairs):,} pairs -> {out}")


# =============================================================================
# Reference implementation and validation
# =============================================================================
def reference(
    x: np.ndarray, y: np.ndarray, shuffle_x: np.ndarray, shuffle_y: np.ndarray
) -> np.ndarray:
    """The same statistics, written plainly with scipy and scikit-learn (slow)."""
    from scipy import stats
    from sklearn.metrics import average_precision_score, roc_auc_score

    both = ~(np.isnan(x) | np.isnan(y))
    values = {"a": x[both], "b": y[both]}
    n = int(both.sum())
    out = dict.fromkeys(COLUMNS, np.nan)
    band = max(1, math.ceil(BAND_FRACTION * n))
    out["n_both"], out["band_size"] = n, band
    if np.ptp(values["a"]) > 0 and np.ptp(values["b"]) > 0:
        out["pearson"] = stats.pearsonr(values["a"], values["b"])[0]
        out["spearman"] = stats.spearmanr(values["a"], values["b"])[0]
    order = {}
    for e, shuffle in (("a", shuffle_x), ("b", shuffle_y)):
        priority = np.empty(len(shuffle), dtype=np.int64)
        priority[shuffle] = np.arange(len(shuffle))
        ranking = np.lexsort((priority[both], values[e]))  # by value, ties by priority
        order[(e, "bottom")] = ranking
        order[(e, "top")] = ranking[::-1]

    constant = {e: np.ptp(v) == 0 for e, v in values.items()}

    for k in TOP_KS:
        out[f"prevalence_k{k}"] = k / n
        if k >= n:
            continue
        chosen = {key: idx[:k] for key, idx in order.items()}
        sets = {key: set(idx.tolist()) for key, idx in chosen.items()}
        for sa in SIDES:
            for sb in SIDES:
                if not (constant["a"] or constant["b"]):
                    shared = sets[("a", sa)] & sets[("b", sb)]
                    out[f"overlap_{sa}_{sb}_k{k}"] = len(shared) / k
        for src, dst, name in DIRECTIONS:
            for side in SIDES:
                if constant[src]:
                    continue
                labels = np.zeros(n, dtype=int)
                labels[chosen[(src, side)]] = 1
                score = values[dst] if side == "top" else -values[dst]
                out[f"auroc_{side}_{name}_k{k}"] = roc_auc_score(labels, score)
                out[f"aupr_{side}_{name}_k{k}"] = average_precision_score(labels, score)
            for d in SIDES:
                in_band = np.zeros(n, dtype=bool)
                in_band[order[(dst, d)][:band]] = True
                for sd in SIDES:
                    if not (constant[src] or constant[dst]):
                        hit = in_band[chosen[(src, sd)]].mean()
                        out[f"enrich_{src}_{sd}_in_{dst}_{d}_k{k}"] = hit / (band / n)
        for e in ("a", "b"):
            for side in SIDES:
                cutoff = values[e][order[(e, side)][k - 1]]
                out[f"tied_{side}_{e}_k{k}"] = int((values[e] == cutoff).sum())
    return np.array([out[c] for c in COLUMNS], dtype=float)


def validate(args) -> None:
    table = endpoint_table(args.cache_dir)
    rng = np.random.default_rng(RANDOM_SEED)
    ids = table.index.to_numpy()
    pairs = [tuple(rng.choice(ids, 2, replace=False)) for _ in range(args.n)]
    # Edge cases: a constant endpoint, a two-valued one, and the endpoints with most gaps.
    n_distinct = table["n_distinct"].astype(int)
    gaps = table["n_missing"].astype(int).sort_values(ascending=False)
    for special in (
        table.index[n_distinct <= 1][:1],
        table.index[n_distinct == 2][:1],
        gaps[gaps > 0].index[:1],
    ):
        for e in special:
            pairs.append((e, rng.choice(ids[ids != e])))
    if (gaps > 0).sum() > 1:
        pairs.append((gaps.index[0], gaps.index[1]))
    for group in (table.index[n_distinct <= 1], table.index[n_distinct == 2]):
        if len(group) > 1:
            pairs.append((group[0], group[-1]))

    worst = 0.0
    for a, b in pairs:
        ea, eb = (
            Endpoint(os.path.join(args.cache_dir, table.at[e, "file"])) for e in (a, b)
        )
        mask = np.zeros(len(ea.present), dtype=bool)
        began = time.time()
        fast = compare_endpoints(ea, eb, mask)
        t_fast = time.time() - began
        began = time.time()
        x, y = (np.array(e.values, dtype=np.float64) for e in (ea, eb))
        shuffles = [
            tie_order(os.path.join(args.cache_dir, table.at[e, "file"]), len(x))
            for e in (a, b)
        ]
        slow = reference(x, y, *shuffles)
        t_slow = time.time() - began
        both_empty = np.isnan(fast) & np.isnan(slow)
        diff = np.where(both_empty, 0.0, np.abs(fast - slow))
        diff = np.where(np.isnan(diff), np.inf, diff)  # empty in one of the two only
        worst = max(worst, float(diff.max()))
        print(
            f"  {a} / {b}: max |difference| {diff.max():.1e} "
            f"({COLUMNS[int(diff.argmax())]}); fast {t_fast:.3f}s, reference {t_slow:.1f}s",
            flush=True,
        )
    print(f"validated {len(pairs)} pairs; largest difference {worst:.1e}")
    sys.exit(0 if worst < 1e-9 else 1)


#: Columns of the full matrix kept in the slim file that step 20 reads (|Spearman| and the top-10,000
#: enrichment), plus the pair keys, the model versions and the constant-endpoint flags. Nothing is filtered.
#: (The versions were dropped by the first slim file, 2026-12-01; kept since 2026-12-05.)
SLIM_COLUMNS = [
    "endpoint_a", "model_a", "version_a", "endpoint_b", "model_b", "version_b", "constant_a", "constant_b",
    "spearman", "prevalence_k10000", "enrich_a_top_in_b_top_k10000", "enrich_b_top_in_a_top_k10000",
]


def slim(args) -> None:
    """Write endpoint_pairs_slim.csv.gz (the columns step 20 reads) from endpoint_pairs_all.csv.gz.

    Folded in from tools/slim_endpoint_pairs.py (2026-12-05); run by the ``merge`` job after the join.
    Every pair is kept. A constant ``kind`` of ``original`` is written on both sides, so step 20's loader
    reads this file like the earlier one that told PCA components from original outputs.
    """
    src = os.path.join(args.output_dir, "endpoint_pairs_all.csv.gz")
    dst = os.path.join(args.output_dir, "endpoint_pairs_slim.csv.gz")
    df = pd.read_csv(src, usecols=SLIM_COLUMNS)
    df.insert(2, "kind_a", "original")
    df.insert(5, "kind_b", "original")
    df.to_csv(dst, index=False, float_format="%.6g")
    endpoints = len(set(df["endpoint_a"]) | set(df["endpoint_b"]))
    print(f"{len(df)} pairs, {endpoints} endpoints -> {dst}")


def available_cpus() -> int:
    """CPUs this process may use: the affinity set on Linux (a SLURM task), else the machine's count."""
    if hasattr(os, "sched_getaffinity"):
        return len(os.sched_getaffinity(0))
    return os.cpu_count() or 1


def main() -> None:
    parser = argparse.ArgumentParser(description="Pair statistics of cached endpoints.")
    common = argparse.ArgumentParser(add_help=False)
    common.add_argument("--cache-dir", default=default_cache_dir)
    folders = argparse.ArgumentParser(add_help=False)
    folders.add_argument("--work-dir", default=default_work_dir)
    folders.add_argument("--output-dir", default=default_output_dir)
    steps = parser.add_subparsers(dest="step", required=True)
    p = steps.add_parser("plan", parents=[common, folders])
    p.add_argument("--batch-size", type=int, default=BATCH_SIZE)
    p = steps.add_parser("run", parents=[common, folders])
    p.add_argument("--batch", type=int, required=True)
    p.add_argument("--workers", type=int, default=available_cpus())
    p = steps.add_parser("validate", parents=[common])
    p.add_argument("--n", type=int, default=10)
    steps.add_parser("slim", parents=[folders])
    args = parser.parse_args()
    {"plan": plan, "run": run, "validate": validate, "slim": slim}[args.step](args)


if __name__ == "__main__":
    main()

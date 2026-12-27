"""Nearest neighbours of a fixed compound sample under each Representation model.

Draws ``X06_N_QUERIES`` compounds from the reference library (``RANDOM_SEED``, the same sample for
every model) and, for each model, finds every query's ``X06_K_NEIGHBOURS`` nearest library compounds
over all 1,355,109, excluding the query itself. Feeds step x07, which compares models by how many
neighbours they share.

The predictions are streamed from cloud Isaura in batches and never written to disk: each batch is
merged into an exact running top-k list and discarded (``src/representation_knn.py``). The query
rows are read first, so the scaling of ``euclidean_z`` models is fitted on the query sample.

Distance per model comes from ``config/representation_metrics.csv`` (tanimoto | cosine |
euclidean_z). Ties are broken by lower library index, so results are reproducible.

Missing values: a library compound with any non-finite output is never a neighbour; a query with
any non-finite output gets an empty list (index ``MISSING_INDEX``, distance inf). Both are counted in
the model's QC file, not dropped silently.

Usage
-----
    python x06_representation_neighbours.py --models eos19dk eos4wt0   # these models
    python x06_representation_neighbours.py --all                      # every model in the config
    python x06_representation_neighbours.py --all --refresh            # recompute existing results

Run with at most 4 cores (``taskset -c 0-3``) and ``--threads`` to match (default 4).

Outputs
-------
    output/x06_representation_neighbours/queries.csv             query row, library index, SMILES
    output/x06_representation_neighbours/{model}_{vN}_nn.npy      uint8, queries x k library indices packed
                                                                  to 21 bits each, rank order kept
                                                                  (representation_knn.unpack_indices)
    output/x06_representation_neighbours/{model}_{vN}_dist.npz    float16 queries x k distances (key "dist")
    output/x06_representation_neighbours/{model}_{vN}_qc.json     counts, metric, timings: Isaura download
                                                                  (overlapped with compute), idle waiting,
                                                                  compute, and download speed
"""

import argparse
import json
import os
import sys

parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
group = parser.add_mutually_exclusive_group(required=True)
group.add_argument("--models", nargs="+", help="Model IDs to run (must be in the metric config).")
group.add_argument("--all", action="store_true", help="Run every model in the metric config.")
parser.add_argument("--refresh", action="store_true", help="Recompute models that already have results.")
parser.add_argument("--batch-size", type=int, default=50000, help="Library rows per streamed batch.")
parser.add_argument("--query-block", type=int, default=500, help="Queries per distance block (memory).")
parser.add_argument("--threads", type=int, default=4, help="Parallel query-block threads.")
args = parser.parse_args()

# Query blocks run in ``--threads`` parallel threads (numpy releases the GIL in the heavy calls), each
# with single-threaded BLAS: element-wise work and the top-k merge are single-core in numpy, so
# threading over blocks is what uses all the cores. BLAS reads these at import, before numpy loads.
for var in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ[var] = "1"

import queue
import tempfile
import threading
import time
from concurrent.futures import ThreadPoolExecutor

import numpy as np
import pandas as pd

root = os.path.dirname(os.path.abspath(__file__))
sys.path.append(os.path.join(root, "..", "src"))

from airtable_utils import load_airtable_metadata, prediction_version
from default import (
    RANDOM_SEED,
    REPRESENTATION_METRICS_FILE,
    X06_K_NEIGHBOURS,
    X06_N_QUERIES,
)
from isaura_utils import download_from_isaura, stored_bytes, stream_from_isaura
from representation_knn import (
    MISSING_INDEX,
    TopK,
    Transform,
    distances,
    pack_indices,
    sample_queries,
)

NAME = "x06_representation_neighbours"
config_dir = os.path.join(root, "..", "config")
library_path = os.path.join(root, "..", "data", "raw", "compound_lists", "reference_library_smiles.csv")
output_dir = os.path.join(root, "..", "output", NAME)
tmp_dir = os.path.join(root, "..", "tmp")
os.makedirs(output_dir, exist_ok=True)
os.makedirs(tmp_dir, exist_ok=True)
queries_path = os.path.join(output_dir, "queries.csv")

ID_COLUMNS = ("key", "input")


def load_queries(library: pd.DataFrame) -> pd.DataFrame:
    """The query sample; drawn once and written to ``queries.csv``, then checked on every run."""
    idx = sample_queries(len(library), X06_N_QUERIES, RANDOM_SEED)
    queries = pd.DataFrame({"query": np.arange(len(idx)), "library_index": idx,
                            "input": library["input"].to_numpy()[idx]})
    if os.path.exists(queries_path):
        saved = pd.read_csv(queries_path)
        if not saved.equals(queries):
            sys.exit(f"{queries_path} does not match the sample drawn now (library or seed changed). "
                     "Move it away to start over.")
    else:
        queries.to_csv(queries_path, index=False)
    return queries


class Prefetch:
    """Run a generator in a background thread, keeping at most one batch ready ahead.

    ``busy`` accumulates the time spent inside the generator (download and decoding), so it can
    be reported apart from the time the main loop actually waited. An exception in the generator
    is re-raised by :meth:`get`.
    """

    def __init__(self, generator):
        self.queue = queue.Queue(maxsize=1)
        self.busy = 0.0
        threading.Thread(target=self._run, args=(generator,), daemon=True).start()

    def _run(self, generator):
        try:
            while True:
                t = time.time()
                item = next(generator, None)
                self.busy += time.time() - t
                self.queue.put((item, None))
                if item is None:
                    return
        except BaseException as e:  # noqa: BLE001 — isaura exits instead of raising; pass it on
            self.queue.put((None, e))

    def get(self):
        item, error = self.queue.get()
        if error is not None:
            raise RuntimeError("Isaura stream failed") from error
        return item


def to_matrix(batch: pd.DataFrame) -> np.ndarray:
    """Model outputs of a batch as float32 (non-numeric values become NaN and are counted later)."""
    values = batch.drop(columns=[c for c in ID_COLUMNS if c in batch.columns])
    if not all(pd.api.types.is_numeric_dtype(t) for t in values.dtypes):
        values = values.apply(pd.to_numeric, errors="coerce")
    return values.to_numpy(dtype=np.float32)


def run_model(model_id: str, version: str, metric: str, library_index: pd.Index,
              queries: pd.DataFrame) -> dict:
    """Exact top-k for every query under one model; returns the QC record."""
    t0 = time.time()
    n_lib, n_q, k = len(library_index), len(queries), X06_K_NEIGHBOURS
    qc = {"model_id": model_id, "version": version, "metric": metric, "k": k,
          "n_queries": n_q, "n_library": n_lib}

    # 1. Query rows, in query order (a small exact read through a temporary CSV; Isaura's ordered
    # batched read fails on its DuckDB connection, isaura 2026-12).
    with tempfile.TemporaryDirectory(dir=tmp_dir) as d:
        in_csv = os.path.join(d, "queries.csv")
        queries[["input"]].to_csv(in_csv, index=False)
        qdf = pd.read_csv(download_from_isaura(model_id, version, in_csv, d))
    # Isaura can return a compound twice here too: keep the first copy, then align to query order.
    qc["queries_duplicated"] = int(qdf["input"].duplicated().sum())
    qdf = qdf.drop_duplicates(subset="input", keep="first").set_index("input")
    missing = ~queries["input"].isin(qdf.index)
    if missing.any():
        raise RuntimeError(f"{model_id}: {int(missing.sum())} query compounds not returned by Isaura")
    qdf = qdf.loc[queries["input"]].reset_index()
    Q = to_matrix(qdf)
    qc["n_columns"] = Q.shape[1]
    q_bad = ~np.isfinite(Q).all(axis=1)
    qc["queries_nonfinite"] = int(q_bad.sum())
    if metric == "tanimoto":
        finite = Q[np.isfinite(Q)]
        if (finite < 0).any():
            raise ValueError(f"{model_id}: tanimoto needs non-negative outputs (bits or counts)")
    transform = Transform(metric).fit(Q)
    Qt = transform.apply(Q.copy())
    qc.update(transform.qc)
    # Per-query squared norm reused by every block (tanimoto, euclidean_z; cosine rows are unit length).
    q_sq = (Qt * Qt).sum(axis=1) if metric != "cosine" else None
    qc["seconds_isaura_queries"] = round(time.time() - t0, 1)

    # 2. Stream the library and merge each batch into the running top-k.
    query_of = np.full(n_lib, -1, dtype=np.int64)  # library index -> query row (self-exclusion)
    query_of[queries["library_index"].to_numpy()] = np.arange(n_q)
    topk = TopK(n_q, k)
    seen = np.zeros(n_lib, dtype=np.int32)
    lib_bad = unmapped = 0
    blocks = [slice(s, min(s + args.query_block, n_q)) for s in range(0, n_q, args.query_block)]
    stream = stream_from_isaura(model_id, version, library_index.to_frame(name="input"),
                                batch_size=args.batch_size, ordered=False)
    t_stream, wait, i = time.time(), 0.0, 0
    pool = ThreadPoolExecutor(max_workers=args.threads)
    prefetch = Prefetch(stream)  # downloads the next batch while this one is computed
    while True:
        # `wait` = time computing stood idle for Isaura; prefetch.busy = total download + decode time.
        t = time.time()
        batch = prefetch.get()
        wait += time.time() - t
        if batch is None:
            break
        lib_idx = library_index.get_indexer(batch["input"])
        known = lib_idx >= 0
        unmapped += int((~known).sum())
        batch, lib_idx = batch[known], lib_idx[known]
        np.add.at(seen, lib_idx, 1)
        # Isaura can return a compound more than once; only its first copy is used, otherwise it
        # would fill two slots of a neighbour list. Repeats are counted and listed in the QC file.
        first = np.zeros(len(lib_idx), dtype=bool)
        first[np.unique(lib_idx, return_index=True)[1]] = True
        first &= seen[lib_idx] - np.bincount(lib_idx, minlength=n_lib)[lib_idx] == 0
        batch, lib_idx = batch[first], lib_idx[first]
        X = to_matrix(batch)
        bad = ~np.isfinite(X).all(axis=1)
        lib_bad += int(bad.sum())
        Xt = transform.apply(X)
        Xt[bad] = np.nan  # distance NaN -> inf: never a neighbour
        self_rows = query_of[lib_idx]
        lib_keys = lib_idx.astype(np.uint64)

        def merge_block(rows, Xt=Xt, self_rows=self_rows, lib_keys=lib_keys):
            D = distances(Qt[rows], Xt, metric, None if q_sq is None else q_sq[rows])
            hit = (self_rows >= rows.start) & (self_rows < rows.stop)
            D[self_rows[hit] - rows.start, np.flatnonzero(hit)] = np.inf
            topk.update(rows, D, lib_keys)  # blocks own disjoint rows, so threads never collide

        list(pool.map(merge_block, blocks))
        if i % 10 == 0:
            print(f"    batch {i:>3}: {int((seen > 0).sum()):,} compounds, {time.time() - t0:,.0f} s "
                  f"({wait:,.0f} s waiting for Isaura)", flush=True)
        i += 1
    pool.shutdown()
    qc["seconds_isaura_library"] = round(prefetch.busy, 1)
    qc["seconds_waiting_for_isaura"] = round(wait, 1)
    qc["isaura_stored_mb"] = round(stored_bytes(model_id, version) / 1e6, 1)
    qc["isaura_mb_per_second"] = round(qc["isaura_stored_mb"] / max(prefetch.busy, 1e-9), 1)
    qc["seconds_compute_library"] = round(time.time() - t_stream - wait, 1)

    qc["library_found"] = int((seen > 0).sum())
    qc["library_missing"] = int((seen == 0).sum())
    qc["library_duplicated"] = int((seen > 1).sum())
    qc["library_duplicated_indices"] = np.flatnonzero(seen > 1).tolist()[:100]
    qc["query_empty_indices"] = queries["library_index"].to_numpy()[q_bad].tolist()
    qc["library_unmapped_rows"] = unmapped
    qc["library_nonfinite"] = lib_bad

    # 3. Sorted lists; queries with non-finite outputs get empty lists.
    D, idx = topk.result()
    idx[q_bad] = MISSING_INDEX
    D[q_bad] = np.inf
    qc["empty_slots"] = int((idx == MISSING_INDEX).sum())
    qc["seconds_total"] = round(time.time() - t0, 1)
    stem = os.path.join(output_dir, f"{model_id}_{version}")
    np.save(stem + "_nn.npy", pack_indices(idx))
    np.savez_compressed(stem + "_dist.npz", dist=D.astype(np.float16))
    with open(stem + "_qc.json", "w") as f:
        json.dump(qc, f, indent=2)
    return qc


def main():
    metrics = pd.read_csv(os.path.join(config_dir, REPRESENTATION_METRICS_FILE)).set_index("model_id")["metric"]
    models = list(metrics.index) if args.all else args.models
    unknown = [m for m in models if m not in metrics.index]
    if unknown:
        sys.exit(f"Not in {REPRESENTATION_METRICS_FILE}: {unknown}")
    meta = load_airtable_metadata(verbose=False)
    library = pd.read_csv(library_path)
    library_index = pd.Index(library["input"])
    if not library_index.is_unique:
        sys.exit("The reference library has duplicate SMILES; neighbour indices would be ambiguous.")
    queries = load_queries(library)
    print(f"{len(queries):,} queries, k = {X06_K_NEIGHBOURS:,}, {len(models)} model(s)")
    failed = []
    for model_id in models:
        version = prediction_version(model_id, meta)
        if os.path.exists(os.path.join(output_dir, f"{model_id}_{version}_qc.json")) and not args.refresh:
            print(f"  {model_id} {version}: done, skipped")
            continue
        print(f"  {model_id} {version} ({metrics[model_id]})", flush=True)
        try:
            qc = run_model(model_id, version, metrics[model_id], library_index, queries)
        except (Exception, SystemExit) as e:  # noqa: BLE001 — isaura exits on errors; one bad model must not stop the run
            failed.append(model_id)
            print(f"  {model_id} {version}: FAILED: {type(e).__name__}: {e}", flush=True)
            continue
        print(f"  {model_id} {version}: {qc['library_found']:,} found, {qc['library_nonfinite']:,} "
              f"non-finite, {qc['empty_slots']:,} empty slots, {qc['seconds_total']:,.0f} s", flush=True)
    if failed:
        sys.exit(f"{len(failed)} model(s) failed: {' '.join(failed)}")


if __name__ == "__main__":
    main()

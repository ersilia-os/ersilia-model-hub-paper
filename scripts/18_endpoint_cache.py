"""List the endpoints of the numeric Annotation and Projection models and cache each as one .npy.

First stage of the endpoint-correlation analysis (see the endpoint-pair scripts that follow). It
lists every endpoint (output column) of the Ready Annotation and Projection models in the Airtable
snapshot, from the run_columns files staged by 00_download_data.py, and writes one table with a
row per endpoint. Nothing is dropped from the table: an endpoint that cannot be used says why.

An endpoint is used when both hold:

- its run_columns ``type`` is in ENDPOINT_NUMERIC_TYPES (text endpoints have no numerical
  correlation; a model with only text endpoints, such as eos6tpo and eos8a5g, is left out whole);
- the model's prediction CSV is on disk at the major version of the snapshot's release
  (00_download_data.py), lists exactly the run_columns endpoints in the same order, and was
  written after the last change to that model's predictions in Isaura (read from Isaura's object
  listing; nothing is downloaded). A CSV older than Isaura may be out of date. Exception: for the
  models of the 2026-12-19 version reset (VERSION_RESET_FILE), Isaura changes inside
  VERSION_RESET_WINDOW are the reset's copies to v1, not new predictions, so they are ignored, and a
  CSV the reset removed from Isaura is kept. Its status is "ok (version reset)", and it is used.

Models are those with Status "Ready" and Task "Annotation" or Subtask "Projection". The other
models that 00_download_data.py fetches (e.g. the physicochemical descriptors) are not part of the
analysis.

Each used endpoint is then saved as one .npy file with the values in reference-library order.
The compounds of every CSV are checked against the library (same compounds, same order) and every
value must parse as a number. Missing values are kept as NaN and no endpoint is removed. Values
are stored as float32 when that changes none of them, otherwise as float64. Value statistics of
each endpoint (missing, distinct, constant, integer-valued, minimum, maximum, share of zeros) are
added to the table. A model already cached from the same CSV is not cached again.

With --spot-check N, nothing is cached. Instead, N used models are drawn at random (RANDOM_SEED),
SPOT_CHECK_COMPOUNDS random compounds are downloaded again from Isaura for each, and their values
must equal those of the CSV on disk. Models with WIDE_MODEL_COLUMNS endpoints or more use
SPOT_CHECK_COMPOUNDS_WIDE compounds. --written-before restricts the draw to CSVs written before
a date (e.g. the ones carried over from an earlier download). Downloads are deleted after use.

Usage
-----
    python 18_endpoint_cache.py                                   # table and .npy files
    python 18_endpoint_cache.py --models eos7eos,eos3b5e          # cache only these models
    python 18_endpoint_cache.py --spot-check 12 --written-before 2026-12-01

Output
------
data/processed/isaura_endpoint_cache/endpoints_all.csv     (one row per endpoint)
data/processed/isaura_endpoint_cache/<model>_<major>/      (<endpoint>.npy files + endpoints.csv)
data/processed/isaura_endpoint_cache/spot_check.csv        (--spot-check only)
"""

import argparse
import os
import re
import shutil
import sys
import time
from concurrent.futures import ThreadPoolExecutor

import numpy as np
import pandas as pd
from isaura.manage import IsauraInspect

root = os.path.dirname(os.path.abspath(__file__))
sys.path.append(os.path.join(root, "..", "src"))

from airtable_utils import load_airtable_metadata, reflib_version
from default import (
    ENDPOINT_NUMERIC_TYPES,
    ISAURA_ENDPOINT_CACHE_SUBDIR,
    ISAURA_PREDS_SUBDIR,
    RANDOM_SEED,
    RUN_COLUMNS_HEADER,
    VERSION_RESET_FILE,
    VERSION_RESET_WINDOW,
)
from isaura_utils import download_from_isaura

run_columns_dir = os.path.join(root, "..", "data", "raw", "run_columns")
pred_dir = os.path.join(root, "..", "data", "processed", ISAURA_PREDS_SUBDIR)
cache_dir = os.path.join(root, "..", "data", "processed", ISAURA_ENDPOINT_CACHE_SUBDIR)
ref_path = os.path.join(
    root, "..", "data", "raw", "compound_lists", "reference_library_smiles.csv"
)
scratch_dir = os.path.join(root, "..", "tmp", "endpoint_cache_scratch")
spot_dir = os.path.join(root, "..", "tmp", "endpoint_spot_check")
os.makedirs(cache_dir, exist_ok=True)
table_path = os.path.join(cache_dir, "endpoints_all.csv")
reset_models = set(
    pd.read_csv(os.path.join(root, "..", "config", VERSION_RESET_FILE))["model_id"]
)
reset_start, reset_end = (pd.Timestamp(d, tz="UTC") for d in VERSION_RESET_WINDOW)

JOIN_COLUMNS = ("key", "input")
ISAURA_BUCKET = "isaura-public"
CHUNK_ROWS = 100_000
# Isaura 2.4.1 fails on small requests for models with fewer than 100 columns; requests of 200,000
# compounds or more are read another way and work.
SPOT_CHECK_COMPOUNDS = 200_000
SPOT_CHECK_COMPOUNDS_WIDE = 1_000
WIDE_MODEL_COLUMNS = 100
# Each .npy is named after its endpoint, so a name must be safe as a file name.
SAFE_FILE_NAME = re.compile(r"[A-Za-z0-9_][A-Za-z0-9_.\-]*")


def list_endpoints(meta: pd.DataFrame) -> pd.DataFrame:
    """Stack the run_columns of every Ready Annotation or Projection model, one row per endpoint.

    Parameters
    ----------
    meta : pandas.DataFrame
        The Airtable snapshot.

    Returns
    -------
    pandas.DataFrame
        Columns model_id, task, subtask, release, version, then the run_columns columns, with
        the row order of each run_columns file kept.

    Raises
    ------
    SystemExit
        If a model has no run_columns file or one with an unexpected header.
    """
    is_target = (meta["Task"] == "Annotation") | (meta["Subtask"] == "Projection")
    models = meta[(meta["Status"] == "Ready") & is_target].sort_values("Identifier")
    frames, problems = [], []
    for row in models.itertuples(index=False):
        path = os.path.join(
            run_columns_dir, f"{row.Identifier}_{row.Release}_run_columns.csv"
        )
        if not os.path.exists(path):
            problems.append(f"{row.Identifier}: {os.path.basename(path)} not found")
            continue
        # keep_default_na=False: a name or description such as "None" or "NA" must stay text.
        df = pd.read_csv(path, dtype=str, keep_default_na=False)
        if list(df.columns) != RUN_COLUMNS_HEADER:
            problems.append(f"{row.Identifier}: columns {list(df.columns)}")
            continue
        df.insert(0, "version", reflib_version(row.Identifier, meta))
        df.insert(0, "release", row.Release)
        df.insert(0, "subtask", row.Subtask)
        df.insert(0, "task", row.Task)
        df.insert(0, "model_id", row.Identifier)
        frames.append(df)
    if problems:
        sys.exit("ERROR (run 00_download_data.py first):\n  " + "\n  ".join(problems))
    return pd.concat(frames, ignore_index=True)


def csv_written(model_id: str, version: str) -> pd.Timestamp:
    """When a model's prediction CSV was written (UTC), or NaT if it is not on disk."""
    path = os.path.join(pred_dir, f"{model_id}_{version}.csv")
    if not os.path.exists(path):
        return pd.NaT
    return pd.Timestamp(os.path.getmtime(path), unit="s", tz="UTC")


def isaura_last_modified(model_id: str, version: str) -> pd.Timestamp:
    """Newest change (UTC) to any object stored in Isaura for a model at a major version.

    Only the object listing is read, nothing is downloaded. NaT if Isaura has nothing there.
    """
    times = [
        pd.Timestamp(o["LastModified"])
        for o in isaura.iter_object_meta(ISAURA_BUCKET, f"{model_id}/{version}/")
        if o.get("LastModified")
    ]
    return max(times) if times else pd.NaT


def csv_status(
    model_id: str, version: str, endpoints: list[str], written, stored
) -> str:
    """Whether a model's prediction CSV is usable.

    It must be on disk, list exactly the run_columns endpoints in the same order, and be newer
    than the last change to the model's predictions in Isaura (``written`` and ``stored``). For a
    model of the version reset, written before the reset, an Isaura change inside the reset window
    or no Isaura data at all gives "ok (version reset)" instead (see the module docstring).
    """
    path = os.path.join(pred_dir, f"{model_id}_{version}.csv")
    if not os.path.exists(path):
        return "csv missing"
    header = [c for c in pd.read_csv(path, nrows=0).columns if c not in JOIN_COLUMNS]
    if header != endpoints:
        if sorted(header) == sorted(endpoints):
            return "columns in a different order"
        return "columns differ from run_columns"
    relabelled = model_id in reset_models and written < reset_start
    if pd.isna(stored):
        return "ok (version reset)" if relabelled else "csv not in Isaura"
    if written < stored:
        if relabelled and reset_start <= stored < reset_end:
            return "ok (version reset)"
        return "csv older than Isaura"
    return "ok"


def write_csv(df: pd.DataFrame, path: str) -> None:
    """Write a CSV under a temporary name first, so a reader never sees half a file."""
    df.to_csv(path + ".partial", index=False)
    os.replace(path + ".partial", path)


def build_table() -> pd.DataFrame:
    """One row per endpoint, saying whether it is used and, if not, why."""
    global isaura
    isaura = IsauraInspect(cloud=True)
    isaura._clients(ISAURA_BUCKET)

    table = list_endpoints(load_airtable_metadata(verbose=False))
    table["numeric"] = table["type"].isin(ENDPOINT_NUMERIC_TYPES)

    pairs = list(table.groupby(["model_id", "version"], sort=False).groups)
    with ThreadPoolExecutor(6) as pool:
        stored = dict(zip(pairs, pool.map(lambda p: isaura_last_modified(*p), pairs)))
    written = {p: csv_written(*p) for p in pairs}
    status = {
        (model_id, version): csv_status(
            model_id,
            version,
            g["name"].tolist(),
            written[(model_id, version)],
            stored[(model_id, version)],
        )
        for (model_id, version), g in table.groupby(["model_id", "version"], sort=False)
    }
    keys = list(zip(table["model_id"], table["version"]))
    table["csv_written"] = [written[k] for k in keys]
    table["isaura_last_modified"] = [stored[k] for k in keys]
    table["csv_status"] = [status[k] for k in keys]
    table["repeated_name"] = table.duplicated(["model_id", "name"], keep=False)
    table["use"] = table["numeric"] & table["csv_status"].str.startswith("ok")
    return table.rename(columns={"name": "endpoint"})


def print_table_summary(table: pd.DataFrame) -> None:
    """Counts of the endpoint table, including what is not used and why."""
    status = table.drop_duplicates("model_id")["csv_status"].value_counts()
    print(
        f"{table['model_id'].nunique()} models, {len(table):,} endpoints -> "
        f"{os.path.relpath(table_path, root)}"
    )
    print(
        "Endpoint types: "
        + ", ".join(f"{k} {v}" for k, v in table["type"].value_counts().items())
    )
    print(
        "Prediction CSVs: "
        + ", ".join(f"{k} {v}" for k, v in status.items())
        + " (models)"
    )
    print(f"Endpoints to use: {int(table['use'].sum()):,} of {len(table):,}")
    for label, mask in {
        "not numeric": ~table["numeric"],
        "numeric but CSV not usable": table["numeric"]
        & ~table["csv_status"].str.startswith("ok"),
    }.items():
        models = sorted(table.loc[mask, "model_id"].unique())
        print(
            f"  {label}: {int(mask.sum())} endpoints in {len(models)} model(s) "
            f"{models if len(models) <= 15 else ''}"
        )
    if table["repeated_name"].any():
        rep = sorted(table.loc[table["repeated_name"], "model_id"].unique())
        print(f"NOTE: endpoint names repeated within a model: {rep}")


def read_library() -> np.ndarray:
    """The reference-library compounds, in their order."""
    return pd.read_csv(ref_path, usecols=["input"])["input"].to_numpy()


def iter_predictions(path: str, cols: list[str]):
    """Yield (first row, chunk) of a prediction CSV, with every endpoint parsed as a number."""
    start = 0
    for chunk in pd.read_csv(
        path,
        usecols=["input", *cols],
        dtype={c: np.float64 for c in cols},
        chunksize=CHUNK_ROWS,
    ):
        yield start, chunk
        start += len(chunk)


def read_matrix(
    path: str, cols: list[str], inputs: np.ndarray, out: np.ndarray
) -> None:
    """Fill ``out`` (rows x endpoints) from a prediction CSV, checking compounds and their order.

    Parameters
    ----------
    path : str
        Prediction CSV with columns ``key``, ``input`` and the endpoints.
    cols : list of str
        Endpoint columns, in the order of ``out``'s columns.
    inputs : numpy.ndarray
        Expected ``input`` values, in order.
    out : numpy.ndarray
        Array of shape ``(len(inputs), len(cols))`` to fill.

    Raises
    ------
    ValueError
        If the compounds differ from ``inputs``, or a value is not a number.
    """
    n_read = 0
    for start, chunk in iter_predictions(path, cols):
        stop = start + len(chunk)
        if stop > len(inputs) or not np.array_equal(
            chunk["input"].to_numpy(), inputs[start:stop]
        ):
            raise ValueError(
                f"{os.path.basename(path)}: compounds differ from the library near row {start}"
            )
        out[start:stop] = chunk[cols].to_numpy()
        n_read = stop
    if n_read != len(inputs):
        raise ValueError(
            f"{os.path.basename(path)}: {n_read:,} rows, expected {len(inputs):,}"
        )


# ---------------------------------------------------------------------------
# .npy cache
# ---------------------------------------------------------------------------
def value_stats(x: np.ndarray) -> dict:
    """Statistics of one endpoint on its own; they describe the values and filter nothing."""
    values = x[~np.isnan(x)]
    n_distinct = int(np.unique(values).size)
    return {
        "n_missing": int(len(x) - len(values)),
        "n_infinite": int(np.isinf(values).sum()),
        "n_distinct": n_distinct,
        "constant": n_distinct <= 1,
        "integer_valued": bool(len(values) and np.all(values == np.round(values))),
        "min": values.min() if len(values) else np.nan,
        "max": values.max() if len(values) else np.nan,
        "share_zero": float((values == 0).mean()) if len(values) else np.nan,
    }


def is_cached(model_id: str, version: str, cols: list[str]) -> bool:
    """Whether the cache of a model is complete and newer than its prediction CSV."""
    key = f"{model_id}_{version}"
    index = os.path.join(cache_dir, key, "endpoints.csv")
    csv = os.path.join(pred_dir, f"{key}.csv")
    if not os.path.exists(index) or os.path.getmtime(index) < os.path.getmtime(csv):
        return False
    return pd.read_csv(index, keep_default_na=False)["endpoint"].tolist() == cols


def cache_model(
    model_id: str, version: str, cols: list[str], library: np.ndarray
) -> None:
    """Write one .npy per endpoint of a model, plus an index with their value statistics.

    The CSV is streamed into a temporary matrix on disk, so memory stays low for wide models.
    The folder is built under a temporary name and renamed when complete.
    """
    unsafe = [c for c in cols if not SAFE_FILE_NAME.fullmatch(c)]
    if unsafe or len({c.lower() for c in cols}) != len(cols):
        raise ValueError(
            f"{model_id}: endpoint names not usable as file names: {unsafe or 'repeated'}"
        )
    key = f"{model_id}_{version}"
    final = os.path.join(cache_dir, key)
    partial = final + ".partial"
    matrix_path = os.path.join(scratch_dir, f"{key}.npy")
    shutil.rmtree(partial, ignore_errors=True)
    os.makedirs(partial)
    try:
        matrix = np.lib.format.open_memmap(
            matrix_path,
            mode="w+",
            dtype=np.float64,
            shape=(len(library), len(cols)),
            fortran_order=True,
        )
        read_matrix(os.path.join(pred_dir, f"{key}.csv"), cols, library, matrix)
        rows = []
        for j, col in enumerate(cols):
            x = np.array(matrix[:, j])
            stats = value_stats(x)
            # float32 only when the round trip gives back every value exactly.
            if np.array_equal(
                x.astype(np.float32).astype(np.float64), x, equal_nan=True
            ):
                x = x.astype(np.float32)
            name = f"{col}.npy"
            np.save(os.path.join(partial, name), x)
            rows.append(
                {
                    "model_id": model_id,
                    "endpoint": col,
                    "file": f"{key}/{name}",
                    "dtype": str(x.dtype),
                    **stats,
                }
            )
        del matrix
        pd.DataFrame(rows).to_csv(os.path.join(partial, "endpoints.csv"), index=False)
        shutil.rmtree(final, ignore_errors=True)
        os.replace(partial, final)
    finally:
        if os.path.exists(matrix_path):
            os.remove(matrix_path)


def cache_endpoints(table: pd.DataFrame, only: list[str] | None) -> list:
    """Cache every used model (or those in ``only``); returns the failures as (model, error)."""
    os.makedirs(scratch_dir, exist_ok=True)
    library = read_library()
    used = table[table["use"]]
    if only:
        unknown = sorted(set(only) - set(used["model_id"]))
        if unknown:
            sys.exit(f"ERROR: not among the used models: {unknown}")
        used = used[used["model_id"].isin(only)]
    groups = list(used.groupby(["model_id", "version"], sort=True))
    print(f"\nCaching {len(groups)} models, {len(used):,} endpoints", flush=True)
    failed = []
    for n, ((model_id, version), g) in enumerate(groups, 1):
        cols = g["endpoint"].tolist()
        if is_cached(model_id, version, cols):
            continue
        start = time.time()
        try:
            cache_model(model_id, version, cols, library)
            print(
                f"  [{n}/{len(groups)}] {model_id}: {len(cols)} endpoints, "
                f"{time.time() - start:.0f}s",
                flush=True,
            )
        # One bad file must not stop the others; every failure is listed at the end.
        except Exception as e:  # noqa: BLE001
            failed.append((model_id, str(e) or type(e).__name__))
            print(f"  {model_id}: FAILED ({failed[-1][1][:200]})", flush=True)
    shutil.rmtree(scratch_dir, ignore_errors=True)
    return failed


def add_cache_columns(table: pd.DataFrame) -> pd.DataFrame:
    """Add each cached endpoint's file, dtype and value statistics to the table."""
    models = table.loc[table["use"], ["model_id", "version"]].drop_duplicates()
    frames = []
    for model_id, version in models.itertuples(index=False):
        index = os.path.join(cache_dir, f"{model_id}_{version}", "endpoints.csv")
        if os.path.exists(index):
            frames.append(pd.read_csv(index, keep_default_na=False, na_values=[""]))
    if not frames:
        return table
    stats = pd.concat(frames, ignore_index=True)
    # Nullable types keep counts as integers on the rows that have no cache.
    for col in ("n_missing", "n_infinite", "n_distinct"):
        stats[col] = stats[col].astype("Int64")
    return table.merge(stats, on=["model_id", "endpoint"], how="left")


# ---------------------------------------------------------------------------
# Spot check against Isaura
# ---------------------------------------------------------------------------
def spot_check_model(
    model_id: str, version: str, cols: list[str], library: np.ndarray
) -> dict:
    """Download random compounds of one model again and compare them with its CSV."""
    wide = len(cols) >= WIDE_MODEL_COLUMNS
    n = SPOT_CHECK_COMPOUNDS_WIDE if wide else SPOT_CHECK_COMPOUNDS
    rng = np.random.default_rng(RANDOM_SEED)
    idx = np.sort(rng.choice(len(library), n, replace=False))
    folder = os.path.join(spot_dir, model_id)
    os.makedirs(folder, exist_ok=True)
    try:
        sample_input = os.path.join(folder, "sample_input.csv")
        pd.DataFrame({"input": library[idx]}).to_csv(sample_input, index=False)
        path = download_from_isaura(model_id, version, sample_input, folder)
        fresh = np.empty((n, len(cols)))
        read_matrix(path, cols, library[idx], fresh)
    finally:
        shutil.rmtree(folder, ignore_errors=True)

    stored = np.empty((n, len(cols)))
    n_found = 0
    csv = os.path.join(pred_dir, f"{model_id}_{version}.csv")
    for start, chunk in iter_predictions(csv, cols):
        lo, hi = np.searchsorted(idx, [start, start + len(chunk)])
        rows = idx[lo:hi] - start
        if not np.array_equal(chunk["input"].to_numpy()[rows], library[idx[lo:hi]]):
            raise ValueError(f"{model_id}: CSV compounds differ from the library")
        stored[lo:hi] = chunk[cols].to_numpy()[rows]
        n_found += hi - lo
    if n_found != n:
        raise ValueError(
            f"{model_id}: {n_found:,} of {n:,} sampled rows found in the CSV"
        )

    different = ~((fresh == stored) | (np.isnan(fresh) & np.isnan(stored)))
    both = different & ~np.isnan(fresh) & ~np.isnan(stored)
    max_diff = float(np.abs(fresh - stored)[both].max()) if both.any() else 0.0
    return {
        "n_compounds": n,
        "n_values": fresh.size,
        "n_different": int(different.sum()),
        "max_abs_difference": max_diff,
        "result": "different" if different.any() else "identical",
    }


def spot_check(n_models: int, written_before: str | None) -> None:
    """Compare ``n_models`` random used models with Isaura and write spot_check.csv."""
    if not os.path.exists(table_path):
        sys.exit(f"ERROR: {table_path} not found; run without --spot-check first.")
    table = pd.read_csv(table_path, keep_default_na=False)
    used = table[table["use"]]
    if written_before:
        written = pd.to_datetime(used["csv_written"], utc=True, format="ISO8601")
        used = used[written < pd.Timestamp(written_before, tz="UTC")]
    candidates = sorted(used["model_id"].unique())
    rng = np.random.default_rng(RANDOM_SEED)
    size = min(n_models, len(candidates))
    chosen = sorted(rng.choice(candidates, size, replace=False).tolist())
    print(
        f"Spot check of {len(chosen)} of {len(candidates)} models: {', '.join(chosen)}",
        flush=True,
    )

    library = read_library()
    out_path = os.path.join(cache_dir, "spot_check.csv")
    results = []
    try:
        for model_id in chosen:
            g = used[used["model_id"] == model_id]
            version, cols = g["version"].iloc[0], g["endpoint"].tolist()
            row = {"model_id": model_id, "version": version, "n_endpoints": len(cols)}
            start = time.time()
            try:
                row.update(spot_check_model(model_id, version, cols, library))
            # isaura reports failures through sys.exit and arbitrary exceptions.
            except (Exception, SystemExit) as e:  # noqa: BLE001
                row["result"] = f"not checked: {str(e)[:200] or type(e).__name__}"
            print(
                f"  {model_id} {version}: {row['result']} ({time.time() - start:.0f}s)",
                flush=True,
            )
            results.append(row)
            write_csv(pd.DataFrame(results), out_path)
    finally:
        shutil.rmtree(spot_dir, ignore_errors=True)
    counts = pd.Series([r["result"].split(":")[0] for r in results]).value_counts()
    print(", ".join(f"{k} {v}" for k, v in counts.items()) + f" -> {out_path}")


def main() -> None:
    """Build the endpoint table and the .npy cache, or run the spot check."""
    parser = argparse.ArgumentParser(description="Endpoint table and .npy cache.")
    parser.add_argument("--models", help="cache only these models (comma-separated)")
    parser.add_argument(
        "--spot-check", type=int, help="compare N random models with Isaura"
    )
    parser.add_argument(
        "--written-before", help="spot check only CSVs written before this date"
    )
    args = parser.parse_args()

    if args.spot_check:
        spot_check(args.spot_check, args.written_before)
        return

    table = build_table()
    write_csv(table, table_path)
    print_table_summary(table)
    failed = cache_endpoints(table, args.models.split(",") if args.models else None)
    full = add_cache_columns(table)
    write_csv(full, table_path)
    n_cached = int(full["file"].notna().sum()) if "file" in full.columns else 0
    print(f"\n{n_cached:,} of {int(table['use'].sum()):,} used endpoints are cached")
    if failed:
        print(f"FAILED ({len(failed)}):")
        for model_id, error in failed:
            print(f"  {model_id}: {error}")
        sys.exit(1)


if __name__ == "__main__":
    main()

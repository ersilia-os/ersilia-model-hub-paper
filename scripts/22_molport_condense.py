"""Condense the AI2050 MolPort screen into one queryable table.

The MolPort Screening Compounds library (5,330,000 compounds) was run against 70 Ersilia model
snapshots on the AI2050 cluster. The results are 694 GB of chunked CSVs in a private S3 bucket.
This script streams the subset the recipes need and writes one parquet part per chunk.

What is read, and what is not
-----------------------------
Only the models listed in config/22_molport_endpoints.csv — 32 endpoint models, ~35 GB. The six
featurizers (eos4u6p, eos8aa5, eos3l5f, eos82v1, eos4ex3, eos5axz) are 626 GB of embeddings and are
never touched. Nothing is cached at full width: each chunk is fetched, trimmed to the configured
columns and written out, so peak memory is one chunk (10,000 rows) across all models.

Why positional concatenation is safe
------------------------------------
Every model's chunk N row M is the same molecule, and the catalogue-ID file is in the same global
row order. This is asserted on ALL chunks via the shared `input` column rather than assumed — the
whole approach collapses if it is ever false, so it fails loudly instead of producing a silently
misaligned table.

Output
------
    tmp/molport_condensed/part_{NNN}.parquet     one per chunk, 10,000 rows x ~477 columns
    tmp/molport_condensed/_manifest.json         chunk status, column list, run metadata

Written to tmp/, NOT data/processed/: `data/` is eosvc-tracked against the PUBLIC bucket
(access.json) and this table is derived from the commercial MolPort catalogue. Publishing it is a
licensing decision for the team, not something this script should make. See scripts/README.md.

Usage
-----
    AWS_PROFILE=ai2050 python scripts/22_molport_condense.py
    AWS_PROFILE=ai2050 python scripts/22_molport_condense.py --chunks 0-9   # a slice, for testing
    AWS_PROFILE=ai2050 python scripts/22_molport_condense.py --workers 8

Resumable: an existing, readable part is skipped. Delete a part to re-fetch it.
"""

import argparse
import io
import json
import os
import sys
import time
from concurrent.futures import ThreadPoolExecutor

import boto3
import pandas as pd
from botocore.exceptions import ClientError

root = os.path.dirname(os.path.abspath(__file__))
repo_root = os.path.abspath(os.path.join(root, ".."))
sys.path.append(os.path.join(root, "..", "src"))

from default import (  # noqa: E402
    AI2050_BUCKET,
    AI2050_PROFILE,
    AI2050_REGION,
    MOLPORT_CHUNK_SIZE,
    MOLPORT_CONDENSED_SUBDIR,
    MOLPORT_ENDPOINT_CONFIG,
    MOLPORT_N_CHUNKS,
    MOLPORT_OUTPUT_PREFIX,
    MOLPORT_PARQUET_COMPRESSION,
)

config_dir = os.path.join(repo_root, "config")
tmp_dir = os.path.join(repo_root, "tmp")
condensed_dir = os.path.join(tmp_dir, MOLPORT_CONDENSED_SUBDIR)
os.makedirs(condensed_dir, exist_ok=True)

# Text columns that must not be coerced to float. Everything else a model emits is numeric.
TEXT_COLUMNS = {
    "canonical_smiles", "standardized_smiles", "flattened_smiles",
    "murcko_scaffold", "generic_scaffold",
}

# Names under which a model's chunk CSV may carry the standardized input SMILES, in priority order.
# Almost every object uses `input`; `eos42ez_v1` chunk 189 uses `smiles` instead.
ID_COLUMN_ALIASES = ("input", "smiles")


def parse_chunk_spec(spec):
    """Expand a chunk selection string into a sorted list of chunk indices.

    Parameters
    ----------
    spec : str or None
        Comma-separated indices and inclusive ranges, e.g. "0-9,15,20-22". None means all chunks.

    Returns
    -------
    list of int
        Chunk indices in ascending order.
    """
    if not spec:
        return list(range(MOLPORT_N_CHUNKS))
    out = set()
    for piece in spec.split(","):
        piece = piece.strip()
        if "-" in piece:
            lo, hi = piece.split("-")
            out.update(range(int(lo), int(hi) + 1))
        else:
            out.add(int(piece))
    bad = [c for c in out if not 0 <= c < MOLPORT_N_CHUNKS]
    if bad:
        sys.exit(f"Chunk indices out of range 0-{MOLPORT_N_CHUNKS - 1}: {sorted(bad)}")
    return sorted(out)


def load_endpoint_config():
    """Read the reviewable endpoint spec and group the staged columns by model snapshot.

    Returns
    -------
    tuple of (dict, pandas.DataFrame)
        A mapping {snapshot: [column, ...]} of the columns to pull per model, and the full
        config frame for reporting.

    Raises
    ------
    SystemExit
        If the config file is missing or stages no columns.
    """
    path = os.path.join(config_dir, MOLPORT_ENDPOINT_CONFIG)
    if not os.path.exists(path):
        sys.exit(
            f"{path} not found — generate it first with:\n"
            f"  AWS_PROFILE={AI2050_PROFILE} python tools/build_molport_endpoint_config.py"
        )
    cfg = pd.read_csv(path)
    staged = cfg[cfg["staged"] == "Yes"]
    if staged.empty:
        sys.exit(f"{path} stages no columns (every `staged` value is No).")

    wanted = {}
    for (model_id, version), grp in staged.groupby(["model_id", "version"], sort=False):
        wanted[f"{model_id}_{version}"] = list(grp["column_name"])
    return wanted, cfg


def fetch_chunk_frame(s3, snapshot, columns, chunk):
    """Read one model's chunk and return only the configured columns.

    Parameters
    ----------
    s3 : botocore.client.S3
        S3 client bound to the AI2050 account.
    snapshot : str
        Model snapshot directory name, e.g. "eos5nqn_v2".
    columns : list of str
        Output columns to keep from this model.
    chunk : int
        Chunk index.

    Returns
    -------
    pandas.DataFrame or None
        Columns `input` plus the requested ones, prefixed `{snapshot}__{column}`; None when the
        model was simply not run on this chunk, which the caller fills with NaN.

    Raises
    ------
    RuntimeError
        If the object cannot be read for any reason other than not existing, carries no
        identifier column, or lacks a configured output column.
    """
    key = f"{MOLPORT_OUTPUT_PREFIX}{snapshot}/{snapshot}_results_{chunk:03d}.csv"
    try:
        body = s3.get_object(Bucket=AI2050_BUCKET, Key=key)["Body"].read()
    except ClientError as exc:
        # A genuinely absent object means the model was never run on this chunk: return None so
        # build_chunk writes NaN for its columns. Any OTHER error (credentials, throttling, a
        # network fault) must still fail loudly rather than silently become missing data.
        code = exc.response.get("Error", {}).get("Code", "")
        if code in {"NoSuchKey", "404"}:
            return None
        raise RuntimeError(f"{snapshot} chunk {chunk}: cannot read {key} ({exc})") from exc
    except Exception as exc:
        raise RuntimeError(f"{snapshot} chunk {chunk}: cannot read {key} ({exc})") from exc

    # A handful of objects were written with a variant header. Read the header first and resolve
    # the identifier column by name rather than assuming `input`, so that one odd object reports a
    # failed chunk (process_chunk) instead of aborting the run with a bare pandas ValueError.
    try:
        header = list(pd.read_csv(io.BytesIO(body), nrows=0).columns)
    except Exception as exc:
        raise RuntimeError(f"{snapshot} chunk {chunk}: cannot parse header of {key} ({exc})") from exc

    # `eos42ez_v1` chunk 189 names the standardized SMILES column `smiles` instead of `input`.
    # Verified identical, row for row and in order, to the reference model's `input` for that chunk.
    id_column = next((c for c in ID_COLUMN_ALIASES if c in header), None)
    if id_column is None:
        raise RuntimeError(
            f"{snapshot} chunk {chunk}: {key} has no identifier column "
            f"(looked for {list(ID_COLUMN_ALIASES)}); header has {len(header)} columns: {header[:6]}"
        )

    missing = [c for c in columns if c not in header]
    if missing:
        raise RuntimeError(f"{snapshot} chunk {chunk}: missing columns {missing}")

    df = pd.read_csv(io.BytesIO(body), usecols=[id_column] + columns)
    if id_column != "input":
        df = df.rename(columns={id_column: "input"})

    for col in columns:
        if col not in TEXT_COLUMNS:
            df[col] = pd.to_numeric(df[col], errors="coerce").astype("float32")
    return df.rename(columns={c: f"{snapshot}__{c}" for c in columns})


def build_chunk(session, wanted, chunk):
    """Assemble one chunk's condensed frame from every configured model.

    Models are concatenated POSITIONALLY. The shared `input` column of every model is compared
    against the first model's before anything is written; a mismatch aborts the chunk.

    Parameters
    ----------
    session : boto3.Session
        Session bound to the AI2050 account.
    wanted : dict
        {snapshot: [column, ...]} from load_endpoint_config.
    chunk : int
        Chunk index.

    Returns
    -------
    pandas.DataFrame
        `chunk`, `row`, `input`, then one column per staged model output.

    Raises
    ------
    RuntimeError
        If any model's row order or row count disagrees with the reference model.
    """
    s3 = session.client("s3", region_name=AI2050_REGION)
    snapshots = list(wanted)

    reference = None
    pieces = []
    absent = []
    for snapshot in snapshots:
        df = fetch_chunk_frame(s3, snapshot, wanted[snapshot], chunk)
        if df is None:
            absent.append(snapshot)  # model not run on this chunk; filled with NaN below
            continue
        smiles = df["input"]
        if reference is None:
            reference = smiles
        elif len(smiles) != len(reference) or not smiles.equals(reference):
            raise RuntimeError(
                f"chunk {chunk}: {snapshot} is NOT row-aligned with {snapshots[0]} "
                f"({len(smiles)} vs {len(reference)} rows). Positional concatenation is unsafe; "
                f"this chunk was not written."
            )
        pieces.append(df.drop(columns=["input"]))

    if reference is None:
        raise RuntimeError(f"chunk {chunk}: no model has an object for this chunk.")

    # Models absent from this chunk keep their columns, filled with NaN, so that every part shares
    # one schema and a downstream percentile rank simply skips the missing values.
    for snapshot in absent:
        pieces.append(
            pd.DataFrame(
                {f"{snapshot}__{c}": pd.Series(float("nan"), index=reference.index, dtype="float32")
                 for c in wanted[snapshot]}
            )
        )

    # Built in one concat rather than three inserts: with ~470 columns, repeated insert() on the
    # left edge fragments the frame badly enough for pandas to warn.
    index = pd.DataFrame({
        "chunk": pd.Series(chunk, index=reference.index, dtype="int32"),
        "row": pd.Series(range(len(reference)), index=reference.index, dtype="int32"),
        "input": reference,
    })
    out = pd.concat([index] + pieces, axis=1)
    # NaN-filled models were appended last; restore the configured column order so every part of
    # the condensed table has an identical schema.
    return out[["chunk", "row", "input"]
               + [f"{s}__{c}" for s in snapshots for c in wanted[s]]]


def part_path(chunk):
    """Return the parquet path for a chunk index."""
    return os.path.join(condensed_dir, f"part_{chunk:03d}.parquet")


def process_chunk(session, wanted, chunk, force):
    """Build and write one chunk part, skipping an existing readable one.

    Returns
    -------
    tuple of (int, str, str)
        (chunk, status, detail) where status is "skipped", "written" or "failed".
    """
    path = part_path(chunk)
    existing = None
    if os.path.exists(path) and not force:
        try:
            existing = pd.read_parquet(path)
        except Exception:
            os.remove(path)  # truncated or corrupt, rebuild it
            existing = None

    if existing is not None:
        # Incremental staging: when models are added to the config, fetch ONLY those and widen the
        # part in place. Re-downloading the models already present would cost ~25 GB for nothing.
        have = set(existing.columns)
        missing = {
            snap: [c for c in cols if f"{snap}__{c}" not in have]
            for snap, cols in wanted.items()
        }
        missing = {s: c for s, c in missing.items() if c}
        if not missing:
            return chunk, "skipped", ""
        try:
            added = build_chunk(session, missing, chunk)
        except Exception as exc:
            return chunk, "failed", f"{type(exc).__name__}: {exc}"
        # build_chunk re-reads `input` for the new models and asserts their mutual alignment; this
        # check extends that assertion to the models already on disk.
        if len(added) != len(existing) or not added["input"].reset_index(drop=True).equals(
            existing["input"].reset_index(drop=True)
        ):
            return chunk, "failed", (
                f"chunk {chunk}: newly fetched models are NOT row-aligned with the existing part "
                f"({len(added)} vs {len(existing)} rows); part left untouched."
            )
        df = pd.concat(
            [existing, added.drop(columns=["chunk", "row", "input"]).set_axis(existing.index)],
            axis=1,
        )
        detail = f"+{len(df.columns) - len(existing.columns)} cols -> {len(df.columns)}"
    else:
        try:
            df = build_chunk(session, wanted, chunk)
        except Exception as exc:  # one bad chunk must never abort the run
            return chunk, "failed", f"{type(exc).__name__}: {exc}"
        detail = f"{len(df)} rows x {len(df.columns)} cols"

    tmp_path = path + ".part"
    df.to_parquet(tmp_path, compression=MOLPORT_PARQUET_COMPRESSION, index=False)
    os.replace(tmp_path, path)
    return chunk, "written", detail


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--chunks", help='Chunk selection, e.g. "0-9,20". Default: all 533.')
    parser.add_argument("--workers", type=int, default=4, help="Parallel chunk workers (default 4).")
    parser.add_argument("--force", action="store_true", help="Rebuild parts that already exist.")
    args = parser.parse_args()

    wanted, cfg = load_endpoint_config()
    chunks = parse_chunk_spec(args.chunks)

    n_cols = sum(len(v) for v in wanted.values())
    print(f"Endpoint config: {len(wanted)} model snapshots, {n_cols} staged columns")
    print(f"Chunks to process: {len(chunks)} of {MOLPORT_N_CHUNKS}")
    print(f"Output: {condensed_dir}")

    try:
        session = boto3.Session(profile_name=AI2050_PROFILE)
        account = session.client("sts").get_caller_identity()["Account"]
    except Exception as exc:
        sys.exit(
            f"Could not open AWS profile '{AI2050_PROFILE}': {exc}\n"
            f"Configure it with: aws configure --profile {AI2050_PROFILE}"
        )
    print(f"AWS account: {account} (profile {AI2050_PROFILE})\n")

    started = time.time()
    written = skipped = 0
    failures = []

    with ThreadPoolExecutor(max_workers=args.workers) as pool:
        futures = [pool.submit(process_chunk, session, wanted, c, args.force) for c in chunks]
        for i, future in enumerate(futures, 1):
            chunk, status, detail = future.result()
            if status == "written":
                written += 1
            elif status == "skipped":
                skipped += 1
            else:
                failures.append((chunk, detail))
                print(f"  FAILED chunk {chunk}: {detail}")
            if i % 25 == 0 or i == len(futures):
                rate = i / max(time.time() - started, 1e-9)
                print(
                    f"  {i}/{len(futures)} chunks "
                    f"({written} written, {skipped} skipped, {len(failures)} failed) "
                    f"— {rate:.2f} chunks/s"
                )

    manifest = {
        "library": "Molport_Screening_Compounds_5.3M",
        "bucket": AI2050_BUCKET,
        "region": AI2050_REGION,
        "snapshots": wanted,
        "n_staged_columns": n_cols,
        "chunks_requested": chunks,
        "chunks_written": written,
        "chunks_skipped": skipped,
        "chunks_failed": [c for c, _ in failures],
        "endpoint_config": MOLPORT_ENDPOINT_CONFIG,
        "generated": time.strftime("%Y-%m-%d %H:%M:%S"),
    }
    with open(os.path.join(condensed_dir, "_manifest.json"), "w") as fh:
        json.dump(manifest, fh, indent=2)

    elapsed = time.time() - started
    print(f"\nDone in {elapsed / 60:.1f} min: {written} written, {skipped} skipped.")
    if failures:
        print(f"\n{len(failures)} chunks FAILED — the condensed table is incomplete:")
        for chunk, detail in failures[:20]:
            print(f"  chunk {chunk}: {detail}")
        if len(failures) > 20:
            print(f"  ... and {len(failures) - 20} more")
        sys.exit(1)

    # Real row counts from the parquet footers, not len(parts) * MOLPORT_CHUNK_SIZE: some chunks
    # are short (12 and 34 at least), and the short ones are exactly what makes the catalogue
    # offsets in step 23 non-trivial.
    import pyarrow.parquet as pq

    parts = sorted(f for f in os.listdir(condensed_dir) if f.endswith(".parquet"))
    size_gb = sum(os.path.getsize(os.path.join(condensed_dir, f)) for f in parts) / 1e9
    rows = sum(
        pq.ParquetFile(os.path.join(condensed_dir, f)).metadata.num_rows for f in parts
    )
    short = [f for f in parts
             if pq.ParquetFile(os.path.join(condensed_dir, f)).metadata.num_rows
             != MOLPORT_CHUNK_SIZE]
    print(f"{len(parts)} parts, {size_gb:.2f} GB on disk, {rows:,} compounds.")
    if short:
        print(f"  {len(short)} short chunks (fewer than {MOLPORT_CHUNK_SIZE:,} rows): "
              f"{', '.join(s.replace('.parquet', '') for s in short[:10])}"
              f"{' ...' if len(short) > 10 else ''}")
    if len(parts) == MOLPORT_N_CHUNKS:
        print("Full library staged. Next: python scripts/23_molport_recipes.py")
    else:
        print(f"{MOLPORT_N_CHUNKS - len(parts)} of {MOLPORT_N_CHUNKS} chunks still missing.")


if __name__ == "__main__":
    main()

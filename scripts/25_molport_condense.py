"""Condense the MolPort predictions into one queryable table.

The MolPort Screening Compounds library (5,322,799 standardized compounds) was run through the Ersilia
models listed in config/molport_endpoints.csv. Each model's predictions are one CSV in this repo's
eosvc (`key, input, <outputs>`, all compounds in the standardized library order). This script reads the
configured output columns of every model and writes them side by side, one parquet part per chunk.

Versions
--------
A model's version is its major release in the Airtable snapshot (AIRTABLE_SNAPSHOT_DATE), not the
`version` column of the config: the file read is `{model_id}_{vMajor}.csv` and its columns are named
`{model_id}_{vMajor}__{column}`. A config row whose version differs from the snapshot is reported, and a
model absent from the snapshot is skipped.

Inputs
------
    data/raw/molport/{model_id}_{vMajor}.csv                   searched first
    data/raw/chembl_predictions/molport/{model_id}_{vMajor}.csv  then here (the 15 ChEMBL models)
    config/molport_endpoints.csv       which columns of which model (rows with staged = Yes)
    config/molport_chunk_sizes.csv     rows per standardized chunk (the files carry no chunk boundaries)

Get them with `eosvc download --path data/raw/molport` and
`eosvc download --path data/raw/chembl_predictions/molport`.

Why positional concatenation is safe
------------------------------------
Every file lists the same compounds in the same order. This is asserted for every chunk on the shared
`input` column, and every file must hold exactly the library's row count, so a misaligned or truncated
file stops the script instead of producing a silently misaligned table.

Output
------
    tmp/molport_condensed/part_{NNN}.parquet     one per chunk: chunk, row, input, then the model columns
    tmp/molport_condensed/_manifest.json         sources, versions, column list, run metadata

Written to tmp/, not data/processed/: the table is a derived cache, rebuilt from data/raw in minutes.

Usage
-----
    python scripts/25_molport_condense.py                      # every configured model must be present
    python scripts/25_molport_condense.py --allow-missing      # condense the models that are present
    python scripts/25_molport_condense.py --chunks 0-9 --out tmp/molport_condensed_test   # a slice
"""

import argparse
import json
import os
import sys
import time

import pandas as pd

root = os.path.dirname(os.path.abspath(__file__))
repo_root = os.path.abspath(os.path.join(root, ".."))
sys.path.append(os.path.join(root, "..", "src"))

from airtable_utils import load_airtable_metadata, prediction_version  # noqa: E402
from default import (  # noqa: E402
    AIRTABLE_METADATA_FILE,
    MOLPORT_CHUNK_SIZES_FILE,
    MOLPORT_CONDENSED_SUBDIR,
    MOLPORT_ENDPOINT_CONFIG,
    MOLPORT_N_CHUNKS,
    MOLPORT_PARQUET_COMPRESSION,
    MOLPORT_PREDICTION_DIRS,
)

config_dir = os.path.join(repo_root, "config")
raw_dir = os.path.join(repo_root, "data", "raw")
default_out_dir = os.path.join(repo_root, "tmp", MOLPORT_CONDENSED_SUBDIR)

# Text columns that must not be coerced to float. Everything else a model emits is numeric.
TEXT_COLUMNS = {
    "canonical_smiles", "standardized_smiles", "flattened_smiles",
    "murcko_scaffold", "generic_scaffold",
}

# Names under which a file may carry the standardized input SMILES, in priority order.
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


def load_chunk_sizes():
    """Read the rows per standardized chunk.

    Returns
    -------
    list of int
        Row count of chunks 0 .. MOLPORT_N_CHUNKS - 1.

    Raises
    ------
    SystemExit
        If the file does not list every chunk exactly once, in order.
    """
    path = os.path.join(config_dir, MOLPORT_CHUNK_SIZES_FILE)
    sizes = pd.read_csv(path)
    if list(sizes["chunk"]) != list(range(MOLPORT_N_CHUNKS)):
        sys.exit(f"{path} must list chunks 0-{MOLPORT_N_CHUNKS - 1} once each, in order.")
    return [int(n) for n in sizes["n_rows"]]


def find_file(snapshot):
    """Return the path of a model's prediction file, or None when no folder holds it."""
    for sub in MOLPORT_PREDICTION_DIRS:
        path = os.path.join(raw_dir, *sub.split("/"), f"{snapshot}.csv")
        if os.path.exists(path):
            return path
    return None


def resolve_models(allow_missing):
    """Map the configured models to their snapshot version and file, and check their columns.

    Parameters
    ----------
    allow_missing : bool
        Condense the models whose file is present instead of stopping when one is missing.

    Returns
    -------
    tuple of (dict, dict)
        {snapshot: {"file", "id_column", "columns", "config_version"}} for the models to read, and a
        report {"not_in_snapshot", "version_changed", "missing_file"} for the run log and manifest.

    Raises
    ------
    SystemExit
        If the config stages nothing, a file lacks a configured column or an identifier column, or a
        file is missing and ``allow_missing`` is False.
    """
    path = os.path.join(config_dir, MOLPORT_ENDPOINT_CONFIG)
    cfg = pd.read_csv(path)
    staged = cfg[cfg["staged"] == "Yes"]
    if staged.empty:
        sys.exit(f"{path} stages no columns (every `staged` value is No).")

    meta = load_airtable_metadata(verbose=False)
    models = {}
    report = {"not_in_snapshot": [], "version_changed": [], "missing_file": []}
    problems = []
    for (model_id, config_version), grp in staged.groupby(["model_id", "version"], sort=False):
        try:
            version = prediction_version(model_id, meta)
        except ValueError:
            report["not_in_snapshot"].append(model_id)
            continue
        if version != config_version:
            report["version_changed"].append(f"{model_id} {config_version} -> {version}")
        snapshot = f"{model_id}_{version}"
        file = find_file(snapshot)
        if file is None:
            report["missing_file"].append(snapshot)
            continue
        header = list(pd.read_csv(file, nrows=0).columns)
        id_column = next((c for c in ID_COLUMN_ALIASES if c in header), None)
        columns = list(grp["column_name"])
        absent = [c for c in columns if c not in header]
        if id_column is None:
            problems.append(f"{snapshot}: no identifier column (looked for {list(ID_COLUMN_ALIASES)})")
        if absent:
            problems.append(f"{snapshot}: configured columns not in the file: {absent}")
        models[snapshot] = {
            "file": os.path.relpath(file, repo_root),
            "id_column": id_column,
            "columns": columns,
            "config_version": config_version,
        }

    if report["not_in_snapshot"]:
        print(f"Skipped, not in {AIRTABLE_METADATA_FILE}: {report['not_in_snapshot']}")
    if report["version_changed"]:
        print(f"Config version differs from the snapshot (snapshot used): {report['version_changed']}")
    if report["missing_file"]:
        dirs = ", ".join(f"data/raw/{d}" for d in MOLPORT_PREDICTION_DIRS)
        print(f"No file in {dirs} for {len(report['missing_file'])} models: {report['missing_file']}")
        if not allow_missing:
            problems.append("missing files (download them from eosvc, or run with --allow-missing)")
    if problems:
        sys.exit("Cannot condense:\n  " + "\n  ".join(problems))
    if not models:
        sys.exit("No configured model has a prediction file.")
    return models, report


def open_readers(models):
    """Open one streaming CSV reader per model, reading only its identifier and configured columns."""
    readers = {}
    for snapshot, spec in models.items():
        usecols = [spec["id_column"]] + spec["columns"]
        dtype = {c: str for c in usecols if c in TEXT_COLUMNS or c == spec["id_column"]}
        readers[snapshot] = pd.read_csv(
            os.path.join(repo_root, spec["file"]), usecols=usecols, dtype=dtype, iterator=True
        )
    return readers


def read_chunk(readers, models, n_rows, chunk):
    """Read the next ``n_rows`` rows of every model and assemble one chunk.

    Parameters
    ----------
    readers : dict
        {snapshot: pandas TextFileReader} positioned at the start of this chunk.
    models : dict
        From resolve_models.
    n_rows : int
        Rows of this chunk.
    chunk : int
        Chunk index.

    Returns
    -------
    pandas.DataFrame
        `chunk`, `row`, `input`, then `{snapshot}__{column}` for every model, in config order.

    Raises
    ------
    RuntimeError
        If a file ends early or its `input` differs from the first model's in this chunk.
    """
    reference = None
    first = None
    pieces = []
    for snapshot, spec in models.items():
        try:
            df = readers[snapshot].get_chunk(n_rows)
        except StopIteration:
            df = pd.DataFrame()
        if len(df) != n_rows:
            raise RuntimeError(f"chunk {chunk}: {snapshot} ended early ({len(df)} of {n_rows} rows).")
        df = df.reset_index(drop=True)
        smiles = df[spec["id_column"]]
        if reference is None:
            reference, first = smiles.rename("input"), snapshot
        elif not smiles.equals(reference.rename(spec["id_column"])):
            bad = int((smiles != reference).idxmax())
            raise RuntimeError(
                f"chunk {chunk}: {snapshot} is NOT row-aligned with {first} (first difference at row {bad}). "
                "Positional concatenation is unsafe; nothing was written for this chunk."
            )
        values = df[spec["columns"]].copy()
        for col in spec["columns"]:
            if col not in TEXT_COLUMNS:
                values[col] = pd.to_numeric(values[col], errors="coerce").astype("float32")
        pieces.append(values.rename(columns={c: f"{snapshot}__{c}" for c in spec["columns"]}))

    # Built in one concat rather than repeated inserts: with ~500 columns, insert() fragments the frame.
    index = pd.DataFrame({
        "chunk": pd.Series(chunk, index=reference.index, dtype="int32"),
        "row": pd.Series(range(n_rows), index=reference.index, dtype="int32"),
        "input": reference,
    })
    return pd.concat([index] + pieces, axis=1)


def assert_exhausted(readers):
    """Stop if any file holds rows beyond the library's last chunk."""
    longer = []
    for snapshot, reader in readers.items():
        try:
            extra = reader.get_chunk(1)
        except StopIteration:
            continue
        if len(extra):
            longer.append(snapshot)
    if longer:
        sys.exit(f"Files longer than the library ({MOLPORT_N_CHUNKS} chunks): {longer}")


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--chunks", help='Chunk selection, e.g. "0-9,20". Default: all 533.')
    parser.add_argument("--allow-missing", action="store_true",
                        help="Condense the models whose file is present instead of stopping.")
    parser.add_argument("--out", default=None, help="Output folder (default tmp/molport_condensed).")
    args = parser.parse_args()

    out_dir = os.path.abspath(args.out) if args.out else default_out_dir
    os.makedirs(out_dir, exist_ok=True)
    chunks = parse_chunk_spec(args.chunks)
    sizes = load_chunk_sizes()
    models, report = resolve_models(args.allow_missing)
    n_cols = sum(len(m["columns"]) for m in models.values())
    print(f"Condensing {len(models)} models, {n_cols} columns, {len(chunks)} of {MOLPORT_N_CHUNKS} chunks")
    print(f"Output: {out_dir}")

    started = time.time()
    readers = open_readers(models)
    wanted = set(chunks)
    written = 0
    # The files are read front to back, so every chunk up to the last selected one is read; chunks
    # outside the selection are checked for alignment but not written.
    for chunk in range(max(chunks) + 1):
        df = read_chunk(readers, models, sizes[chunk], chunk)
        if chunk in wanted:
            path = os.path.join(out_dir, f"part_{chunk:03d}.parquet")
            df.to_parquet(path + ".part", compression=MOLPORT_PARQUET_COMPRESSION, index=False)
            os.replace(path + ".part", path)
            written += 1
        if (chunk + 1) % 50 == 0:
            print(f"  {chunk + 1}/{max(chunks) + 1} chunks read, {written} written "
                  f"({(time.time() - started) / 60:.1f} min)")
    if max(chunks) == MOLPORT_N_CHUNKS - 1:
        assert_exhausted(readers)

    manifest = {
        "library": "Molport_Screening_Compounds_5.3M",
        "airtable_snapshot": AIRTABLE_METADATA_FILE,
        "models": {s: {"file": m["file"], "columns": m["columns"]} for s, m in models.items()},
        "n_columns": n_cols,
        "skipped": report,
        "chunks_written": chunks,
        "endpoint_config": MOLPORT_ENDPOINT_CONFIG,
        "chunk_sizes": MOLPORT_CHUNK_SIZES_FILE,
        "generated": time.strftime("%Y-%m-%d %H:%M:%S"),
    }
    with open(os.path.join(out_dir, "_manifest.json"), "w") as fh:
        json.dump(manifest, fh, indent=2)

    rows = sum(sizes[c] for c in chunks)
    print(f"\nDone in {(time.time() - started) / 60:.1f} min: {written} parts, {rows:,} compounds, "
          f"{len(models)} models.")
    if report["missing_file"]:
        print(f"INCOMPLETE: {len(report['missing_file'])} configured models had no file and are not in the table.")


if __name__ == "__main__":
    main()

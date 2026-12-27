"""Step 23 — terrain maps for new compounds, with every atlas model run locally with Ersilia.

Steps 18 to 22 draw terrains for reference-library compounds, whose values come from Isaura. A new compound
has no stored predictions, so this step runs the models behind the atlas on this machine (the images fetched
by step 23), places every output in the reference-library distribution as step 21 does, and draws the maps
with step 22. Three stages, run in order by default:

1. ``check``: the required models are the models of the tile columns of step 20 plus the four Chemical space
   models. Models not installed are fetched with step 23; if any is still missing, the step **stops** (user
   decision 2026-12-08). The installed release of each model is compared with the version of its column in
   step 18's cache; a different major version is **flagged and the model is used** (user decision 2026-12-08).
2. ``run``: each model is served once, run on the compounds it has not scored yet in chunks of ``--chunk-size``
   (one ``ersilia run`` per chunk, all under that one serve), and closed. Models are never deleted. Each
   checked chunk is appended to ``preds/<model>.csv`` at once, so an interruption loses at most one chunk, and
   a re-run scores only what is missing. ``--workers N`` serves and runs N models at the same time, each
   worker in its own Ersilia session (``ERSILIA_SESSION``, Ersilia >= 0.1.63). SMILES run **as given** (no stereo flattening, user decision
   2026-12-08), although the library holds stereo-flattened SMILES.
3. ``map``: column percentile = mid-rank of the live value among the library's values of that column (step 18
   cache); tile percentile = the compound's tile score (mean of its column percentiles) ranked among the
   library's tile scores (same definition as step 21). Chemical space: the live projections, put in the
   library's frame, rank the cells of step 21's SOMs. Writes step 21's tables for these compounds, then calls
   step 22 in percentile mode (the fixed library scale, so maps compare with the atlas maps). No values are
   dropped: a missing value stays NaN and a tile with no value is drawn flat.

**A run grows.** Running again with the same ``--run`` and a new input adds the input's new compounds to the
run (``inputs/compounds.csv``); the run stage then serves each model once for just those compounds, and the map
stage redraws every compound of the run.

Inputs
------
    --input CSV with columns compound_id, name, smiles (compound_id: letters, digits, ``_ . -``; it names
            the map files)
    output/20_endpoint_atlas_layout/20_tile_members.csv, 20_tiles.csv     (step 20)
    output/21_molecule_atlas_maps/21_som_cells_<model>.csv                (step 21)
    data/processed/isaura_endpoint_cache/                                 (step 18)
    data/processed/isaura_preds_ref_library/<chem model>_<vN>.csv         (step 00; library projections)

Outputs (output/23_terrain_new_compounds/<run>/)
-------
    inputs/compounds.csv                      every compound of the run, in the order they were added
    preds/<model>.csv                         live Ersilia output per model: compound_id, input, outputs
    _models.tsv                               per model: installed release, DockerHub latest, cache version, flag
    _failures.log                             append-only
    23_column_check.csv                       per tile column: found in the live output or not
    21_molecules.csv, 21_percentiles.csv, 21_column_values.csv, 21_column_percentiles.csv   (step 21 format)
    maps/                                     step 22 output: 22_terrain_percentile_<compound_id>.png, and
                                              22_terrain_arrays_percentile.npz (read by step 27)

Usage
-----
    python scripts/23_terrain_new_compounds.py --input my_compounds.csv --run my_set
    python scripts/23_terrain_new_compounds.py --input my_compounds.csv --run my_set --stage check
    python scripts/23_terrain_new_compounds.py --input more_compounds.csv --run my_set   # adds to the run
    python scripts/23_terrain_new_compounds.py --input big.csv --run big --chunk-size 500
    python scripts/23_terrain_new_compounds.py --input my_compounds.csv --run my_set --workers 4
    python scripts/23_terrain_new_compounds.py --input c.csv --run trial --models eos11sm eos1klk --partial
"""

import argparse
import csv
import os
import queue
import re
import shutil
import subprocess
import sys
import threading
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime

import pandas as pd

root = os.path.dirname(os.path.abspath(__file__))
sys.path.append(os.path.join(root, "..", "src"))

from atlas_new_compounds import (
    chem_space_live,
    hub_release,
    hub_tags,
    installed_release,
    is_installed,
    load_predictions,
    read_output,
    required_models,
    run_model,
)
from atlas_tiles import write_layout_fingerprint
from default import (
    ATLAS_CHEM_MODELS,
    ATLAS_DRAW_SIGMA,
    ISAURA_ENDPOINT_CACHE_SUBDIR,
    ISAURA_PREDS_SUBDIR,
)
from eval_atlas_molecules import (
    consensus_tile_percentiles,
    tile_percentiles_from_values,
)

atlas_dir = os.path.join(root, "..", "output", "20_endpoint_atlas_layout")
som_dir = os.path.join(root, "..", "output", "21_molecule_atlas_maps")
cache_dir = os.path.join(root, "..", "data", "processed", ISAURA_ENDPOINT_CACHE_SUBDIR)
pred_dir = os.path.join(root, "..", "data", "processed", ISAURA_PREDS_SUBDIR)
fetch_script = os.path.join(root, "23_terrain_new_compounds_fetch.sh")
terrain_script = os.path.join(root, "22_atlas_terrain_maps.py")
output_root = os.path.join(root, "..", "output", "23_terrain_new_compounds")
os.makedirs(output_root, exist_ok=True)

# Compounds per `ersilia run` call. Not a data decision: it only sets how much work a failed or interrupted
# call loses and how often progress is printed; every chunk of a model runs under the same serve.
CHUNK_SIZE = 1000
ID_RE = re.compile(r"[A-Za-z0-9_.-]+")
MODEL_FIELDS = [
    "date",
    "model_id",
    "installed",
    "installed_release",
    "release_from",
    "hub_latest",
    "cache_version",
    "flag",
]


def log(msg: str) -> None:
    print(f"[{datetime.now():%F %T}] {msg}", flush=True)


def prepare_inputs(input_csv: str, inputs_dir: str) -> pd.DataFrame:
    """Check the compound table and add its new compounds to the run's compound set.

    A run grows: compounds of a later input that the run does not hold yet are appended to
    ``inputs/compounds.csv`` (the run's full set, in the order they arrived). A compound already in the run
    must come with the same name and SMILES.

    Returns
    -------
    pandas.DataFrame
        The run's full compound set (``compound_id``, ``name``, ``smiles``).

    Raises
    ------
    SystemExit
        If a column is missing, a value is empty or not unique, an id is not file-name safe, or a compound id
        or SMILES already in the run comes with other values.
    """
    df = pd.read_csv(input_csv, dtype=str, keep_default_na=False)
    missing = {"compound_id", "name", "smiles"} - set(df.columns)
    if missing:
        sys.exit(f"ERROR: {input_csv} lacks columns {sorted(missing)}")
    df = df[["compound_id", "name", "smiles"]].apply(lambda s: s.str.strip())
    os.makedirs(inputs_dir, exist_ok=True)
    kept = os.path.join(inputs_dir, "compounds.csv")
    old = (
        pd.read_csv(kept, dtype=str, keep_default_na=False)
        if os.path.exists(kept)
        else df.iloc[:0]
    )
    known = df["compound_id"].isin(old["compound_id"])
    same = df[known].merge(old, how="left", on="compound_id", suffixes=("", "_old"))
    clash = same[
        (same["name"] != same["name_old"]) | (same["smiles"] != same["smiles_old"])
    ]
    if len(clash):
        sys.exit(
            f"ERROR: compound ids already in this run with another name or SMILES: {list(clash['compound_id'])}"
        )
    full = pd.concat([old, df[~known]], ignore_index=True)
    for col in ("compound_id", "smiles"):
        if (full[col] == "").any():
            sys.exit(f"ERROR: empty {col} in {input_csv}")
        dup = full[col][full[col].duplicated()].tolist()
        if dup:
            sys.exit(
                f"ERROR: repeated {col} (in the input, or already in the run under another id): {dup}"
            )
    bad = [i for i in full["compound_id"] if not ID_RE.fullmatch(i)]
    if bad:
        sys.exit(f"ERROR: compound_id must be letters, digits, '_', '.' or '-': {bad}")
    n_new = int((~known).sum())
    if n_new:
        tmp = kept + ".part"
        full.to_csv(tmp, index=False)
        os.replace(tmp, kept)
    log(
        f"input: {len(df)} compounds, {n_new} new to the run; the run holds {len(full)}"
    )
    return full


def stage_check(models: list[str], run_dir: str) -> None:
    """Install missing models with step 23 (stop if any stays missing); flag version differences."""
    missing = [m for m in models if not is_installed(m)]
    if missing:
        log(
            f"{len(missing)} models not installed, fetching with step 23: {' '.join(missing)}"
        )
        subprocess.run(
            ["bash", fetch_script],
            env={**os.environ, "MODELS": " ".join(missing)},
            check=False,
        )
        missing = [m for m in models if not is_installed(m)]
        if missing:
            sys.exit(
                f"STOP: {len(missing)} required models are still not installed: {' '.join(missing)}\n"
                "See output/23_terrain_new_compounds_fetch/_failures.log. No map is drawn without them."
            )
    log(f"all {len(models)} required models are installed")

    cache = pd.read_csv(
        os.path.join(cache_dir, "endpoints_all.csv"), usecols=["model_id", "version"]
    )
    cache_version = cache.drop_duplicates("model_id").set_index("model_id")["version"]
    rows = []
    for i, m in enumerate(models, 1):
        row = dict.fromkeys(MODEL_FIELDS, "")
        row.update(date=datetime.now().strftime("%F %T"), model_id=m, installed="yes")
        row["cache_version"] = cache_version.get(m, "")
        try:
            tags = hub_tags(m)
            row["hub_latest"] = hub_release(m, tags)[0]
            row["installed_release"], row["release_from"] = installed_release(m, tags)
        except OSError as e:
            row["release_from"] = f"DockerHub lookup failed: {e}"
        major = row["installed_release"].split(".")[0]
        if not row["cache_version"]:
            row["flag"] = "not_in_cache"
        elif not major:
            row["flag"] = "release_unknown"
        elif major != row["cache_version"]:
            row["flag"] = "major_differs"
        elif row["release_from"] == "older_build":
            row["flag"] = "older_build"
        print(
            f"  [{i}/{len(models)}] {m}: installed {row['installed_release'] or '?'} "
            f"(cache {row['cache_version'] or '-'}, DockerHub latest {row['hub_latest'] or '?'}) {row['flag']}",
            flush=True,
        )
        rows.append(row)
    path = os.path.join(run_dir, "_models.tsv")
    with open(path, "w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=MODEL_FIELDS, delimiter="\t")
        w.writeheader()
        w.writerows(rows)
    flagged = [r for r in rows if r["flag"]]
    log(
        f"{len(flagged)} models flagged (used anyway): "
        + ", ".join(f"{r['model_id']} {r['flag']}" for r in flagged)
    )
    log(f"versions: {os.path.relpath(path)}")


def scored_ids(path: str) -> set[str]:
    """Compound ids already in a model's stored predictions (empty set if none)."""
    if not os.path.exists(path):
        return set()
    return set(
        pd.read_csv(path, dtype=str, keep_default_na=False, usecols=["compound_id"])[
            "compound_id"
        ]
    )


def stage_run(
    models: list[str],
    run_dir: str,
    compounds: pd.DataFrame,
    chunk_size: int,
    workers: int = 1,
) -> None:
    """Score, with every model, the compounds it has not scored yet: one serve per model, chunked runs.

    A model with nothing to do is not served. Otherwise the missing compounds are split into chunks of
    ``chunk_size``; each chunk is one ``ersilia run`` under the same serve and is appended to
    ``preds/<model>.csv`` as soon as it is checked, so an interruption or a failed chunk loses only that
    chunk. With ``workers`` > 1, that many models are served and run at the same time, each worker in its
    own Ersilia session (``step23_w<k>``); serves are started one at a time. Each worker writes only its own
    models' files. Stops at the end if any chunk failed (re-running retries only what is missing).
    """
    preds_dir = os.path.join(run_dir, "preds")
    partial_dir = os.path.join(run_dir, "_partial")
    os.makedirs(preds_dir, exist_ok=True)
    os.makedirs(partial_dir, exist_ok=True)
    sessions = queue.Queue()
    for k in range(1, workers + 1):
        sessions.put(f"step23_w{k}" if workers > 1 else None)
    serve_lock = threading.Lock() if workers > 1 else None
    log_lock = threading.Lock()
    fail_lock = threading.Lock()
    failed = []

    def do_model(i, m):
        tag = f"[{i}/{len(models)}] {m}"

        def mlog(msg):
            with log_lock:
                log(f"{tag}: {msg.strip()}" if workers > 1 else msg)

        final = os.path.join(preds_dir, f"{m}.csv")
        todo = compounds[~compounds["compound_id"].isin(scored_ids(final))]
        if todo.empty:
            with log_lock:
                log(f"{tag}: all {len(compounds)} compounds done before, skipped")
            return
        parts = [todo.iloc[j : j + chunk_size] for j in range(0, len(todo), chunk_size)]
        with log_lock:
            log(f"{tag}: {len(todo)} compounds to score in {len(parts)} chunk(s)")
        chunks = []
        for j, part in enumerate(parts):
            inp = os.path.join(partial_dir, f"{m}_chunk{j:04d}_input.csv")
            out = os.path.join(partial_dir, f"{m}_chunk{j:04d}.csv")
            part[["smiles"]].to_csv(inp, index=False)
            if os.path.exists(out):
                os.remove(out)  # leftover of an interrupted run
            chunks.append((inp, out))

        def store(j, out):
            try:
                df = read_output(out, list(parts[j]["smiles"]))
            except ValueError as err:
                return str(err)
            df.insert(0, "compound_id", list(parts[j]["compound_id"]))
            if os.path.exists(final):
                old = pd.read_csv(final, dtype=str, keep_default_na=False)
                if list(old.columns) != list(df.columns):
                    return f"output columns differ from the stored ones in {os.path.relpath(final)}"
                df = pd.concat([old, df], ignore_index=True)
            tmp = final + ".part"
            df.to_csv(tmp, index=False)
            os.replace(tmp, final)
            os.remove(out)
            os.remove(chunks[j][0])
            return ""

        session = sessions.get()
        try:
            errors = run_model(m, chunks, mlog, store, session, serve_lock)
        finally:
            sessions.put(session)
        if errors:
            with fail_lock:
                with open(os.path.join(run_dir, "_failures.log"), "a") as fh:
                    fh.writelines(f"{datetime.now():%F %T}\t{m}\t{e}\n" for e in errors)
                failed.append(m)
            return
        mlog(f"    -> {os.path.relpath(final)}")

    if workers > 1:
        log(f"{workers} workers, one Ersilia session each")
    with ThreadPoolExecutor(max_workers=workers) as pool:
        for future in [pool.submit(do_model, i, m) for i, m in enumerate(models, 1)]:
            future.result()
    if failed:
        sys.exit(
            f"STOP: {len(failed)} models failed: {' '.join(sorted(failed))} (see _failures.log); re-run to retry them"
        )


def stage_map(
    models: list[str], run_dir: str, compounds: pd.DataFrame, partial: bool
) -> None:
    """Percentiles of the compounds in every tile and Chemical space cell, then step 22's maps."""
    members = pd.read_csv(os.path.join(atlas_dir, "20_tile_members.csv"))
    tiles = pd.read_csv(os.path.join(atlas_dir, "20_tiles.csv"))
    ids = list(compounds["compound_id"])
    keys = ["new:" + c for c in ids]
    needed = required_models(members)
    paths = {m: os.path.join(run_dir, "preds", f"{m}.csv") for m in needed}
    have = [m for m in needed if os.path.exists(paths[m])]
    incomplete = {m: len(set(ids) - scored_ids(paths[m])) for m in needed}
    incomplete = {m: n for m, n in incomplete.items() if n}
    if incomplete:
        detail = ", ".join(f"{m} ({n})" for m, n in list(incomplete.items())[:10])
        if len(incomplete) > 10:
            detail += f", ... ({len(incomplete) - 10} more)"
        if not partial:
            sys.exit(
                f"STOP: {len(incomplete)} models have not scored every compound (missing count): {detail}. "
                "Run the run stage."
            )
        log(f"--partial: unscored compounds are flat in these models' tiles: {detail}")
    outputs = {m: load_predictions(paths[m], ids) for m in have}
    for df in outputs.values():
        df.index = keys

    endpoints = list(members["endpoint"])
    values = pd.DataFrame(index=keys, columns=endpoints, dtype=float)
    check = []
    for e in endpoints:
        model, col = e.split(":", 1)
        found = model in outputs and col in outputs[model].columns
        if found:
            values[e] = outputs[model][col]
        status = (
            "found"
            if found
            else ("no_output" if model not in outputs else "column_missing")
        )
        check.append(
            {"endpoint": e, "status": status, "n_missing": int(values[e].isna().sum())}
        )
    check = pd.DataFrame(check)
    check.to_csv(os.path.join(run_dir, "23_column_check.csv"), index=False)
    gone = check[check["status"] == "column_missing"]
    if len(gone):
        log(
            f"FLAG: {len(gone)} tile columns are not in the live output (renamed in this release?): "
            + ", ".join(gone["endpoint"].head(10))
            + (" ..." if len(gone) > 10 else "")
        )
    nan_cells = int(values.isna().to_numpy().sum()) - int(
        (check["status"] != "found").sum()
    ) * len(keys)
    log(
        f"{len(endpoints)} tile columns; {int((check['status'] == 'found').sum())} found; "
        f"{nan_cells} missing values among the found columns (kept as missing)"
    )

    log(
        "tile percentiles against the reference library (reads the step 18 cache; a few minutes)"
    )
    tile_pct, col_pct = tile_percentiles_from_values(
        members,
        cache_dir,
        pd.read_csv(os.path.join(cache_dir, "endpoints_all.csv")),
        values,
    )
    tile_pct = tile_pct.reindex(columns=list(tiles["tile"]))
    empty = tile_pct.columns[tile_pct.isna().all()]
    log(
        f"{len(empty)} of {len(tiles)} tiles have no value for any compound (flat on the map)"
    )

    chem_models = list(ATLAS_CHEM_MODELS)
    if all(m in outputs for m in chem_models):
        chem = chem_space_live(pred_dir, som_dir, outputs)
        chem.index = keys
    else:
        log(
            "no Chemical space values (a projection model has no output); that country is flat"
        )
        chem = pd.DataFrame(index=keys)

    mols = compounds.rename(columns={"compound_id": "chembl_id"}).assign(key=keys)
    mols = mols[["key", "chembl_id", "name", "smiles"]]
    mols.to_csv(os.path.join(run_dir, "21_molecules.csv"), index=False)
    values.rename_axis("key").to_csv(os.path.join(run_dir, "21_column_values.csv"))
    col_pct.rename_axis("key").round(4).to_csv(
        os.path.join(run_dir, "21_column_percentiles.csv")
    )
    tile_pct.rename_axis("key").round(4).to_csv(
        os.path.join(run_dir, "21_tile_percentiles.csv")
    )
    # Drawn value, as in step 21: the library percentile of the local consensus of the tile's province.
    log(f"drawn values: local consensus over sigma {ATLAS_DRAW_SIGMA} cells")
    drawn = consensus_tile_percentiles(
        members,
        pd.read_csv(os.path.join(atlas_dir, "20_atlas_layout.csv")),
        cache_dir,
        pd.read_csv(os.path.join(cache_dir, "endpoints_all.csv")),
        col_pct,
        ATLAS_DRAW_SIGMA,
    ).reindex(columns=list(tiles["tile"]))
    drawn.join(chem).rename_axis("key").round(4).to_csv(
        os.path.join(run_dir, "21_percentiles.csv")
    )
    write_layout_fingerprint(atlas_dir, run_dir)

    maps_dir = os.path.join(run_dir, "maps")
    log("drawing the maps with step 22 (percentile mode)")
    res = subprocess.run(
        [
            sys.executable,
            terrain_script,
            "--molecule-dir",
            run_dir,
            "--out",
            maps_dir,
            "--all",
            "--mode",
            "percentile",
            "--export-arrays",  # 22_terrain_arrays_percentile.npz: step 27 reads a run's maps from it
        ],
        check=False,
    )
    if res.returncode != 0:
        sys.exit("ERROR: step 22 failed")
    log(f"maps: {os.path.relpath(os.path.join(maps_dir, 'png'))}")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument(
        "--input", required=True, help="CSV with compound_id, name, smiles."
    )
    parser.add_argument(
        "--run",
        required=True,
        help="Run name: the output folder under output/23_terrain_new_compounds/.",
    )
    parser.add_argument(
        "--stage", choices=["check", "run", "map", "all"], default="all"
    )
    parser.add_argument(
        "--workers",
        type=int,
        default=1,
        help="Models served and run at the same time, each in its own Ersilia session (default 1).",
    )
    parser.add_argument(
        "--chunk-size",
        type=int,
        default=CHUNK_SIZE,
        help=f"Compounds per `ersilia run` call; all chunks share one serve (default {CHUNK_SIZE}).",
    )
    parser.add_argument(
        "--models",
        nargs="+",
        help="Only these models (trials); the map then needs --partial.",
    )
    parser.add_argument(
        "--partial",
        action="store_true",
        help="Draw maps even when some required models have no output (trials only; their tiles are flat).",
    )
    args = parser.parse_args()
    if args.workers < 1 or args.chunk_size < 1:
        sys.exit("ERROR: --workers and --chunk-size must be at least 1")
    if not ID_RE.fullmatch(args.run):
        sys.exit("ERROR: --run must be letters, digits, '_', '.' or '-'")

    run_dir = os.path.abspath(os.path.join(output_root, args.run))
    os.makedirs(run_dir, exist_ok=True)
    compounds = prepare_inputs(args.input, os.path.join(run_dir, "inputs"))
    log(f"run {args.run}: {len(compounds)} compounds")

    members = pd.read_csv(os.path.join(atlas_dir, "20_tile_members.csv"))
    models = required_models(members)
    if args.models:
        unknown = sorted(set(args.models) - set(models))
        if unknown:
            sys.exit(f"ERROR: not atlas models: {unknown}")
        models = [m for m in models if m in args.models]
    log(f"{len(models)} models")

    if shutil.which("ersilia") is None and args.stage != "map":
        sys.exit("ERROR: ersilia CLI not on PATH")
    if args.stage in ("check", "all"):
        stage_check(models, run_dir)
    if args.stage in ("run", "all"):
        stage_run(models, run_dir, compounds, args.chunk_size, args.workers)
    if args.stage in ("map", "all"):
        stage_map(models, run_dir, compounds, args.partial)


if __name__ == "__main__":
    main()

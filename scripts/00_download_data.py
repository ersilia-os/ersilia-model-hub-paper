"""Download and stage all input data needed for the analysis pipeline.

Run this script once before any other analysis script. It runs seven stages in order:

1. Companion repos — published data of companion repos, downloaded from their storage in the
   public ``eosvc-public`` S3 bucket (sibling clones are never read). See ``COMPANION_SOURCES``.
2. GitHub — compound lists from public GitHub URLs. See ``GITHUB_SOURCES``.
3. Airtable — the model metadata snapshot dated ``AIRTABLE_SNAPSHOT_DATE`` (``src/default.py``),
   committed to git in ``config/``. A new snapshot is downloaded only when that date is set by
   hand to today; a missing snapshot for any other date stops the script.
4. run_columns — the output-column table (name, type, direction, description) of every model
   listed in stage 5, from its GitHub repo at the release tag the snapshot gives. Also the
   ``model/checkpoints/reports.csv`` of each pathogen model in ``config/pathogens_of_interest.csv``
   (internal sub-model name -> public output column), at the same tag.
5. Isaura — reference-library predictions of every Ready Annotation model in the snapshot, plus
   ``EXTRA_ISAURA_MODELS`` (physicochemical descriptors and the Projection models). The
   major version of every model comes from the snapshot.
6. Validation — reports Isaura models whose file is missing or does not cover the whole library.
7. eosquality artifacts — the pre-fitted eosquality models (``<eos_id>_<vN>_domain.zip``) of the
   public eosquality store, for step 17. Needs eosquality >= 0.4.0 (``catalog()`` / ``fetch()``;
   0.4.1 is in the ``paper`` env); skipped with a message where it is not installed.

Every stage is skip-if-exists: to re-stage a file after an upstream update, delete the local copy
and re-run. This repo's own eosvc storage is not used here; pull or push it with the ``eosvc`` CLI.
Background notes on the upstream data (known issues, unused subsets, manually placed inputs) are in
the ``00_download_data.py`` section of ``scripts/README.md``.

Usage
-----
    python 00_download_data.py                 # all stages
    python 00_download_data.py --skip-isaura   # skip stages 5-6 (much faster)
    python 00_download_data.py --only eos2b6f eos8bpb   # stages 5-6 for just these models, then exit
    python 00_download_data.py --isaura-models config/28_literature_models.csv   # all stages, Isaura
                                                # restricted to the model_id column of this CSV
    python 00_download_data.py --eosquality-only        # stage 7 only

Outputs
-------
    data/raw/euopenscreen_data/            EU OpenScreen merged data, binarised assays, subsets
    data/raw/coadd_data/                   CoAdd binarised tasks and screening-library SMILES
    data/raw/chembl_model_reports/         ChEMBL model per-fold reports and summaries
    data/raw/chembl_model_datasets/        ChEMBL model training sets (steps 05-06 leakage filter)
    data/raw/chembl_curation/              ChEMBL curation summaries
    data/raw/lazyqsar_benchmark/           LazyQSAR benchmark results
    data/raw/compound_lists/               reference library and DrugBank SMILES
    data/raw/run_columns/{model_id}_{release}_run_columns.csv
    data/raw/chembl_model_reports/hub_reports/{model_id}_{release}_reports.csv
    config/airtable_metadata_{YYYYMMDD}.csv   (committed to git)
    data/processed/isaura_preds_ref_library/{model_id}_{vMajor}.csv
    data/raw/eosquality_artifacts/{model_id}_{vN}_domain.zip
"""

import argparse
import ast
import io
import json
import os
import re
import sys
import xml.etree.ElementTree as ET
from datetime import datetime
from urllib.parse import quote

import pandas as pd
import requests

root = os.path.dirname(os.path.abspath(__file__))
sys.path.append(os.path.join(root, "..", "src"))

from airtable_utils import load_airtable_metadata, reflib_version
from default import (
    AIRTABLE_BASE_ID,
    AIRTABLE_METADATA_FILE,
    AIRTABLE_SHARE_URL,
    AIRTABLE_SNAPSHOT_DATE,
    AIRTABLE_VIEW_ID,
    DRUGBANK_URL,
    EOSVC_PUBLIC_URL,
    EQ_ARTIFACTS_SUBDIR,
    EXTRA_ISAURA_MODELS,
    HUB_REPORTS_SUBDIR,
    HUB_REPORTS_URL,
    ISAURA_PREDS_SUBDIR,
    LAZYQSAR_VERSION,
    MLB_DEFAULTS_URL,
    REFERENCE_LIBRARY_URL,
    RUN_COLUMNS_HEADER,
    RUN_COLUMNS_URL,
)

try:  # isaura is optional so stage 7 can run where it is missing; both are in the `paper` env
    from isaura_utils import download_from_isaura
except ImportError:
    download_from_isaura = None

repo_root = os.path.abspath(os.path.join(root, ".."))
config_dir = os.path.join(repo_root, "config")
raw_dir = os.path.join(repo_root, "data", "raw")
compound_lists_dir = os.path.join(raw_dir, "compound_lists")
run_columns_dir = os.path.join(raw_dir, "run_columns")
isaura_dir = os.path.join(repo_root, "data", "processed", ISAURA_PREDS_SUBDIR)
os.makedirs(compound_lists_dir, exist_ok=True)
os.makedirs(run_columns_dir, exist_ok=True)
os.makedirs(isaura_dir, exist_ok=True)

reference_library_path = os.path.join(
    compound_lists_dir, "reference_library_smiles.csv"
)


# =============================================================================
# Sources
# =============================================================================

# Stage 1. Each entry: repo (its prefix in the bucket), src_dir (folder within the repo), dst_dir,
# and optionally `recursive` (files one subfolder down, e.g. per pathogen) and `include` (a
# filename filter).

# Small per-pathogen ChEMBL curation SUMMARY tables (never the per-molecule datasets).
CURATION_SUMMARY_FILES = {
    "21_curation_summary.csv",
    "21_curation_stats.csv",
    "21_curation_categories.csv",
    "22_binarisation_summary.csv",
    "22_cutoff_sensitivity.csv",
    "23_pool_summary.csv",
    "23_chemspace_partition.csv",
    "23_first_pass.csv",
    "24_cv_summary.csv",
    "25_pool_summary.csv",
    "25_merge_log.csv",
    "26_cv_summary.csv",
}
CURATION_GENERAL_FILES = {
    "27_master_table.csv",
    "27_cutoff_sensitivity.csv",
    "27_final_data_overlap.csv",
    "27_chembl_space.json",
    "27_chembl_coverage.csv",
}

euos_dir = os.path.join(raw_dir, "euopenscreen_data")
coadd_dir = os.path.join(raw_dir, "coadd_data")
chembl_reports_dir = os.path.join(raw_dir, "chembl_model_reports")
chembl_curation_dir = os.path.join(raw_dir, "chembl_curation")

# NOTE: config/ecoli_endpoints_summary.csv (strain, assay, cutoff and training-set size of every
# E. coli endpoint, read by step 12) is curated by hand and committed. Its training sizes came from
# a per-column model table (16_model_table_by_column.tsv) that is not in any companion repo yet, so
# they cannot be regenerated. Route it through this section once that table is published.

# NOTE: config/atlas_molecules.csv (214 example molecules for the endpoints atlas, step 21) is committed, not
# downloaded: it was built by tools/select_atlas_molecules.py from the ChEMBL REST API (ChEMBL_37, release
# 2026-05-01) and the library keys, with seed 42. Re-run that tool to refresh it against a newer ChEMBL.

# NOTE: the endpoint-pair matrix of the atlas is NOT downloaded here: it is pipeline output, computed by
# steps 18 (endpoint cache) and 19 (pair statistics, as a SLURM job array or locally; its merge also writes the
# slim file step 20 reads) into output/19_endpoint_pairs/, stored in this repo's eosvc
# (`eosvc download --path output/19_endpoint_pairs`).

# NOTE: config/28_literature_compounds.csv (the literature-derived new-class compounds, 46 candidates + 6
# rejected = 52 rows) has no automated source and never will have a single one: each row is hand-curated from a
# specific paper, and the structures come one at a time from PubChem CIDs, PDB ligands or SIs. It therefore
# lives in config/ and is committed to git. 27 of the 52 rows have an empty `smiles` and
# structure_status=pending: those structures sit in paywalled SIs and must be transcribed by hand; NEVER fill
# one in by guessing. Provenance for every row is in docs/2026-12-05_literature_new_classes.md. The novelty
# verdicts in that file are ChEMBL-based PROXIES; a true training-set check needs
# data/raw/training_data_annotation/ plus eosquality's trn_match/trn_scaffold, as used by step 17.

# NOTE: the MolPort SMILES -> catalogue-ID map (data/raw/molport/Molport_Screening_Compounds_5.3M_smiles_ids.csv),
# read by step 26, is NOT downloaded here: it lives only in this repo's eosvc
# (`eosvc download --path data/raw/molport`).

# NOTE: the predictions of the 15 ChEMBL antimicrobial models (v1) on the EU-OPENSCREEN, CO-ADD and MolPort
# libraries are NOT downloaded here: they were computed on the AI2050 cluster and live only in this repo's eosvc,
# under data/raw/chembl_predictions/{euopenscreen,coadd,molport}/{eosid}_v1.csv with the input SMILES in
# inputs/ (`eosvc download --path data/raw/chembl_predictions`).
COMPANION_SOURCES = [
    {
        "description": "EU OpenScreen — merged",
        "repo": "eu-openscreen-antimicrobial-tasks",
        "src_dir": "data/processed/02_merged",
        "dst_dir": os.path.join(euos_dir, "02_merged"),
    },
    {
        "description": "EU OpenScreen — binarised assays",
        "repo": "eu-openscreen-antimicrobial-tasks",
        "src_dir": "data/processed/02_binarised_assays",
        "dst_dir": os.path.join(euos_dir, "02_binarised_assays"),
    },
    {
        "description": "EU OpenScreen — primary assays manual annotation",
        "repo": "eu-openscreen-antimicrobial-tasks",
        "src_dir": "data/config",
        "dst_dir": euos_dir,
        "include": lambda f: f == "primary_assays_manual.csv",
    },
    {
        "description": "EU OpenScreen — subsets (exclusivity, secondary, abx similarity)",
        "repo": "eu-openscreen-antimicrobial-tasks",
        "src_dir": "output/06_subset_data",
        "dst_dir": os.path.join(euos_dir, "06_subset_data"),
        "recursive": True,
    },
    {
        "description": "ChEMBL models — per-fold CV reports",
        "repo": "chembl-antimicrobial-models",
        "src_dir": "output/09_reports",
        "dst_dir": chembl_reports_dir,
        "recursive": True,
    },
    {
        "description": "ChEMBL models — aggregated summary",
        "repo": "chembl-antimicrobial-models",
        "src_dir": "output/10_reports",
        "dst_dir": os.path.join(chembl_reports_dir, "10_reports"),
        "include": lambda f: f.endswith(".csv"),
    },
    # Training InChIKeys for the leakage (dedup) filter of steps 05-06. CSVs only (skips the PNG).
    {
        "description": "ChEMBL models — training datasets",
        "repo": "chembl-antimicrobial-models",
        "src_dir": "output/07_datasets",
        "dst_dir": os.path.join(raw_dir, "chembl_model_datasets"),
        "recursive": True,
        "include": lambda f: f.endswith(".csv"),
    },
    {
        "description": "ChEMBL models — scaffold-split vs random-split AUROC",
        "repo": "chembl-antimicrobial-models",
        "src_dir": "output/09c_scaffold_vs_random",
        "dst_dir": os.path.join(chembl_reports_dir, "09c_scaffold_vs_random"),
        "include": lambda f: f == "09c_delta_auroc.csv",
    },
    # Inhibition and MIC tasks share per-strain file names, so they keep separate folders.
    {
        "description": "CoAdd — binarised inhibition tasks",
        "repo": "coadd-binary-tasks",
        "src_dir": "data/processed/coadd/03_binarised_inhibition",
        "dst_dir": os.path.join(coadd_dir, "03_binarised_inhibition"),
    },
    {
        "description": "CoAdd — binarised MIC tasks",
        "repo": "coadd-binary-tasks",
        "src_dir": "data/processed/coadd/05_binarised_mic",
        "dst_dir": os.path.join(coadd_dir, "05_binarised_mic"),
    },
    {
        "description": "CoAdd — screening library SMILES (input of the ChEMBL model predictions)",
        "repo": "coadd-binary-tasks",
        "src_dir": "data/processed/coadd",
        "dst_dir": coadd_dir,
        "include": lambda f: f == "00_smiles_info.csv",
    },
    {
        "description": "ChEMBL curation — per-pathogen step 21-26 summaries",
        "repo": "chembl-antimicrobial-tasks",
        "src_dir": "output/stage4",
        "dst_dir": chembl_curation_dir,
        "recursive": True,
        "include": lambda f: f in CURATION_SUMMARY_FILES,
    },
    {
        "description": "ChEMBL curation — step 27 aggregate tables",
        "repo": "chembl-antimicrobial-tasks",
        "src_dir": "output/stage4/general_plots",
        "dst_dir": os.path.join(chembl_curation_dir, "general"),
        "include": lambda f: f in CURATION_GENERAL_FILES,
    },
    {
        "description": f"LazyQSAR {LAZYQSAR_VERSION} benchmark results",
        "repo": "ersilia-ml-benchmark",
        "src_dir": f"output/lazyqsar/{LAZYQSAR_VERSION}",
        "dst_dir": os.path.join(raw_dir, "lazyqsar_benchmark"),
        "include": lambda f: f == "all_results.csv",
    },
]

# Stage 2. Each entry: url, output path, and the source column renamed to the SMILES column name
# the pipeline expects. Duplicate SMILES are removed on download.
GITHUB_SOURCES = [
    {
        "description": "Ersilia reference library",
        "url": REFERENCE_LIBRARY_URL,
        "path": reference_library_path,
        "rename": {"standardized_smiles": "input"},
    },
    {
        "description": "DrugBank",
        "url": DRUGBANK_URL,
        "path": os.path.join(compound_lists_dir, "drugbank_smiles.csv"),
        "rename": {"Smiles": "smiles"},
    },
]


# =============================================================================
# Stage 1 — Companion repos
# =============================================================================

_S3_NS = {"s3": "http://s3.amazonaws.com/doc/2006-03-01/"}


def list_eosvc_files(repo: str, src_dir: str, recursive: bool = False) -> list[str]:
    """List published files under a companion repo folder in the public eosvc bucket.

    Parameters
    ----------
    repo : str
        Companion repo name, which is also its top-level prefix in the bucket.
    src_dir : str
        Folder within the companion repo, e.g. ``output/10_reports``.
    recursive : bool
        If False, return only files directly in ``src_dir``. If True, return only files one
        subfolder down (``{subdir}/{file}``).

    Returns
    -------
    list of str
        Paths relative to ``src_dir``, sorted.
    """
    prefix = f"{repo}/{src_dir.strip('/')}/"
    params = {"list-type": "2", "prefix": prefix}
    if not recursive:
        params["delimiter"] = "/"
    rel_paths = []
    while True:
        resp = requests.get(f"{EOSVC_PUBLIC_URL}/", params=params, timeout=60)
        resp.raise_for_status()
        tree = ET.fromstring(resp.content)
        for key in tree.iterfind("s3:Contents/s3:Key", _S3_NS):
            rel = key.text[len(prefix) :]
            if (
                rel
                and not rel.endswith("/")
                and rel.count("/") == (1 if recursive else 0)
            ):
                rel_paths.append(rel)
        token = tree.find("s3:NextContinuationToken", _S3_NS)
        if token is None:
            break
        params["continuation-token"] = token.text
    return sorted(rel_paths)


def fetch_companion_source(source: dict) -> None:
    """Download one companion-repo source into its ``dst_dir``, skipping files already present.

    Files are written to a temporary name first, so an interrupted download never leaves a
    truncated file that a later run would mistake for a complete one.
    """
    rel_paths = list_eosvc_files(
        source["repo"], source["src_dir"], source.get("recursive", False)
    )
    include = source.get("include")
    if include:
        rel_paths = [r for r in rel_paths if include(os.path.basename(r))]
    base_url = f"{EOSVC_PUBLIC_URL}/{source['repo']}/{source['src_dir'].strip('/')}"
    print(f"\n{source['description']}\n  Source: {base_url}/")
    if not rel_paths:
        print("  WARNING: no matching files published in eosvc.")
        return
    n_existing = 0
    for rel in rel_paths:
        out_path = os.path.join(source["dst_dir"], rel)
        if os.path.exists(out_path):
            n_existing += 1
            continue
        os.makedirs(os.path.dirname(out_path), exist_ok=True)
        resp = requests.get(f"{base_url}/{quote(rel)}", stream=True, timeout=120)
        resp.raise_for_status()
        tmp_path = out_path + ".part"
        with open(tmp_path, "wb") as f:
            f.writelines(resp.iter_content(chunk_size=1 << 20))
        os.replace(tmp_path, out_path)
    print(
        f"  {len(rel_paths) - n_existing} downloaded, {n_existing} already present "
        f"(of {len(rel_paths)} published)."
    )


def stage_companion_repos() -> None:
    """Stage 1: download every source in ``COMPANION_SOURCES``."""
    for source in COMPANION_SOURCES:
        fetch_companion_source(source)


# =============================================================================
# Stage 2 — GitHub
# =============================================================================


def stage_github() -> None:
    """Stage 2: download every compound list in ``GITHUB_SOURCES``."""
    for source in GITHUB_SOURCES:
        print(f"\n{source['description']}")
        if os.path.exists(source["path"]):
            print("  Already present.")
            continue
        resp = requests.get(source["url"], timeout=60)
        resp.raise_for_status()
        df = pd.read_csv(io.StringIO(resp.text)).rename(columns=source["rename"])
        smiles_col = next(iter(source["rename"].values()))
        n_before = len(df)
        df = df.drop_duplicates(subset=[smiles_col])
        df.to_csv(source["path"], index=False)
        print(
            f"  -> {os.path.relpath(source['path'], repo_root)} ({len(df)} compounds, "
            f"{n_before - len(df)} duplicate SMILES removed)"
        )


def stage_polaris_reference() -> None:
    """Stage 2 (cont.): Polaris leaderboard reference scores for the LazyQSAR benchmark plot.

    Reads the ``benchmarks`` (best score) and ``metrics`` (official metric) dictionaries of
    ersilia-ml-benchmark's ``defaults.py`` at the commit pinned in ``MLB_DEFAULTS_URL`` with
    ``ast.literal_eval``, so the file is parsed, never executed. Skip-if-exists.
    """
    path = os.path.join(raw_dir, "lazyqsar_benchmark", "polaris_reference.csv")
    print("\nPolaris reference scores (ersilia-ml-benchmark defaults.py)")
    if os.path.exists(path):
        print("  Already present.")
        return
    resp = requests.get(MLB_DEFAULTS_URL, timeout=60)
    resp.raise_for_status()
    values = {}
    for node in ast.parse(resp.text).body:
        if isinstance(node, ast.Assign) and len(node.targets) == 1:
            name = getattr(node.targets[0], "id", None)
            if name in ("benchmarks", "metrics"):
                values[name] = ast.literal_eval(node.value)
    table = pd.DataFrame(
        {"benchmark": list(values["benchmarks"]),
         "leaderboard_best": list(values["benchmarks"].values())}
    )
    table["metric"] = table["benchmark"].map(values["metrics"])
    os.makedirs(os.path.dirname(path), exist_ok=True)
    table.to_csv(path, index=False)
    print(f"  {len(table)} benchmarks -> {os.path.relpath(path, repo_root)}")


# =============================================================================
# Stage 3 — Airtable
# =============================================================================


def download_airtable_snapshot(path: str) -> None:
    """Download the shared Airtable view as CSV into ``path``, exactly as exported.

    ``keep_default_na=False`` matters: ``None`` is a legitimate License value, and pandas' default
    NA set would blank it on the round-trip. The Status remap is applied on load, not here.
    """
    session = requests.Session()
    session.headers.update(
        {
            "User-Agent": "Mozilla/5.0 (X11; Linux x86_64) AppleWebKit/537.36 Chrome/120.0.0.0 Safari/537.36"
        }
    )
    resp = session.get(AIRTABLE_SHARE_URL, timeout=30)
    resp.raise_for_status()
    m = re.search(r"initData\s*=\s*(\{)", resp.text)
    if not m:
        raise RuntimeError(
            "Could not parse the Airtable share page; its structure may have changed."
        )
    init, _ = json.JSONDecoder().raw_decode(resp.text, m.start(1))
    csv_resp = session.get(
        f"https://airtable.com/v0.3/view/{AIRTABLE_VIEW_ID}/downloadCsv",
        params={"accessPolicy": init["accessPolicy"]},
        headers={
            "Accept": "*/*",
            "x-csrf-token": init["csrfToken"],
            "x-airtable-application-id": AIRTABLE_BASE_ID,
            "x-requested-with": "XMLHttpRequest",
            "x-time-zone": "UTC",
            "x-user-locale": "en-US",
            "Referer": AIRTABLE_SHARE_URL,
        },
        timeout=60,
    )
    csv_resp.raise_for_status()
    df = pd.read_csv(
        io.BytesIO(csv_resp.content), encoding="utf-8-sig", keep_default_na=False
    )
    df.to_csv(path, index=False)


def stage_airtable() -> pd.DataFrame:
    """Stage 3: load the dated snapshot, downloading it only when it is dated today.

    The snapshot is committed to git in ``config/``. A missing file is downloaded only when
    ``AIRTABLE_SNAPSHOT_DATE`` is today: Airtable keeps no history, so a download on any other day
    would store a later state of the catalogue under the pinned date.

    Raises
    ------
    SystemExit
        If the snapshot is missing and ``AIRTABLE_SNAPSHOT_DATE`` is not today.
    """
    path = os.path.join(config_dir, AIRTABLE_METADATA_FILE)
    print(f"\nAirtable snapshot {AIRTABLE_SNAPSHOT_DATE}")
    if os.path.exists(path):
        print("  Already present.")
    elif AIRTABLE_SNAPSHOT_DATE != datetime.now().astimezone().date().isoformat():
        sys.exit(
            f"ERROR: {os.path.relpath(path, repo_root)} is missing. It is committed to git: "
            "restore it with `git checkout -- config/`. To take a new snapshot instead, set "
            "AIRTABLE_SNAPSHOT_DATE in src/default.py to today's date and re-run."
        )
    else:
        download_airtable_snapshot(path)
        print(f"  -> {os.path.relpath(path, repo_root)}")
    meta = load_airtable_metadata(path)
    print(
        f"  {len(meta)} models, {(meta['Status'] == 'Ready').sum()} Ready after remap"
    )
    return meta


# =============================================================================
# Stage 4 — run_columns
# =============================================================================


def run_columns_path(model_id: str, release: str) -> str:
    """Local path of a model's run_columns.csv; the release is in the name, so it is pinned."""
    return os.path.join(run_columns_dir, f"{model_id}_{release}_run_columns.csv")


def stage_run_columns(models: list[tuple[str, str | None]], meta: pd.DataFrame) -> None:
    """Stage 4: fetch the run_columns.csv of each model not already on disk, and check each file.

    A model without a release, a failed download, a file without the expected header, or a row
    count that differs from the snapshot's Output Dimension prints a WARNING and the stage carries
    on; nothing is dropped. Files are written under a temporary name first.
    """
    print(f"\nrun_columns ({len(models)} models)")
    info = meta.set_index("Identifier")
    n_new = 0
    warnings = []
    for model_id, _ in models:
        release = str(info["Release"].get(model_id, "")).strip()
        if not release:
            warnings.append(f"{model_id}: no release in the snapshot")
            continue
        path = run_columns_path(model_id, release)
        if not os.path.exists(path):
            try:
                resp = requests.get(
                    RUN_COLUMNS_URL.format(model_id=model_id, tag=release), timeout=60
                )
                resp.raise_for_status()
            except requests.RequestException as e:
                warnings.append(
                    f"{model_id} {release}: download failed: {str(e)[:120]}"
                )
                continue
            with open(path + ".part", "wb") as f:
                f.write(resp.content)
            os.replace(path + ".part", path)
            n_new += 1
        # keep_default_na=False: a name or description such as "None" or "NA" must stay text.
        df = pd.read_csv(path, dtype=str, keep_default_na=False)
        if list(df.columns) != RUN_COLUMNS_HEADER:
            warnings.append(
                f"{model_id} {release}: columns {list(df.columns)}, expected {RUN_COLUMNS_HEADER}"
            )
            continue
        expected = info["Output Dimension"].get(model_id)
        if pd.notna(expected) and expected > 0 and len(df) != int(expected):
            warnings.append(
                f"{model_id} {release}: {len(df)} rows, Output Dimension is {int(expected)}"
            )
    print(f"  {n_new} downloaded, {len(warnings)} warning(s).")
    for line in warnings:
        print(f"  WARNING: {line}")


def stage_hub_reports(meta: pd.DataFrame) -> None:
    """Stage 4 (cont.): fetch model/checkpoints/reports.csv of each pathogen model not already on disk.

    One file per model of ``config/pathogens_of_interest.csv`` at the snapshot's release tag. A model
    without a release, a failed download or a file without ``original_name`` / ``model_name`` prints a
    WARNING and the stage carries on.
    """
    out_dir = os.path.join(raw_dir, "chembl_model_reports", HUB_REPORTS_SUBDIR)
    os.makedirs(out_dir, exist_ok=True)
    model_ids = pd.read_csv(os.path.join(config_dir, "pathogens_of_interest.csv"))["eosid"].tolist()
    print(f"\nHub reports.csv ({len(model_ids)} pathogen models)")
    release_of = meta.set_index("Identifier")["Release"]
    n_new, warnings = 0, []
    for model_id in model_ids:
        release = str(release_of.get(model_id, "")).strip()
        if not release:
            warnings.append(f"{model_id}: no release in the snapshot")
            continue
        path = os.path.join(out_dir, f"{model_id}_{release}_reports.csv")
        if not os.path.exists(path):
            try:
                resp = requests.get(HUB_REPORTS_URL.format(model_id=model_id, tag=release), timeout=60)
                resp.raise_for_status()
            except requests.RequestException as e:
                warnings.append(f"{model_id} {release}: download failed: {str(e)[:120]}")
                continue
            with open(path + ".part", "wb") as f:
                f.write(resp.content)
            os.replace(path + ".part", path)
            n_new += 1
        cols = pd.read_csv(path, nrows=0).columns
        if not {"original_name", "model_name"} <= set(cols):
            warnings.append(f"{model_id} {release}: no original_name / model_name columns")
    print(f"  {n_new} downloaded, {len(warnings)} warning(s).")
    for line in warnings:
        print(f"  WARNING: {line}")


# =============================================================================
# Stage 5 — Isaura
# =============================================================================


def isaura_models(meta: pd.DataFrame) -> list[tuple[str, str | None]]:
    """Every model to fetch from Isaura, with its major version from the snapshot (or its override).

    Ready Annotation models, plus ``EXTRA_ISAURA_MODELS`` (Representation models the pipeline also
    needs). The version is None when the model has no release in the snapshot.
    """
    ready_annotation = meta.loc[
        (meta["Task"] == "Annotation") & (meta["Status"] == "Ready"), "Identifier"
    ].tolist()
    models = []
    for model_id in ready_annotation + list(EXTRA_ISAURA_MODELS):
        try:
            models.append((model_id, reflib_version(model_id, meta)))
        except ValueError:
            models.append((model_id, None))
    return models


# NOTE: eos7ye0_v1.csv (ChemFH) was not fetched from Isaura: it was staged by hand on 2026-12-15 as
# eos7ye0_v3.csv from a zip of 136 per-chunk prediction files (eos7ye0_v3_000.csv ... _135.csv) joined
# in chunk order (1,355,109 rows, same key and input order as the other Isaura files, no empty values),
# and renamed to v1 by the 2026-12-19 version reset (tools/relabel_reset_v1.py). Because the file is on
# disk, this stage skips it; Isaura serves eos7ye0 v1 since the reset, so deleting it re-fetches it.
def stage_isaura(models: list[tuple[str, str | None]]) -> None:
    """Stage 5: fetch reference-library predictions for each model not already on disk."""
    if download_from_isaura is None:
        sys.exit("isaura is not installed in this environment: run the Isaura stage in the paper env.")
    print(f"\nIsaura predictions for the reference library ({len(models)} models)")
    for model_id, version in models:
        if version is None:
            print(f"  WARNING: {model_id} has no release in the snapshot.")
            continue
        if os.path.exists(os.path.join(isaura_dir, f"{model_id}_{version}.csv")):
            continue
        print(f"  Fetching {model_id} {version}...")
        try:
            download_from_isaura(
                model_id=model_id,
                model_version=version,
                input_csv=reference_library_path,
                output_path=isaura_dir,
            )
        except (Exception, SystemExit) as e:  # noqa: BLE001 — isaura exits instead of raising
            print(f"  WARNING: {model_id} {version} not available or failed: {e}")


# =============================================================================
# Stage 6 — Validation
# =============================================================================


def count_rows(path: str) -> int:
    """Number of data rows in a CSV, without loading it into memory."""
    with open(path, "rb") as f:
        return sum(1 for _ in f) - 1


def validate(models: list[tuple[str, str | None]]) -> None:
    """Stage 6: report Isaura models with a missing file or fewer rows than the reference library."""
    n_ref = count_rows(reference_library_path)
    missing, incomplete = [], []
    for model_id, version in models:
        path = os.path.join(isaura_dir, f"{model_id}_{version}.csv")
        if version is None or not os.path.exists(path):
            missing.append(f"{model_id} ({version or 'no release'})")
            continue
        n_rows = count_rows(path)
        if n_rows < n_ref:
            incomplete.append(f"{model_id} {version}: {n_rows:,}/{n_ref:,} rows")

    print(
        f"\n--- Validation: {len(models)} Isaura models, reference library {n_ref:,} compounds ---"
    )
    print(f"Missing files ({len(missing)}): {', '.join(missing) or 'none'}")
    print(f"Incomplete files ({len(incomplete)}):" + ("" if incomplete else " none"))
    for line in incomplete:
        print(f"  {line}")


# =============================================================================
# Stage 7 — eosquality artifacts
# =============================================================================


def stage_eosquality_artifacts() -> None:
    """Stage 7: fetch every pre-fitted eosquality model of the public store into data/raw/.

    One ``<eos_id>_<vN>_domain.zip`` per Ersilia model (reference and training modalities, fitted on the
    Ersilia reference library v0). Uses ``eosquality.catalog()`` / ``eosquality.fetch()``, so it needs an
    eosquality that has them (0.4.1 or later). A file already present
    with the stored size is kept; a file of the same name but another size (e.g. one fitted by an older
    eosquality, which the current one refuses to read) is replaced. Used by step 17. The zips embed the
    training molecules.
    """
    try:
        import eosquality
    except ImportError:
        eosquality = None
    if eosquality is None or not hasattr(eosquality, "catalog"):
        print(
            "\n[SKIP] eosquality >= 0.4.0 is not installed here: run `00_download_data.py --eosquality-only` "
            "in an env with eosquality >= 0.4.0 (the paper env) to fetch the pre-fitted artifacts (step 17)."
        )
        return

    out_dir = os.path.join(raw_dir, EQ_ARTIFACTS_SUBDIR)
    os.makedirs(out_dir, exist_ok=True)
    store = eosquality.catalog()
    versions = ", ".join(sorted(set(store["eosquality_version"].dropna())))
    print(f"\nPre-fitted eosquality models: {len(store)} in the store (fitted with eosquality {versions})")
    for row in store.itertuples():
        name = f"{row.eos_id}_{row.version}_domain.zip"
        path = os.path.join(out_dir, name)
        stale = os.path.exists(path) and os.path.getsize(path) != row.size
        if os.path.exists(path) and not stale:
            continue
        print(f"  {'replacing' if stale else 'fetching'}: {name} ({row.size / 1e6:.0f} MB)", flush=True)
        eosquality.fetch(row.eos_id, out_dir, version=row.version, force=stale)


# =============================================================================
# Main
# =============================================================================


def main() -> None:
    parser = argparse.ArgumentParser(description="Download and stage all input data.")
    parser.add_argument(
        "--skip-isaura",
        action="store_true",
        help="Skip the Isaura predictions and their validation (much faster).",
    )
    parser.add_argument(
        "--only",
        nargs="+",
        metavar="MODEL",
        default=None,
        help="Fetch only these models from Isaura (major version from the snapshot), then exit. "
        "The reference library must already be staged.",
    )
    parser.add_argument(
        "--isaura-models",
        metavar="CSV",
        default=None,
        help="Run every stage, but restrict the Isaura stages to the model IDs in this CSV's `model_id` "
        "column (e.g. config/28_literature_models.csv). Default: every model of the snapshot.",
    )
    parser.add_argument(
        "--eosquality-only",
        action="store_true",
        help="Fetch only the pre-fitted eosquality artifacts (stage 7), then exit.",
    )
    args = parser.parse_args()

    if args.eosquality_only:
        stage_eosquality_artifacts()
        return
    if args.only:
        if not os.path.exists(reference_library_path):
            sys.exit(f"Reference library not staged yet: {reference_library_path}. Run without --only first.")
        meta = load_airtable_metadata(verbose=False)
        models = []
        for model_id in args.only:
            try:
                models.append((model_id, reflib_version(model_id, meta)))
            except ValueError:
                models.append((model_id, None))
        stage_isaura(models)
        validate(models)
        return

    stage_companion_repos()
    stage_github()
    stage_polaris_reference()
    meta = stage_airtable()
    models = isaura_models(meta)
    stage_run_columns(models, meta)
    stage_hub_reports(meta)
    if args.isaura_models:
        # Added for step 28, which needs reference-library backgrounds for the literature models only.
        wanted = set(pd.read_csv(args.isaura_models)["model_id"].astype(str).str.strip())
        missing = sorted(wanted - {m for m, _ in models})
        models = [(m, v) for m, v in models if m in wanted]  # Isaura stages only
        print(f"--isaura-models: {len(models)} of {len(wanted)} listed models are in the snapshot's Isaura set.")
        if missing:
            print(f"  Not fetched (not Ready Annotation or extra models in the snapshot): {missing}")
    if args.skip_isaura:
        print("\n[--skip-isaura] Isaura predictions and validation skipped.")
    else:
        stage_isaura(models)
        validate(models)
    stage_eosquality_artifacts()


if __name__ == "__main__":
    main()

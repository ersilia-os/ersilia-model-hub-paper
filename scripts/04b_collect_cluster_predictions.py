"""Step 04b — collect the step-04 cluster predictions from S3.

Step 04 (``04_ersilia_predictions.sh``) was run on the AI2050 cluster, not locally. The cluster
wrote each (model, library) prediction as 11 shards of 10,000 compounds each in a private bucket:

    s3://ai2050-ersilia-cluster/output/{EU_OpenScreen_106K,CoADD_100K}/{eosid}_{vMajor}/
        {eosid}_{vMajor}_results_000.csv ... _010.csv

This script downloads the shards and joins them into the files steps 05-06 read. It also
downloads the input chunks the cluster ran on and checks every output row against them, in
order. Reading the bucket needs the ``ai2050`` AWS profile (override with ``AWS_PROFILE``).
Once collected, the outputs are shared through this repo's public eosvc, so later users never
need the private bucket.

Models: the pathogen models in ``config/pathogens_of_interest.csv``, at the major version in the
Airtable snapshot (``airtable_utils.prediction_version``). A model whose version is missing
from S3 is reported and skipped. The CoAdd model eos3dys was not run on the cluster, and its
step-05 validation was removed (user decision 2026-11-30).

Skip-if-exists: a (model, library) file that is already present is not downloaded again.

Outputs:
    output/04_ersilia_predictions/inputs/{euopenscreen,coadd}_smiles.csv   (the cluster's inputs)
    output/04_ersilia_predictions/{euopenscreen,coadd}/{eosid}_{vMajor}.csv
    output/04_ersilia_predictions/_versions.tsv
"""

import glob
import os
import subprocess
import sys
import tempfile
from datetime import datetime

import pandas as pd

root = os.path.dirname(os.path.abspath(__file__))
sys.path.append(os.path.join(root, "..", "src"))

from airtable_utils import load_airtable_metadata, prediction_version

AWS_PROFILE = os.environ.get("AWS_PROFILE", "ai2050")
S3_ROOT = "s3://ai2050-ersilia-cluster"
# Local library name -> folder name on the cluster bucket.
LIBRARIES = {"euopenscreen": "EU_OpenScreen_106K", "coadd": "CoADD_100K"}

config_csv = os.path.join(root, "..", "config", "pathogens_of_interest.csv")
out_dir = os.path.join(root, "..", "output", "04_ersilia_predictions")
inputs_dir = os.path.join(out_dir, "inputs")
versions_tsv = os.path.join(out_dir, "_versions.tsv")
os.makedirs(inputs_dir, exist_ok=True)
for lib in LIBRARIES:
    os.makedirs(os.path.join(out_dir, lib), exist_ok=True)


def s3_download(prefix: str, dest: str) -> list[str]:
    """Download every CSV under an S3 prefix into ``dest``; return the local paths, sorted.

    Returns an empty list when the prefix does not exist.
    """
    subprocess.run(
        [
            "aws",
            "s3",
            "cp",
            "--recursive",
            "--quiet",
            "--profile",
            AWS_PROFILE,
            f"{S3_ROOT}/{prefix}/",
            dest,
        ],
        check=True,
    )
    return sorted(glob.glob(os.path.join(dest, "*.csv")))


def join_shards(paths: list[str]) -> pd.DataFrame:
    """Concatenate shard CSVs in file-name order (``_000`` first)."""
    return pd.concat([pd.read_csv(p) for p in paths], ignore_index=True)


def collect_inputs(lib: str, tmp: str) -> pd.Series:
    """Download and join the cluster's input chunks for one library; save them; return the SMILES."""
    path = os.path.join(inputs_dir, f"{lib}_smiles.csv")
    if not os.path.exists(path):
        shards = s3_download(f"input/{LIBRARIES[lib]}", os.path.join(tmp, "input", lib))
        if not shards:
            sys.exit(f"ERROR: no input chunks at {S3_ROOT}/input/{LIBRARIES[lib]}/")
        join_shards(shards)[["smiles"]].to_csv(path, index=False)
    smiles = pd.read_csv(path)["smiles"]
    print(f"  {lib}: {len(smiles):,} input compounds")
    return smiles


def main() -> None:
    meta = load_airtable_metadata(verbose=False)
    models = pd.read_csv(config_csv)["eosid"].tolist()
    records, missing = [], []
    with tempfile.TemporaryDirectory() as tmp:
        print("--- Inputs ---")
        inputs = {lib: collect_inputs(lib, tmp) for lib in LIBRARIES}

        print(f"--- Predictions ({len(models)} models) ---")
        for eosid in models:
            version = prediction_version(eosid, meta)
            for lib, s3_lib in LIBRARIES.items():
                name = f"{eosid}_{version}"
                out = os.path.join(out_dir, lib, f"{name}.csv")
                if os.path.exists(out):
                    print(f"  [skip] {lib}/{name}.csv exists")
                    continue
                shards = s3_download(
                    f"output/{s3_lib}/{name}", os.path.join(tmp, lib, name)
                )
                if not shards:
                    print(f"  [missing] {lib}/{name}: not on S3")
                    missing.append(f"{lib}/{name}")
                    continue
                df = join_shards(shards)
                expected = inputs[lib]
                if len(df) != len(expected) or not df["input"].equals(expected):
                    sys.exit(
                        f"ERROR: {lib}/{name} rows do not match the input "
                        f"({len(df):,} rows vs {len(expected):,} inputs, or a different order)."
                    )
                df.to_csv(out, index=False)
                print(f"  {lib}/{name}.csv ({len(df):,} rows, {len(shards)} shards)")
                records.append(
                    {
                        "date": datetime.now().astimezone().date().isoformat(),
                        "eosid": eosid,
                        "library": lib,
                        "release": meta.loc[
                            meta["Identifier"] == eosid, "Release"
                        ].iloc[0],
                        "n_rows": len(df),
                        "file": f"{name}.csv",
                        "source": f"{S3_ROOT}/output/{s3_lib}/{name}/",
                    }
                )

    if records:
        new = pd.DataFrame(records)
        if os.path.exists(versions_tsv):
            new = pd.concat(
                [pd.read_csv(versions_tsv, sep="\t"), new], ignore_index=True
            )
        new.to_csv(versions_tsv, sep="\t", index=False)
    print(
        f"\nDone. {len(records)} file(s) written, {len(missing)} missing on S3"
        + (f": {', '.join(missing)}" if missing else ".")
    )


if __name__ == "__main__":
    main()

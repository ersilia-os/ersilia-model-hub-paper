#!/usr/bin/env bash
#
# 04_ersilia_predictions.sh
#
# Template: how the step-04 predictions were made. The actual run (2026-11) happened on the
# AI2050 cluster, which split each library into 10,000-compound chunks. Its outputs are
# collected from S3 by 04b_collect_cluster_predictions.py, which is the step to run here.
# This script does the same job on a single machine with the Ersilia CLI.
#
# For each pathogen model in config/pathogens_of_interest.csv: fetch, serve, run on the
# EU-OPENSCREEN and CoAdd libraries, then close and delete the model so that only one image
# is on disk at a time. The CoAdd model eos3dys is not run (user decision 2026-11-30).
#
# Versions: each output is named {eosid}_{vMajor}.csv, with the major version taken from the
# Airtable snapshot (AIRTABLE_SNAPSHOT_DATE in src/default.py). In the 2026-11-30 snapshot
# these are v6 for eos21dr and eos81zy, and v5 for the other 13 models. `ersilia fetch` pulls
# the latest image, so check that it matches the snapshot before a new run.
#
# Inputs:
#   EU-OPENSCREEN  data/raw/euopenscreen_data/02_merged/02_only_smiles.csv   (106,290 compounds)
#   CoAdd          `std_smiles` of data/raw/coadd_data/00_smiles_info.csv,
#                  blanks dropped and deduplicated                           (100,005 compounds)
# Outputs:
#   output/04_ersilia_predictions/inputs/{euopenscreen,coadd}_smiles.csv
#   output/04_ersilia_predictions/{euopenscreen,coadd}/{eosid}_{vMajor}.csv
#
# Requirements: `ersilia` in a conda env (ERSILIA_ENV, default `ersilia`) and a running Docker
# daemon. Usage: bash scripts/04_ersilia_predictions.sh   (MODELS="eos8lcw" for a subset)

set -uo pipefail   # not -e: one model's failure must not stop the others

REPO_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
OUT_DIR="$REPO_ROOT/output/04_ersilia_predictions"
INPUTS_DIR="$OUT_DIR/inputs"
mkdir -p "$INPUTS_DIR" "$OUT_DIR/euopenscreen" "$OUT_DIR/coadd"

eval "$(conda shell.bash hook)"
conda activate "${ERSILIA_ENV:-ersilia}" || exit 1

# --- Inputs: one `smiles` column per library ----------------------------------
euos_input="$INPUTS_DIR/euopenscreen_smiles.csv"
coadd_input="$INPUTS_DIR/coadd_smiles.csv"
[ -f "$euos_input" ] || grep -v '^[[:space:]]*$' \
    "$REPO_ROOT/data/raw/euopenscreen_data/02_merged/02_only_smiles.csv" > "$euos_input"
if [ ! -f "$coadd_input" ]; then
    info="$REPO_ROOT/data/raw/coadd_data/00_smiles_info.csv"
    col="$(head -1 "$info" | tr ',' '\n' | grep -nx 'std_smiles' | cut -d: -f1)"
    { echo "smiles"; tail -n +2 "$info" | cut -d, -f"$col" | grep -v '^[[:space:]]*$' | sort -u; } > "$coadd_input"
fi

# --- Expected major version from the Airtable snapshot --------------------------
version() {
    python - "$REPO_ROOT" "$1" <<'PY'
import csv, os, re, sys
root, model = sys.argv[1:]
date = re.search(r'AIRTABLE_SNAPSHOT_DATE\s*=\s*"([^"]+)"',
                 open(os.path.join(root, "src", "default.py")).read()).group(1)
path = os.path.join(root, "config", f"airtable_metadata_{date.replace('-', '')}.csv")
for row in csv.DictReader(open(path, encoding="utf-8-sig")):
    if row["Identifier"] == model:
        print(row["Release"].split(".")[0])
PY
}

# --- One model at a time -----------------------------------------------------
models="${MODELS:-$(tail -n +2 "$REPO_ROOT/config/pathogens_of_interest.csv" | cut -d, -f3)}"
for eosid in $models; do
    v="$(version "$eosid")"
    echo "=== $eosid $v ==="
    ersilia fetch "$eosid" && ersilia serve "$eosid" || { echo "[FAIL] $eosid"; ersilia delete "$eosid"; continue; }
    for lib in euopenscreen coadd; do
        out="$OUT_DIR/$lib/${eosid}_${v}.csv"
        [ -f "$out" ] && continue
        ersilia run -i "$INPUTS_DIR/${lib}_smiles.csv" -o "$out.partial" \
            && mv "$out.partial" "$out" || echo "[FAIL] $eosid $lib"
    done
    ersilia close
    ersilia delete "$eosid"
done

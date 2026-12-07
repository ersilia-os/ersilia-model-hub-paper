#!/usr/bin/env bash
#
# 24_literature_predictions.sh
#
# Run the 8-compound literature shortlist (new-class anti-infectives from 2024-2026
# high-profile papers; see docs/2026-12-05_literature_new_classes.md) through the
# Ersilia Model Hub models listed in config/24_literature_models.csv, live with the
# Ersilia CLI (fetch from DockerHub -> serve -> run -> close -> delete). No Isaura:
# these compounds are new, so nothing precomputed is relied upon.
#
# Compound sets (`RUN`, from config/24_literature_runs.csv), user decisions of 2026-12-05:
#   shortlist8  JNJ-6640, NG1, DN1, lolamicin, LEI-800, MMV367, DMU371, butyrolactol A
#   gradient    a novelty gradient: seen molecules (ChEMBL actives), new molecules of an
#               established class, new classes, plus one ambiguous case (NQNO).
#
# Ordering is model-major, like step 04: one model image on disk at a time.
# Skip-if-exists per model; predictions go to _partial/ first and are moved into place
# only when `ersilia run` succeeds. The Docker Hub release that `latest` points to is
# recorded in _versions.tsv (not checked against Airtable: no snapshot is staged here).
#
# Inputs:
#   config/24_literature_compounds.csv
#   config/24_literature_models.csv
# Outputs:
#   output/24_literature_predictions/$RUN/inputs/shortlist.csv     (compound_id, compound_name, tier, variant, rank_on, smiles)
#   output/24_literature_predictions/$RUN/inputs/shortlist_smiles.csv  (single `smiles` column)
#   output/24_literature_predictions/$RUN/preds/{eosid}.csv
#   output/24_literature_predictions/$RUN/_versions.tsv           (append-only)
#   output/24_literature_predictions/$RUN/_failures.log           (append-only)
#
# Usage:
#   PYTHON=/path/to/env/bin/python bash scripts/24_literature_predictions.sh   # needs RDKit
#   RUN=gradient PYTHON=... bash scripts/24_literature_predictions.sh
#   MODELS="eos42ez eos8lcw" bash scripts/24_literature_predictions.sh

set -uo pipefail   # NOT -e: one model's failure must not abort the run

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO_ROOT="$(cd "$SCRIPT_DIR/.." && pwd)"
COMPOUNDS_CSV="$REPO_ROOT/config/24_literature_compounds.csv"
MODELS_CSV="$REPO_ROOT/config/24_literature_models.csv"
RUNS_CSV="$REPO_ROOT/config/24_literature_runs.csv"
# RUN names a compound set in config/24_literature_runs.csv; each run has its own output folder.
RUN="${RUN:-shortlist8}"
OUT_DIR="$REPO_ROOT/output/24_literature_predictions/$RUN"
INPUTS_DIR="$OUT_DIR/inputs"
PREDS_DIR="$OUT_DIR/preds"
PARTIAL_DIR="$OUT_DIR/_partial"
FAILURES_LOG="$OUT_DIR/_failures.log"
VERSIONS_TSV="$OUT_DIR/_versions.tsv"

# Python with RDKit, for the stereo-flattening below.
PYTHON="${PYTHON:-python3}"


mkdir -p "$INPUTS_DIR" "$PREDS_DIR" "$PARTIAL_DIR"
[ -f "$VERSIONS_TSV" ] || printf 'date\teosid\trelease\thub_digest\tn_rows\n' > "$VERSIONS_TSV"

log() { echo "[$(date '+%F %T')] $*"; }
fail() { log "[FAIL] $1: $2"; printf '%s\t%s\t%s\n' "$(date '+%F %T')" "$1" "$2" >> "$FAILURES_LOG"; }

command -v ersilia >/dev/null 2>&1 || { echo "ERROR: ersilia CLI not on PATH" >&2; exit 1; }
docker info >/dev/null 2>&1 || { echo "ERROR: Docker daemon not running" >&2; exit 1; }
log "Using $(ersilia --version 2>/dev/null | tail -1)"

# --- Inputs: the shortlist SMILES, in shortlist order ------------------------------
# Every compound with stereochemistry also gets a stereo-flattened copy (variant `flat`).
# The reference library stores flat SMILES (MMV367 and butyrolactol A are stored without
# their stereocentres / E-Z geometry), and live scores moved by up to 0.11 between the two
# forms. Step 25 therefore ranks the flat form against the library, like for like, and keeps
# the as-reported form to show how much stereochemistry moves each score (user decision,
# 2026-12-05). Compounds with no stereo get one row, variant `as_reported`, already flat.
"$PYTHON" - "$COMPOUNDS_CSV" "$INPUTS_DIR" "$RUNS_CSV" "$RUN" <<'PY'
import csv, os, sys
from rdkit import Chem
src, out, runs_csv, run = sys.argv[1:5]
run_rows = [r for r in csv.DictReader(open(runs_csv)) if r["run"] == run]
if not run_rows:
    sys.exit(f"ERROR: no compounds for run '{run}' in {runs_csv}")
ids = [r["compound_id"] for r in run_rows]
tier = {r["compound_id"]: r["tier"] for r in run_rows}
rows = {r["compound_id"]: r for r in csv.DictReader(open(src))}
missing = [i for i in ids if i not in rows or not rows[i]["smiles"]]
if missing:
    sys.exit(f"ERROR: no SMILES for {missing}")
records = []
for i in ids:
    smi = rows[i]["smiles"]
    mol = Chem.MolFromSmiles(smi)
    Chem.RemoveStereochemistry(mol)
    flat = Chem.MolToSmiles(mol)
    if flat == Chem.MolToSmiles(Chem.MolFromSmiles(smi)):
        records.append((i, rows[i]["compound_name"], tier[i], "as_reported", "yes", smi))
    else:
        records.append((i, rows[i]["compound_name"], tier[i], "as_reported", "no", smi))
        records.append((i, rows[i]["compound_name"], tier[i], "flat", "yes", flat))
with open(os.path.join(out, "shortlist.csv"), "w", newline="") as fh:
    w = csv.writer(fh)
    w.writerow(["compound_id", "compound_name", "tier", "variant", "rank_on", "smiles"])
    w.writerows(records)
with open(os.path.join(out, "shortlist_smiles.csv"), "w", newline="") as fh:
    w = csv.writer(fh); w.writerow(["smiles"])
    for r in records: w.writerow([r[5]])
n_flat = sum(r[3] == "flat" for r in records)
print(f"run {run}: {len(ids)} compounds, {len(records)} rows ({n_flat} stereo-flattened copies)")
PY
[ $? -eq 0 ] || exit 1
INPUT="$INPUTS_DIR/shortlist_smiles.csv"

# --- Docker Hub release behind `latest` (same helper as step 04) -----------------
hub_release() {
    python3 - "$1" <<'PY'
import json, re, sys, urllib.request
url = f"https://hub.docker.com/v2/repositories/ersiliaos/{sys.argv[1]}/tags?page_size=100"
tags = []
try:
    while url:
        with urllib.request.urlopen(url, timeout=30) as fh:
            page = json.load(fh)
        tags += page.get("results", [])
        url = page.get("next")
except OSError:
    print(" "); sys.exit(0)
digest = next((t.get("digest") for t in tags if t["name"] == "latest"), None)
versions = [t["name"] for t in tags
            if digest and t.get("digest") == digest and re.fullmatch(r"v\d+\.\d+\.\d+", t["name"])]
versions.sort(key=lambda v: tuple(int(x) for x in v[1:].split(".")))
print(versions[-1] if versions else "", digest or "")
PY
}

# --- Model list ------------------------------------------------------------------
models=()
if [ -n "${MODELS:-}" ]; then
    for m in $MODELS; do models+=("$m"); done
else
    while IFS= read -r m || [ -n "$m" ]; do [ -n "$m" ] && models+=("$m"); done \
        < <(tail -n +2 "$MODELS_CSV" | cut -d, -f1)
fi
log "Models to run (${#models[@]}): ${models[*]}"

cleanup_model() {
    ersilia close >/dev/null 2>&1 || true
    ersilia delete "$1" >/dev/null 2>&1 || log "  [warn] could not delete $1"
}

run_model() {
    local eosid="$1" out="$PREDS_DIR/$1.csv" partial="$PARTIAL_DIR/$1.csv" rel release digest n
    if [ -f "$out" ]; then log "  [skip] $eosid exists"; return 0; fi
    rel="$(hub_release "$eosid")"; release="${rel% *}"; digest="${rel#* }"
    log "  fetch $eosid (Docker Hub latest = ${release:-unknown})"
    ersilia fetch "$eosid" || { fail "$eosid" "fetch failed"; cleanup_model "$eosid"; return 1; }
    ersilia serve "$eosid" || { fail "$eosid" "serve failed"; cleanup_model "$eosid"; return 1; }
    rm -f "$partial"
    if ersilia run -i "$INPUT" -o "$partial" && [ -s "$partial" ]; then
        mv "$partial" "$out"
        n=$(( $(wc -l < "$out") - 1 ))
        printf '%s\t%s\t%s\t%s\t%s\n' "$(date '+%F %T')" "$eosid" "${release:-unknown}" "${digest:-unknown}" "$n" >> "$VERSIONS_TSV"
        log "  -> $out ($n rows)"
        cleanup_model "$eosid"; return 0
    fi
    fail "$eosid" "run failed"; cleanup_model "$eosid"; return 1
}

ok=0; bad=0
for eosid in "${models[@]}"; do
    log "=== $eosid ==="
    if run_model "$eosid"; then ok=$((ok + 1)); else bad=$((bad + 1)); fi
done
log "Done. $ok ok/skipped, $bad failed."
[ "$bad" -gt 0 ] && log "See $FAILURES_LOG"
exit 0

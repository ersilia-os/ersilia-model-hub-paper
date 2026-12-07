#!/usr/bin/env bash
#
# 19_endpoint_pairs.sh
#
# Run 19_endpoint_pairs.py as a SLURM job array on the IRB cluster. Jobs go to spot_cpu ONLY on
# the nodes irbccn16, irbccn41 and irbccn42, as in ersilia-model-hub-maintained-inputs.
#
# The folder holding this scripts/ directory must also hold data/processed/isaura_endpoint_cache/
# (from 18_endpoint_cache.py) and a Python environment in env/ (numpy, pandas, scipy,
# scikit-learn), or set PY to another interpreter.
#
# Usage (on a login node)
#   bash scripts/19_endpoint_pairs.sh          plan the missing pairs and submit one task per batch
#   bash scripts/19_endpoint_pairs.sh merge    submit the job that joins all CSVs into one .csv.gz
#                                              (AFTER=<job id> to start it when that job succeeds)
#
# Each task writes one CSV in output/19_endpoint_pairs/. Running the script again after failed
# tasks submits only the pairs that are in no CSV yet.
#
# Settings (environment variables): ARRAY (batches to submit, e.g. ARRAY=0 for a test; default
# all), CPUS and MEM (per task).

set -euo pipefail

# Fixed on purpose: no other partition or node may be used.
PARTITION=spot_cpu
NODES=irbccn16,irbccn41,irbccn42
JOB=eos_pairs

BASE="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
PY="${PY:-$BASE/env/bin/python}"
CPUS="${CPUS:-4}"
MEM="${MEM:-24G}"
LOGDIR="$BASE/logs/pairs"
SCRIPT="$BASE/scripts/19_endpoint_pairs.py"
mkdir -p "$LOGDIR"

OUTDIR="$BASE/output/19_endpoint_pairs"

if [ "${1:-}" = "merge" ]; then
    sbatch --job-name="${JOB}_merge" --chdir="$BASE" --partition="$PARTITION" \
        --nodelist="$NODES" --requeue --nodes=1 --ntasks=1 --cpus-per-task=4 --mem=16G \
        --time=04:00:00 --output="$LOGDIR/%x_%j.out" ${AFTER:+--dependency=afterok:$AFTER} \
        --wrap="bash $BASE/scripts/19_endpoint_pairs.sh merge-run"
    exit 0
fi

# Run by the merge job: one header, every pair exactly once, or no output file at all.
if [ "${1:-}" = "merge-run" ]; then
    check="$("$PY" "$SCRIPT" plan)"
    echo "$check"
    echo "$check" | grep -q " 0 to compute" || { echo "ERROR: pairs are missing" >&2; exit 1; }
    total="$(echo "$check" | sed -n 's/.* endpoints, \([0-9,]*\) pairs:.*/\1/p' | tr -d ,)"
    cd "$OUTDIR"
    files=(pairs_*.csv)
    headers="$(head -qn1 "${files[@]}" | sort -u | wc -l)"
    [ "$headers" -eq 1 ] || { echo "ERROR: the CSV headers differ" >&2; exit 1; }
    zip="gzip"
    command -v pigz >/dev/null && zip="pigz -p ${SLURM_CPUS_PER_TASK:-4}"
    out=endpoint_pairs_all.csv.gz
    # The header of the first file only; every other first line is skipped.
    awk 'FNR > 1 || NR == 1' "${files[@]}" | $zip > "$out.partial"
    rows=$(($(gzip -dc "$out.partial" | wc -l) - 1))
    [ "$rows" -eq "$total" ] || { echo "ERROR: $rows rows, $total pairs expected" >&2; exit 1; }
    mv "$out.partial" "$out"
    echo "${#files[@]} CSVs, $rows pairs -> $OUTDIR/$out ($(du -h "$out" | cut -f1))"
    # The columns step 20 reads, next to the full matrix (both go to this repo's eosvc).
    "$PY" "$SCRIPT" slim --output-dir "$OUTDIR"
    exit 0
fi

# A new plan rewrites the batch files, so never plan while earlier jobs are still queued.
queued="$(squeue -u "$USER" -h -n "$JOB" | wc -l)"
if [ "$queued" -gt 0 ]; then
    echo "ERROR: $queued $JOB job(s) still queued or running; wait for them (or scancel them)." >&2
    exit 1
fi

"$PY" "$SCRIPT" plan
n="$("$PY" -c "import json; print(json.load(open('$BASE/tmp/endpoint_pairs/plan/plan.json'))['n_batches'])")"
if [ "$n" -eq 0 ]; then
    echo "All pairs are done."
    exit 0
fi

sbatch <<EOF
#!/bin/bash
#SBATCH --job-name=$JOB
#SBATCH --chdir=$BASE
#SBATCH --partition=$PARTITION
#SBATCH --nodelist=$NODES
#SBATCH --requeue
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=$CPUS
#SBATCH --mem=$MEM
#SBATCH --time=04:00:00
#SBATCH --output=$LOGDIR/%x_%A_%a.out
#SBATCH --array=${ARRAY:-0-$((n - 1))}
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
$PY -u $SCRIPT run --batch \$SLURM_ARRAY_TASK_ID --workers $CPUS
EOF

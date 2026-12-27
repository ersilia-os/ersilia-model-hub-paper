#!/usr/bin/env bash
#
# 23_terrain_new_compounds_fetch.sh
#
# Fetch the latest release of every Ersilia Model Hub model behind the terrains figure
# (config/terrain_models.csv, 136 models, list from the user 2026-12-05) with the
# Ersilia CLI, from DockerHub. Models are only fetched: they are NOT served, run or deleted,
# so the images stay on this machine.
#
# Per model:
#   1. If the model is already installed (~/eos/dest/<id> and image ersiliaos/<id>:latest),
#      skip it, whatever its version (user decision 2026-12-05). Nothing is deleted. The
#      release is reported as the model card's Release next to DockerHub's latest. The card
#      can lag behind the image (it is packed before the GitHub release; see the former step 04), so only
#      a different MAJOR version is flagged, as local_major_differs: Isaura (step 00) is read
#      for the latest major, which then would not match the installed model.
#   2. Otherwise read the release that DockerHub's `latest` points to (the vX.Y.Z tag sharing
#      its digest). If `latest` has no vX.Y.Z tag, report no_release and do not fetch: we could
#      not say which version we hold.
#   3. `ersilia fetch` the model. Read `latest` again: if it moved during the fetch, report
#      changed_during_fetch, because we cannot tell which release was pulled.
#   4. Check that the model folder and image now exist, then record the result.
#
# Disk: images are ~5-11 GB each. The script stops before a fetch when free space on the
# Docker root falls below MIN_FREE_GB (default 100).
#
# Outputs:
#   output/23_terrain_new_compounds_fetch/_versions.tsv   (append-only; one row per model per run)
#       columns: date, eosid, status, hub_release, hub_digest, card_release
#       status: fetched | present_locally | local_major_differs | no_release |
#               changed_during_fetch | failed | stopped_low_disk
#   output/23_terrain_new_compounds_fetch/_failures.log   (append-only)
#
# Usage:
#   bash scripts/23_terrain_new_compounds_fetch.sh
#   MODELS="eos42ez eos8lcw" bash scripts/23_terrain_new_compounds_fetch.sh
#   MIN_FREE_GB=50 bash scripts/23_terrain_new_compounds_fetch.sh

set -uo pipefail   # NOT -e: one model's failure must not abort the run

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO_ROOT="$(cd "$SCRIPT_DIR/.." && pwd)"
MODELS_CSV="$REPO_ROOT/config/terrain_models.csv"
OUT_DIR="$REPO_ROOT/output/23_terrain_new_compounds_fetch"
VERSIONS_TSV="$OUT_DIR/_versions.tsv"
FAILURES_LOG="$OUT_DIR/_failures.log"
EOS_DEST="${EOS_DEST:-$HOME/eos/dest}"
MIN_FREE_GB="${MIN_FREE_GB:-100}"

mkdir -p "$OUT_DIR"
[ -f "$VERSIONS_TSV" ] || printf 'date\teosid\tstatus\thub_release\thub_digest\tcard_release\n' > "$VERSIONS_TSV"

log() { echo "[$(date '+%F %T')] $*"; }
fail() { log "  [FAIL] $1: $2"; printf '%s\t%s\t%s\n' "$(date '+%F %T')" "$1" "$2" >> "$FAILURES_LOG"; }
record() {   # eosid status hub_release hub_digest card_release
    printf '%s\t%s\t%s\t%s\t%s\t%s\n' "$(date '+%F %T')" "$1" "$2" "${3:-}" "${4:-}" "${5:-}" >> "$VERSIONS_TSV"
}

command -v ersilia >/dev/null 2>&1 || { echo "ERROR: ersilia CLI not on PATH" >&2; exit 1; }
docker info >/dev/null 2>&1 || { echo "ERROR: Docker daemon not running" >&2; exit 1; }
DOCKER_ROOT="$(docker info --format '{{.DockerRootDir}}' 2>/dev/null)"
log "Using $(ersilia --version 2>/dev/null | tail -1); Docker root $DOCKER_ROOT"

# --- DockerHub release behind `latest` (same logic as hub_release in src/atlas_new_compounds.py) ------------------
# Prints "<release> <digest>"; release is empty if no vX.Y.Z tag shares latest's digest, and
# both are empty if DockerHub could not be reached.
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

# Release written in the installed model's card (may lag behind the image; see header).
card_release() {
    python3 - "$EOS_DEST/$1/information.json" <<'PY2'
import json, sys
try:
    print(json.load(open(sys.argv[1])).get("card", {}).get("Release", "") or "")
except (OSError, ValueError):
    print("")
PY2
}

installed() {   # model folder and image both present
    [ -d "$EOS_DEST/$1" ] && docker image inspect "ersiliaos/$1:latest" >/dev/null 2>&1
}

free_gb() { df -BG --output=avail "$DOCKER_ROOT" 2>/dev/null | tail -1 | tr -dc '0-9'; }

# --- Model list --------------------------------------------------------------------------
models=()
if [ -n "${MODELS:-}" ]; then
    for m in $MODELS; do models+=("$m"); done
else
    while IFS= read -r m || [ -n "$m" ]; do [ -n "$m" ] && models+=("$m"); done \
        < <(tail -n +2 "$MODELS_CSV" | cut -d, -f1 | tr -d '\r')
fi
total=${#models[@]}
log "Models to fetch: $total"

n_fetched=0; n_local=0; n_failed=0; n_norel=0; n_moved=0; n_differs=0
failed=(); norel=(); moved=(); differs=()

fetch_model() {
    local eosid="$1" before after release digest card
    before="$(hub_release "$eosid")"
    release="${before% *}"; digest="${before#* }"

    if installed "$eosid"; then
        card="$(card_release "$eosid")"
        if [ -n "$release" ] && [ -n "$card" ] && [ "${card%%.*}" != "${release%%.*}" ]; then
            log "  [LOCAL, MAJOR DIFFERS] installed card ${card}, DockerHub latest ${release}; not re-fetched"
            record "$eosid" "local_major_differs" "$release" "$digest" "$card"; return 5
        fi
        log "  [local] already installed (card ${card:-?}, DockerHub latest ${release:-?}); skipped"
        record "$eosid" "present_locally" "$release" "$digest" "$card"; return 3
    fi

    if [ -z "$digest" ]; then
        fail "$eosid" "could not read DockerHub tags (network, or no ersiliaos/$eosid repository)"
        record "$eosid" "failed"; return 1
    fi
    if [ -z "$release" ]; then
        log "  [NO RELEASE] DockerHub latest ($digest) has no vX.Y.Z tag; not fetched"
        record "$eosid" "no_release" "" "$digest"; return 2
    fi

    local avail; avail="$(free_gb)"
    if [ -n "$avail" ] && [ "$avail" -lt "$MIN_FREE_GB" ]; then
        log "STOP: ${avail} GB free on $DOCKER_ROOT, below MIN_FREE_GB=$MIN_FREE_GB. $eosid not fetched."
        record "$eosid" "stopped_low_disk" "$release" "$digest"; return 9
    fi

    log "  ersilia fetch $eosid  (DockerHub latest $release; ${avail:-?} GB free)"
    if ! ersilia fetch "$eosid"; then
        fail "$eosid" "ersilia fetch failed"
        record "$eosid" "failed" "$release" "$digest"; return 1
    fi

    after="$(hub_release "$eosid")"
    if [ "$before" != "$after" ]; then
        fail "$eosid" "DockerHub latest moved during the fetch ($before -> $after); release pulled unknown"
        record "$eosid" "changed_during_fetch" "${after% *}" "${after#* }" "$(card_release "$eosid")"; return 4
    fi
    if ! installed "$eosid"; then
        fail "$eosid" "ersilia fetch exited 0 but $EOS_DEST/$eosid or image ersiliaos/$eosid:latest is missing"
        record "$eosid" "failed" "$release" "$digest"; return 1
    fi
    log "  [OK] fetched $eosid $release"
    record "$eosid" "fetched" "$release" "$digest" "$(card_release "$eosid")"; return 0
}

i=0
for eosid in "${models[@]}"; do
    i=$((i + 1))
    log "=== [$i/$total] $eosid ==="
    fetch_model "$eosid"
    case $? in
        0) n_fetched=$((n_fetched + 1)) ;;
        3) n_local=$((n_local + 1)) ;;
        5) n_differs=$((n_differs + 1)); differs+=("$eosid") ;;
        2) n_norel=$((n_norel + 1)); norel+=("$eosid") ;;
        4) n_moved=$((n_moved + 1)); moved+=("$eosid") ;;
        9) break ;;
        *) n_failed=$((n_failed + 1)); failed+=("$eosid") ;;
    esac
done

echo
log "Summary over $i of $total models:"
log "  fetched now:            $n_fetched"
log "  already installed:      $n_local"
log "  installed, older major: $n_differs ${differs[*]:-}"
log "  no vX.Y.Z release:      $n_norel ${norel[*]:-}"
log "  latest moved mid-fetch: $n_moved ${moved[*]:-}"
log "  failed:                 $n_failed ${failed[*]:-}"
[ "$i" -lt "$total" ] && log "  NOT ATTEMPTED: $((total - i)) models (stopped on low disk space)"
[ "$n_failed" -gt 0 ] && log "See $FAILURES_LOG"
log "Versions: $VERSIONS_TSV"
[ "$n_failed" -eq 0 ] && [ "$n_moved" -eq 0 ] && [ "$i" -eq "$total" ]

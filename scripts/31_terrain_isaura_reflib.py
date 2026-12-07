"""Download Isaura reference-library predictions for the terrain models.

For every model in ``config/terrain_models.csv`` (the models behind the terrains figure),
read the release that DockerHub's ``latest`` tag points to, and download that major version's
precalculated outputs on the Ersilia reference library from Isaura. This matches the images
fetched by step 30.

Per model, in list order:

1. Resolve the latest release from DockerHub (the vX.Y.Z tag sharing ``latest``'s digest).
   A model with no such tag is reported as ``no_release`` and skipped.
2. If ``{id}_{vMajor}.csv`` already exists locally with one row per reference-library compound,
   skip it (``complete_locally``). An existing file with fewer rows is reported as
   ``incomplete_locally`` and left as it is, unless ``--retry-incomplete`` is given. Then a new
   download replaces it, but only if the new one has more rows.
3. Otherwise download from Isaura into ``output/31_terrain_isaura/_partial/`` and move the file
   into place only when it was written. Statuses: ``downloaded`` (complete), ``partial`` (written
   but fewer rows than the library), ``not_in_isaura`` (no file or no rows) or ``error``.

What "complete" means: the data row count equals the reference-library row count. The script
does not check whether values inside the rows are empty. Files for older major versions are
never touched.

Inputs
------
    config/terrain_models.csv                        (model_id column)
    data/raw/compound_lists/reference_library_smiles.csv (staged by 00_download_data.py)

Outputs
-------
    data/processed/isaura_preds_ref_library/{model_id}_{vMajor}.csv
    output/31_terrain_isaura/_status.tsv   (one row per model, rewritten after every model)

Usage
-----
    python scripts/31_terrain_isaura_reflib.py
    python scripts/31_terrain_isaura_reflib.py --dry-run
    python scripts/31_terrain_isaura_reflib.py --models eos42ez eos8lcw
    python scripts/31_terrain_isaura_reflib.py --retry-incomplete
"""

import argparse
import csv
import json
import os
import re
import sys
import time
import urllib.error
import urllib.request
from datetime import datetime

root = os.path.dirname(os.path.abspath(__file__))
sys.path.append(os.path.join(root, "..", "src"))

models_csv = os.path.join(root, "..", "config", "terrain_models.csv")
ref_path = os.path.join(
    root, "..", "data", "raw", "compound_lists", "reference_library_smiles.csv"
)
preds_dir = os.path.join(
    root, "..", "data", "processed", "isaura_preds_ref_library"
)
output_dir = os.path.join(root, "..", "output", "31_terrain_isaura")
partial_dir = os.path.join(output_dir, "_partial")
status_tsv = os.path.join(output_dir, "_status.tsv")
os.makedirs(preds_dir, exist_ok=True)
os.makedirs(partial_dir, exist_ok=True)

STATUS_FIELDS = [
    "date",
    "model_id",
    "hub_release",
    "version",
    "status",
    "n_rows",
    "n_expected",
    "file",
    "note",
]


def _get_json(url: str, max_wait: int = 600) -> dict:
    """GET a JSON page, waiting out DockerHub's rate limit (HTTP 429) instead of failing.

    DockerHub allows about 180 tag requests per window per IP. On a 429 this sleeps until the
    reset time DockerHub gives (``x-ratelimit-reset``), up to ``max_wait`` seconds in total, and
    says so on screen.

    Raises
    ------
    OSError
        On any other HTTP or network error, or when the rate limit outlasts ``max_wait``.
    """
    waited = 0
    while True:
        try:
            with urllib.request.urlopen(url, timeout=30) as fh:
                return json.load(fh)
        except urllib.error.HTTPError as e:
            if e.code != 429 or waited >= max_wait:
                raise
            reset = e.headers.get("x-ratelimit-reset")
            pause = (
                int(reset) - int(time.time()) + 2 if reset and reset.isdigit() else 30
            )
            pause = min(max(pause, 5), max_wait - waited)
            print(f"    DockerHub rate limit reached; waiting {pause} s", flush=True)
            time.sleep(pause)
            waited += pause


def hub_release(model_id: str) -> tuple[str, str]:
    """Return the release DockerHub's ``latest`` tag points to.

    Same logic as ``hub_release`` in the former step 04 and steps 27 and 30.

    Parameters
    ----------
    model_id : str
        Ersilia model identifier.

    Returns
    -------
    tuple of str
        ``(release, digest)``. ``release`` is empty when no vX.Y.Z tag shares ``latest``'s
        digest.

    Raises
    ------
    OSError
        If DockerHub cannot be reached.
    """
    url = f"https://hub.docker.com/v2/repositories/ersiliaos/{model_id}/tags?page_size=100"
    tags = []
    while url:
        page = _get_json(url)
        tags += page.get("results", [])
        url = page.get("next")
    digest = next((t.get("digest") for t in tags if t["name"] == "latest"), None)
    versions = [
        t["name"]
        for t in tags
        if digest
        and t.get("digest") == digest
        and re.fullmatch(r"v\d+\.\d+\.\d+", t["name"])
    ]
    versions.sort(key=lambda v: tuple(int(x) for x in v[1:].split(".")))
    return (versions[-1] if versions else ""), (digest or "")


def count_rows(path: str) -> int:
    """Count data rows in a CSV (lines minus the header).

    Parameters
    ----------
    path : str
        CSV file path.

    Returns
    -------
    int
        Number of lines after the header; 0 for an empty file.
    """
    n = 0
    with open(path, "rb") as fh:
        while chunk := fh.read(1 << 24):
            n += chunk.count(b"\n")
        # A last line with no trailing newline still counts.
        if n and fh.tell():
            fh.seek(-1, os.SEEK_END)
            if fh.read(1) != b"\n":
                n += 1
    return max(n - 1, 0)


DRY_RUN = False


def write_status(rows: list[dict]) -> None:
    """Rewrite the status table so it is current even if the run is interrupted.

    Does nothing in a dry run, so a dry run never overwrites a real run's table.
    """
    if DRY_RUN:
        return
    tmp = status_tsv + ".part"
    with open(tmp, "w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=STATUS_FIELDS, delimiter="\t")
        w.writeheader()
        w.writerows(rows)
    os.replace(tmp, status_tsv)


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument(
        "--models", nargs="+", help="Model IDs to process instead of the config list."
    )
    parser.add_argument(
        "--dry-run",
        action="store_true",
        help="Resolve versions and check local files; download nothing.",
    )
    parser.add_argument(
        "--retry-incomplete",
        action="store_true",
        help="Download again when a local file has fewer rows than the reference library.",
    )
    args = parser.parse_args()
    global DRY_RUN
    DRY_RUN = args.dry_run

    if args.models:
        models = args.models
    else:
        with open(models_csv) as fh:
            models = [
                r["model_id"].strip()
                for r in csv.DictReader(fh)
                if r["model_id"].strip()
            ]

    if not os.path.exists(ref_path):
        sys.exit(
            f"ERROR: reference library not found: {ref_path} (run 00_download_data.py)"
        )
    n_expected = count_rows(ref_path)
    print(f"Reference library: {n_expected:,} compounds")
    print(
        f"Models: {len(models)}{'  (dry run: nothing is downloaded)' if args.dry_run else ''}\n"
    )

    if not args.dry_run:
        from isaura_utils import download_from_isaura  # needs the isaura package

    rows = []
    for i, model_id in enumerate(models, 1):
        row = {k: "" for k in STATUS_FIELDS}
        row.update(
            date=datetime.now().strftime("%F %T"),
            model_id=model_id,
            n_expected=n_expected,
        )
        print(f"[{i}/{len(models)}] {model_id}", flush=True)

        try:
            release, _ = hub_release(model_id)
        except OSError as e:
            row.update(status="error", note=f"DockerHub lookup failed: {e}")
            print(f"    ERROR  DockerHub lookup failed: {e}")
            rows.append(row)
            write_status(rows)
            continue
        if not release:
            row.update(status="no_release", note="DockerHub latest has no vX.Y.Z tag")
            print("    NO RELEASE  DockerHub latest has no vX.Y.Z tag; skipped")
            rows.append(row)
            write_status(rows)
            continue

        version = release.split(".")[0]
        fname = f"{model_id}_{version}.csv"
        final = os.path.join(preds_dir, fname)
        row.update(
            hub_release=release,
            version=version,
            file=os.path.relpath(final, os.path.join(root, "..")),
        )
        print(f"    latest release {release} -> Isaura {version}")

        n_local = count_rows(final) if os.path.exists(final) else None
        if n_local is not None and n_local >= n_expected:
            row.update(status="complete_locally", n_rows=n_local)
            print(f"    SKIP  complete locally ({n_local:,} rows)")
            rows.append(row)
            write_status(rows)
            continue
        if n_local is not None and not args.retry_incomplete:
            row.update(
                status="incomplete_locally",
                n_rows=n_local,
                note="use --retry-incomplete to try again",
            )
            print(
                f"    INCOMPLETE  local file has {n_local:,} of {n_expected:,} rows; left as is"
            )
            rows.append(row)
            write_status(rows)
            continue
        if args.dry_run:
            row.update(
                status="would_download", n_rows=n_local if n_local is not None else ""
            )
            print(
                "    would download"
                + (f" (local file has {n_local:,} rows)" if n_local is not None else "")
            )
            rows.append(row)
            continue

        partial = os.path.join(partial_dir, fname)
        if os.path.exists(partial):
            os.remove(partial)  # leftover of an interrupted earlier run of this script
        t0 = time.time()
        try:
            download_from_isaura(
                model_id=model_id,
                model_version=version,
                input_csv=ref_path,
                output_path=partial_dir,
            )
        # One model must not abort the run; isaura may also sys.exit on a missing model.
        except (Exception, SystemExit) as e:  # noqa: BLE001
            written = os.path.exists(partial)
            row.update(
                status="error" if written else "not_in_isaura", note=str(e)[:300]
            )
            print(f"    {'ERROR' if written else 'NOT IN ISAURA'}  {e}")
            if written:
                os.remove(partial)
            rows.append(row)
            write_status(rows)
            continue

        n_new = count_rows(partial)
        minutes = (time.time() - t0) / 60
        if n_new == 0:
            os.remove(partial)
            row.update(status="not_in_isaura", n_rows=0, note="Isaura returned no rows")
            print(f"    NOT IN ISAURA  no rows returned ({minutes:.1f} min)")
        elif n_local is not None and n_new <= n_local:
            os.remove(partial)
            row.update(
                status="incomplete_locally",
                n_rows=n_local,
                note=f"retry gave {n_new} rows; kept the local file",
            )
            print(
                f"    INCOMPLETE  retry gave {n_new:,} rows, local has {n_local:,}; local file kept"
            )
        else:
            os.replace(partial, final)
            complete = n_new >= n_expected
            row.update(status="downloaded" if complete else "partial", n_rows=n_new)
            tag = "OK" if complete else "PARTIAL"
            print(
                f"    {tag}  {n_new:,} of {n_expected:,} rows -> {fname} ({minutes:.1f} min)"
            )
        rows.append(row)
        write_status(rows)

    if args.dry_run:
        print("\n(dry run: status table not written)")
    counts: dict[str, list[str]] = {}
    for r in rows:
        counts.setdefault(r["status"], []).append(r["model_id"])
    print(f"\nSummary over {len(rows)} models:")
    for status, ids in sorted(counts.items(), key=lambda kv: -len(kv[1])):
        listed = (
            "" if status in ("complete_locally", "downloaded") else "  " + " ".join(ids)
        )
        print(f"  {status:<20} {len(ids):>4}{listed}")
    if not args.dry_run:
        print(
            f"\nStatus table: {os.path.relpath(status_tsv, os.path.join(root, '..'))}"
        )
    return 0


if __name__ == "__main__":
    sys.exit(main())

"""Relabel the models of the December 2026 version reset from vN to v1 in this repo.

The Model Hub reset 70 models to v1.0.0 by relabelling their stored outputs (no recompute; see
``config/model_version_reset_20261217.csv``). This repo names files and pins versions through the
Airtable snapshot, so after the reset it must say v1 too. Nothing here changes a number: only file
names and version labels of those 70 models change. The other models are never touched.

What it does (``--apply``; the default is a dry run that only prints the changes):

1. Version cells of the 70 in the tables of ``VERSION_COLUMNS`` (the snapshot's ``Release``, and the
   ``version`` / ``release`` columns of a few configs and outputs): ``vN`` -> ``v1``,
   ``vX.Y.Z`` -> ``v1.0.0``. A table is rewritten only if it survives an unchanged csv round trip
   byte for byte, so quoting and line endings stay as they were.
2. ``<id>_vN`` and ``<id>_vX.Y.Z`` tokens of the 70 inside every other text file of ``SCAN_DIRS``
   (file columns, the snapshot's Apptainer URL): raw text replacement, formatting kept.
3. File and folder names in ``SCAN_DIRS`` carrying those tokens are renamed. An existing target is
   never overwritten.

Left alone on purpose: ``data/raw/eosquality_artifacts`` (the zips carry internal version fields;
re-fetch v1 with step 00 stage 7 instead), the ``_versions.tsv`` logs of steps 27 and 30 (they record
what was actually run), output/26 (MolPort recipes, refreshed separately) and dated notes in docs.

    python tools/relabel_reset_v1.py            # dry run
    python tools/relabel_reset_v1.py --apply
"""

import argparse
import csv
import io
import os
import re
import sys

root = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..")
reset_csv = os.path.join(root, "config", "model_version_reset_20261217.csv")

SCAN_DIRS = ["config", "data/raw", "data/processed", "output"]
SKIP_DIRS = {
    "data/raw/eosquality_artifacts",
    "output/26_molport_recipes",
    "output/27_literature_predictions",
    "output/30_terrain_models",
}
TEXT_EXTENSIONS = (".csv", ".tsv", ".json", ".txt")
SKIP_FILES = {"model_version_reset_20261217.csv"}
MAX_TEXT_BYTES = 200_000_000

# Table (path relative to root) -> list of (model id column, version columns).
VERSION_COLUMNS = {
    "config/airtable_metadata_20261206.csv": [("Identifier", ["Release"])],
    "config/molport_endpoints.csv": [("model_id", ["version"])],
    "config/molport_recipe_blocks.csv": [("model_id", ["version"])],
    "data/processed/isaura_endpoint_cache/endpoints_all.csv": [
        ("model_id", ["release", "version"])
    ],
    "output/17_eosquality_training/17_groups.csv": [("model", ["version"])],
    "output/x07_representation_overlap/x07_pair_overlap.csv": [
        ("model_a", ["version_a"]),
        ("model_b", ["version_b"]),
    ],
}


def load_reset_ids():
    """The 70 model ids of the reset."""
    with open(reset_csv, newline="") as f:
        return {row["model_id"] for row in csv.DictReader(f)}


def relabel_version(value):
    """``vN`` -> ``v1`` and ``vX.Y.Z`` -> ``v1.0.0``; anything else unchanged."""
    if re.fullmatch(r"v\d+", value):
        return "v1"
    if re.fullmatch(r"v\d+\.\d+\.\d+", value):
        return "v1.0.0"
    return value


def token_pattern(ids):
    """``<id>_vX.Y.Z`` or ``<id>_vN`` (not followed by ``.<digit>``) for the reset ids."""
    alternatives = "|".join(sorted(ids))
    return re.compile(rf"\b({alternatives})_v(\d+(?:\.\d+\.\d+)?)(?!\.\d)")


def relabel_tokens(text, pattern):
    """Replace every reset-model version token in ``text``; returns the new text and how many changed.

    A token already at v1 (``eos39dp_v1``, ``..._v1.0.0``) is not counted.
    """
    changed = 0

    def sub(m):
        nonlocal changed
        new = f"{m.group(1)}_{'v1.0.0' if '.' in m.group(2) else 'v1'}"
        changed += new != m.group(0)
        return new

    return pattern.sub(sub, text), changed


def detect_newline(raw):
    return "\r\n" if "\r\n" in raw else "\n"


def relabel_table(raw, pairs, ids, pattern):
    """Relabel the version cells and tokens of one csv; returns new text and a change list.

    Raises
    ------
    ValueError
        If the table does not survive an unchanged round trip, or a named column is missing.
    """
    newline = detect_newline(raw)
    rows = list(csv.reader(io.StringIO(raw, newline="")))

    def dump(table):
        out = io.StringIO()
        csv.writer(out, lineterminator=newline).writerows(table)
        return out.getvalue()

    if dump(rows) != raw:
        raise ValueError("does not round-trip through the csv module unchanged")
    header = rows[0]
    changes = []
    for id_col, version_cols in pairs:
        missing = [c for c in [id_col, *version_cols] if c not in header]
        if missing:
            raise ValueError(f"missing columns {missing}")
        i = header.index(id_col)
        for row in rows[1:]:
            if row[i] not in ids:
                continue
            for c in version_cols:
                j = header.index(c)
                new = relabel_version(row[j])
                if new != row[j]:
                    changes.append(f"{row[i]} {c}: {row[j]} -> {new}")
                    row[j] = new
    n_tokens = 0
    for row in rows:
        for j, cell in enumerate(row):
            row[j], n = relabel_tokens(cell, pattern)
            n_tokens += n
    if n_tokens:
        changes.append(f"{n_tokens} <id>_vN token(s)")
    return dump(rows), changes


def walk(scan_dirs):
    """Every path under ``scan_dirs`` outside ``SKIP_DIRS``, deepest first (safe to rename)."""
    for top in scan_dirs:
        for dirpath, dirnames, filenames in os.walk(
            os.path.join(root, top), topdown=False
        ):
            rel_dir = os.path.relpath(dirpath, root)
            if any(rel_dir == s or rel_dir.startswith(s + os.sep) for s in SKIP_DIRS):
                continue
            for name in filenames:
                yield os.path.join(dirpath, name), False
            for name in dirnames:
                full = os.path.join(dirpath, name)
                rel = os.path.relpath(full, root)
                if not any(rel == s or rel.startswith(s + os.sep) for s in SKIP_DIRS):
                    yield full, True


def main():
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument(
        "--apply", action="store_true", help="Make the changes (default: dry run)."
    )
    args = parser.parse_args()

    ids = load_reset_ids()
    pattern = token_pattern(ids)
    mode = "APPLY" if args.apply else "DRY RUN"
    print(f"[{mode}] {len(ids)} reset models from {os.path.relpath(reset_csv, root)}")

    # 1-2. Contents (before renaming, so paths are still the old ones).
    n_files, errors = 0, []
    for path, is_dir in walk(SCAN_DIRS):
        rel = os.path.relpath(path, root)
        name = os.path.basename(path)
        if is_dir or name in SKIP_FILES or name == "_versions.tsv":
            continue
        if not name.endswith(TEXT_EXTENSIONS) or os.path.getsize(path) > MAX_TEXT_BYTES:
            continue
        with open(path, newline="", encoding="utf-8", errors="strict") as f:
            try:
                raw = f.read()
            except UnicodeDecodeError:
                continue
        try:
            if rel in VERSION_COLUMNS:
                new, changes = relabel_table(raw, VERSION_COLUMNS[rel], ids, pattern)
            else:
                new, n = relabel_tokens(raw, pattern)
                changes = [f"{n} <id>_vN token(s)"] if n else []
        except ValueError as e:
            errors.append(f"{rel}: {e}")
            continue
        if new == raw:
            continue
        n_files += 1
        print(f"  edit {rel}")
        for c in changes[:12]:
            print(f"       {c}")
        if len(changes) > 12:
            print(f"       ... {len(changes) - 12} more")
        if args.apply:
            with open(path, "w", newline="", encoding="utf-8") as f:
                f.write(new)

    # 3. Names, deepest first so a folder is renamed after its contents.
    renames = []
    for path, is_dir in walk(SCAN_DIRS):
        name = os.path.basename(path)
        if name in SKIP_FILES:
            continue
        new_name, n = relabel_tokens(name, pattern)
        if n:
            renames.append(
                (path, os.path.join(os.path.dirname(path), new_name), is_dir)
            )
    for old, new, is_dir in renames:
        rel_old, rel_new = os.path.relpath(old, root), os.path.relpath(new, root)
        if os.path.exists(new):
            errors.append(f"{rel_old}: target {rel_new} exists, not renamed")
            continue
        print(f"  move {rel_old}{'/' if is_dir else ''} -> {os.path.basename(new)}")
        if args.apply:
            os.rename(old, new)

    print(f"\n[{mode}] {n_files} file(s) edited, {len(renames)} path(s) renamed")
    if errors:
        print(f"{len(errors)} problem(s):")
        for e in errors:
            print(f"  {e}")
        sys.exit(1)


if __name__ == "__main__":
    main()

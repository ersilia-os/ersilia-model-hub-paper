"""Rank the literature shortlist's live Hub predictions against the reference library.

Step 24 ran the 8 shortlisted new-class compounds through the Hub models live. A raw score
is hard to read on its own (each model is calibrated differently), so this step places each
score in the distribution of the same model column over the 1.36 M-compound reference
library, whose predictions are staged from Isaura by ``00_download_data.py``
(``--isaura-models config/24_literature_models.csv``).

Compounds with stereochemistry appear twice (``variant``): as reported, and stereo-flattened.
The reference library stores flat SMILES, so the flat row (``rank_on == "yes"``) is the like-for-
like comparison; the as-reported row shows how much stereochemistry moves the score. Both rows
get a percentile, but only ``rank_on == "yes"`` rows should be read as the compound's position.

The percentile is a mid-rank: (n_below + 0.5 * n_equal) / n_ref * 100, computed by streaming
each reference file in chunks, so no file is held in memory. It describes position only.
It is NOT an activity call, and no "active" threshold is applied here.

Two checks are written alongside:

* **Version match.** The live run's Docker Hub release (``_versions.tsv``) must share its major
  version with the Isaura file (``{model}_{vMajor}.csv``). A mismatch is reported, not hidden:
  the percentile would compare two different model versions.
* **Reproducibility.** Shortlist compounds already in the reference library (matched on the
  InChIKey connectivity block) get their stored Isaura score next to the live one.

Inputs
------
output/24_literature_predictions/{run}/inputs/shortlist.csv
output/24_literature_predictions/{run}/preds/{model_id}.csv
output/24_literature_predictions/{run}/_versions.tsv
config/24_literature_models.csv, config/24_literature_circular.csv
config/08_endpoint_selection.csv, config/cytotoxicity_models.csv  (column direction, if listed)
data/raw/compound_lists/reference_library_smiles.csv
data/processed/annotation_preds_ref_library/{model_id}_{vMajor}.csv

Outputs
-------
output/25_literature_percentiles/{run}/literature_percentiles.csv   (long: compound x model x column)
output/25_literature_percentiles/{run}/model_status.csv              (per model: files, versions)
"""

import os
import sys

root = os.path.dirname(os.path.abspath(__file__))
sys.path.append(os.path.join(root, "..", "src"))

import glob

import numpy as np
import pandas as pd
from rdkit import Chem, RDLogger

from default import ANNOTATION_PREDS_SUBDIR, CORR_CHUNK_SIZE

RDLogger.DisableLog("rdApp.*")

config_dir = os.path.join(root, "..", "config")
# Compound set from step 24 (config/24_literature_runs.csv): `python 25_... .py gradient`.
RUN = sys.argv[1] if len(sys.argv) > 1 else "shortlist8"
step24_dir = os.path.join(root, "..", "output", "24_literature_predictions", RUN)
ref_preds_dir = os.path.join(root, "..", "data", "processed", ANNOTATION_PREDS_SUBDIR)
ref_smiles_csv = os.path.join(
    root, "..", "data", "raw", "compound_lists", "reference_library_smiles.csv"
)
output_dir = os.path.join(root, "..", "output", "25_literature_percentiles", RUN)
os.makedirs(output_dir, exist_ok=True)

ID_COLS = ("key", "input")


def inchikey_block(smiles: str) -> str | None:
    """Return the InChIKey connectivity block (first 14 characters), or None if unparsable."""
    mol = Chem.MolFromSmiles(smiles) if isinstance(smiles, str) else None
    if mol is None:
        return None
    key = Chem.MolToInchiKey(mol)
    return key.split("-")[0] if key else None


def load_directions() -> dict[tuple[str, str], str]:
    """Collect (model_id, column) -> direction from the curated endpoint configs.

    Returns
    -------
    dict
        Direction ("higher" / "lower") for every column listed in either config. Columns not
        listed are absent, and are reported as "unknown" downstream rather than guessed.
    """
    directions = {}
    for name in ("08_endpoint_selection.csv", "cytotoxicity_models.csv"):
        path = os.path.join(config_dir, name)
        if not os.path.exists(path):
            continue
        df = pd.read_csv(path, dtype=str)
        for _, r in df.iterrows():
            directions[(r["model_id"], r["column_name"])] = r["direction"]
    return directions


def find_in_reference_library(shortlist: pd.DataFrame) -> dict[str, str]:
    """Map shortlist compound_id -> reference-library SMILES, matched on the InChIKey block.

    Parameters
    ----------
    shortlist : pandas.DataFrame
        Must hold ``compound_id`` and ``smiles``.

    Returns
    -------
    dict
        Only compounds present in the library appear. The library SMILES (not ours) is what
        the Isaura files carry in their ``input`` column, so it is the lookup key there.
    """
    wanted = {
        inchikey_block(s): cid
        for cid, s in zip(shortlist["compound_id"], shortlist["smiles"])
    }
    found = {}
    for chunk in pd.read_csv(ref_smiles_csv, chunksize=CORR_CHUNK_SIZE):
        smiles_col = "smiles" if "smiles" in chunk.columns else chunk.columns[0]
        for smi in chunk[smiles_col]:
            block = inchikey_block(smi)
            if block in wanted:
                found[wanted[block]] = smi
        if len(found) == len(wanted):
            break
    return found


def reference_file(model_id: str) -> str | None:
    """Return the staged Isaura file for a model, or None. Errors if more than one version is staged."""
    hits = sorted(glob.glob(os.path.join(ref_preds_dir, f"{model_id}_v*.csv")))
    if len(hits) > 1:
        raise RuntimeError(f"More than one staged version for {model_id}: {hits}")
    return hits[0] if hits else None


def stream_ranks(
    path: str,
    columns: list[str],
    scores: dict[str, np.ndarray],
    lookup_inputs: set[str],
) -> tuple[dict, dict, int, dict]:
    """Count reference values below / equal to each query score, in one chunked pass.

    Parameters
    ----------
    path : str
        Isaura prediction file.
    columns : list of str
        Numeric output columns to rank.
    scores : dict
        column -> array of the shortlist's live scores (one per compound, NaN allowed).
    lookup_inputs : set of str
        Reference-library SMILES whose stored rows should be returned (reproducibility check).

    Returns
    -------
    below, equal : dict
        column -> integer arrays aligned with ``scores[column]``.
    n_ref : dict
        column -> number of non-NaN reference values.
    stored : dict
        input SMILES -> {column: stored value} for rows in ``lookup_inputs``.
    """
    below = {c: np.zeros(len(scores[c]), dtype=np.int64) for c in columns}
    equal = {c: np.zeros(len(scores[c]), dtype=np.int64) for c in columns}
    n_ref = dict.fromkeys(columns, 0)
    stored = {}
    for chunk in pd.read_csv(
        path, usecols=["input", *columns], chunksize=CORR_CHUNK_SIZE
    ):
        if lookup_inputs:
            hit = chunk[chunk["input"].isin(lookup_inputs)]
            for _, r in hit.iterrows():
                stored[r["input"]] = {c: r[c] for c in columns}
        for c in columns:
            ref = pd.to_numeric(chunk[c], errors="coerce").to_numpy(dtype=float)
            ref = np.sort(ref[~np.isnan(ref)])
            n_ref[c] += ref.size
            q = scores[c]
            lo = np.searchsorted(ref, q, side="left")
            hi = np.searchsorted(ref, q, side="right")
            below[c] += lo
            equal[c] += hi - lo
    return below, equal, n_ref, stored


def main() -> None:
    """Build the percentile table and the per-model status table."""
    shortlist = pd.read_csv(os.path.join(step24_dir, "inputs", "shortlist.csv"))
    models = pd.read_csv(
        os.path.join(config_dir, "24_literature_models.csv"), dtype=str
    )
    versions_path = os.path.join(step24_dir, "_versions.tsv")
    versions = (
        pd.read_csv(versions_path, sep="\t", dtype=str)
        .drop_duplicates("eosid", keep="last")
        .set_index("eosid")["release"]
        if os.path.exists(versions_path)
        else pd.Series(dtype=str)
    )
    directions = load_directions()
    circ = pd.read_csv(
        os.path.join(config_dir, "24_literature_circular.csv"), dtype=str
    )
    circular = set(zip(circ["compound_id"], circ["model_id"]))

    print("Looking up shortlist compounds in the reference library (InChIKey block)...")
    in_ref = find_in_reference_library(shortlist)
    print(f"  {len(in_ref)} of {len(shortlist)} found: {sorted(in_ref)}")

    rows, status = [], []
    for _, m in models.iterrows():
        mid = m["model_id"]
        live_path = os.path.join(step24_dir, "preds", f"{mid}.csv")
        ref_path = reference_file(mid)
        live_release = versions.get(mid, "")
        ref_major = (
            os.path.basename(ref_path).rsplit("_", 1)[1][:-4] if ref_path else ""
        )
        live_major = live_release.split(".")[0] if live_release else ""
        st = {
            "model_id": mid,
            "slug": m["slug"],
            "group": m["group"],
            "live_preds": os.path.exists(live_path),
            "live_release": live_release,
            "ref_file": os.path.basename(ref_path) if ref_path else "",
            "version_match": bool(live_major) and live_major == ref_major,
        }
        status.append(st)
        if not (st["live_preds"] and ref_path):
            print(f"  [skip] {mid}: live={st['live_preds']} ref={bool(ref_path)}")
            continue

        live = pd.read_csv(live_path)
        if len(live) != len(shortlist) or list(live["input"]) != list(
            shortlist["smiles"]
        ):
            raise RuntimeError(
                f"{mid}: live output rows do not line up with the shortlist"
            )
        ref_cols = set(pd.read_csv(ref_path, nrows=0).columns)
        columns = [
            c
            for c in live.columns
            if c not in ID_COLS
            and c in ref_cols
            and pd.api.types.is_numeric_dtype(live[c])
        ]
        dropped = [c for c in live.columns if c not in ID_COLS and c not in columns]
        if dropped:
            print(
                f"  {mid}: {len(dropped)} non-numeric or unmatched column(s) not ranked: {dropped[:5]}"
            )
        if not columns:
            continue
        scores = {c: live[c].to_numpy(dtype=float) for c in columns}
        print(
            f"  ranking {mid} ({len(columns)} column(s)) against {os.path.basename(ref_path)}"
        )
        below, equal, n_ref, stored = stream_ranks(
            ref_path, columns, scores, set(in_ref.values())
        )

        for i, cid in enumerate(shortlist["compound_id"]):
            ref_smi = in_ref.get(cid)
            for c in columns:
                n = n_ref[c]
                x = scores[c][i]
                pct = (
                    (below[c][i] + 0.5 * equal[c][i]) / n * 100
                    if n and not np.isnan(x)
                    else np.nan
                )
                rows.append(
                    {
                        "compound_id": cid,
                        "compound_name": shortlist.loc[i, "compound_name"],
                        "tier": shortlist.loc[i, "tier"],
                        "variant": shortlist.loc[i, "variant"],
                        "rank_on": shortlist.loc[i, "rank_on"],
                        "model_id": mid,
                        "slug": m["slug"],
                        "group": m["group"],
                        "column": c,
                        "direction": directions.get((mid, c), "unknown"),
                        "score": x,
                        "percentile": pct,
                        "n_ref": n,
                        "version_match": st["version_match"],
                        "circular": (cid, mid) in circular,
                        "stored_ref_score": stored.get(ref_smi, {}).get(c, np.nan)
                        if ref_smi
                        else np.nan,
                    }
                )

    out = pd.DataFrame(rows)
    out.to_csv(os.path.join(output_dir, "literature_percentiles.csv"), index=False)
    pd.DataFrame(status).to_csv(
        os.path.join(output_dir, "model_status.csv"), index=False
    )
    n_mismatch = sum(
        1
        for s in status
        if s["live_preds"] and s["ref_file"] and not s["version_match"]
    )
    print(f"\n{len(out)} rows -> {output_dir}/literature_percentiles.csv")
    print(
        f"Models: {sum(s['live_preds'] for s in status)} live, "
        f"{sum(bool(s['ref_file']) for s in status)} with reference file, "
        f"{n_mismatch} with a live/reference version mismatch."
    )


if __name__ == "__main__":
    main()

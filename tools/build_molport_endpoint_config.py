"""Generate the reviewable endpoint template for config/molport_endpoints.csv.

The MolPort screen (5.3M compounds) was run against 70 Ersilia model snapshots on the AI2050
cluster. Only a subset is useful for compound selection: the featurizers are embeddings (and 634 GB
of the 694 GB total), so they are excluded outright. This tool reads the real CSV headers of the
retained models from their per-model prediction files in data/raw (the same files step 25 reads)
and emits one row per model column, tagged with the role it plays in a recipe.

The emitted file is a TEMPLATE. It is committed to git and meant to be edited by hand — the
`scored` column in particular encodes threshold-like decisions that are the user's to make, not the
pipeline's. Regenerating overwrites those edits, so regenerate only when the model set changes.

Columns of the emitted CSV
--------------------------
model_id     Ersilia identifier, e.g. eos5nqn.
version      Major version of the model, e.g. v2, from the Airtable snapshot (AIRTABLE_METADATA_FILE).
column_name  The output column as it appears in the prediction CSVs.
direction    higher | lower | na — which end of the column is the desirable one.
role         activity | gate | counter | abx | annotation (see below).
recipe       Pipe-separated recipe names the column belongs to, or `all`.
staged       Yes/No — pull this column into the condensed table (step 25).
scored       Yes/No — let this column contribute to the recipe score (step 26).

Roles
-----
activity    Whole-cell or target activity against the recipe's organism. Scored.
gate        Permeability / accumulation / efflux. Scored by default; whether it should instead
            *filter* is an open decision (see scripts/README.md).
counter     Cytotoxicity and assay-interference. Carried, not scored, until cutoffs are agreed.
abx         Resemblance to known antibiotics. Deliberately NEVER scored — carried as columns so
            the novelty call can be made on the final table rather than baked into the ranking.
annotation  Context carried through to the output table but never scored (ADMET, NTD rules, and
            the per-assay sub-columns of the ChEMBL consensus models).

Usage
-----
    python tools/build_molport_endpoint_config.py
    python tools/build_molport_endpoint_config.py --force   # overwrite
    python tools/build_molport_endpoint_config.py --allow-missing --out /tmp/x.csv   # partial

Reads data/raw/molport/{model}_{vMajor}.csv, then data/raw/chembl_predictions/molport/, at the
version the Airtable snapshot gives. Download them first with `eosvc download --path data/raw`.
"""

import argparse
import csv
import os
import sys

root = os.path.dirname(os.path.abspath(__file__))
repo_root = os.path.abspath(os.path.join(root, ".."))
sys.path.append(os.path.join(root, "..", "src"))

from airtable_utils import load_airtable_metadata, prediction_version  # noqa: E402
from default import MOLPORT_ENDPOINT_CONFIG, MOLPORT_PREDICTION_DIRS  # noqa: E402

config_dir = os.path.join(repo_root, "config")
raw_dir = os.path.join(repo_root, "data", "raw")
os.makedirs(config_dir, exist_ok=True)

# ---------------------------------------------------------------------------
# The model set
# ---------------------------------------------------------------------------
# Versions are not set here: each model is read at the major version of its release in the Airtable
# snapshot, so the config always matches the predictions the rest of the paper uses.
#
# Deliberately absent:
#   eos4u6p, eos8aa5, eos3l5f, eos82v1, eos4ex3, eos5axz  — featurizers (embeddings), 626 GB.
#   eos0p1a, eos0h1a                                       — unidentified, absent from the Hub
#                                                             Airtable and 404 on GitHub.
#   eos7ike                                                — eNTRy rules, only 417/533 chunks
#                                                             precalculated (78% coverage).
#   eos4k4f                                                — the standardizer. It was run on the RAW
#       library (raw_data/) while every other model was run on the STANDARDIZED one (input/), so its
#       `input` column holds a different SMILES string for the same molecule (verified on chunks 0
#       and 250: 8,708 of 10,000 rows differ in spelling, none in structure). Its rows ARE still
#       positionally aligned, but staging it would force the row-alignment assertion in step 25 to
#       carry an exception, and the assertion is the thing keeping the whole positional-concatenation
#       approach honest. Its only needed output is the Murcko scaffold, which step 26 computes with
#       rdkit on the few thousand top-ranked compounds instead of all 5.3M.
SPECS = {
    # --- Pathogen panel added 2026-12-05 ----------------------------------------
    # These are models from the manuscript's own panel (config/endpoint_selection.csv and
    # config/pathogens_of_interest.csv) that were precalculated on MolPort but never staged here.
    # Recipe membership for all models now lives in config/molport_recipe_blocks.csv; the
    # `recipe` tag below only groups them for readability.
    "eos81zy": dict(role="activity", recipe="grampos", direction="higher"),
    "eos5q52": dict(role="activity", recipe="grampos", direction="higher"),
    "eos18ie": dict(role="activity", recipe="grampos", direction="higher"),
    "eos69jj": dict(role="activity", recipe="gonorrhoea", direction="higher"),
    "eos5qya": dict(role="activity", recipe="gonorrhoea", direction="higher"),
    "eos7iak": dict(role="activity", recipe="enteric", direction="higher"),
    "eos9eyo": dict(role="activity", recipe="enteric", direction="higher"),
    "eos8jx6": dict(role="activity", recipe="fungal", direction="higher"),
    "eos8v1a": dict(role="activity", recipe="helminth", direction="higher"),
    # Liability / developability blocks.
    "eos2egp": dict(role="liability", recipe="all", direction="lower"),
    "eos9cvt": dict(role="adme", recipe="all", direction="na"),
    "eos12x7": dict(role="complexity", recipe="all", direction="na"),
    "eos96f4": dict(role="complexity", recipe="all", direction="na"),
    # --- Gram-negative activity -------------------------------------------------
    "eos5nqn": dict(role="activity", recipe="gramneg", direction="higher"),
    "eos5eya": dict(role="activity", recipe="gramneg|eskape", direction="higher"),
    "eos2e3s": dict(role="activity", recipe="gramneg|eskape", direction="higher"),
    "eos6wb7": dict(role="activity", recipe="gramneg|eskape", direction="higher"),
    "eos9bpi": dict(role="activity", recipe="gramneg|eskape", direction="higher"),
    "eos21dr": dict(role="activity", recipe="gramneg|eskape", direction="higher"),
    "eos3804": dict(role="activity", recipe="gramneg|eskape", direction="higher"),
    # --- Gram-negative accumulation / efflux ------------------------------------
    "eos4r1g": dict(role="gate", recipe="gramneg", direction="higher"),
    "eos4n4d": dict(role="gate", recipe="gramneg", direction="higher"),
    "eos3lyd": dict(role="gate", recipe="gramneg", direction="higher"),
    "eos7l5m": dict(role="gate", recipe="gramneg", direction="lower"),
    "eos5bsw": dict(role="gate", recipe="gramneg", direction="higher"),
    # --- M. tuberculosis --------------------------------------------------------
    "eos46ev": dict(role="activity", recipe="mtb", direction="higher"),
    "eos9ivc": dict(role="activity", recipe="mtb", direction="higher"),
    "eos43d6": dict(role="activity", recipe="mtb", direction="higher"),
    "eos3ujl": dict(role="gate", recipe="mtb", direction="higher"),
    "eos5jv3": dict(role="gate", recipe="mtb", direction="higher"),
    "eos8d8a": dict(role="gate", recipe="mtb", direction="higher"),
    "eos1lb5": dict(role="gate", recipe="mtb", direction="higher"),
    # --- Broad-spectrum ESKAPE --------------------------------------------------
    "eos8lcw": dict(role="activity", recipe="eskape", direction="higher"),
    "eos4e40": dict(role="activity", recipe="eskape", direction="higher"),
    "eos74km": dict(role="activity", recipe="eskape", direction="higher"),
    # --- Malaria ----------------------------------------------------------------
    "eos4an7": dict(role="activity", recipe="malaria", direction="higher"),
    # Added 2026-12-07. Directions follow config/endpoint_selection.csv.
    "eos4rta": dict(role="activity", recipe="malaria", direction="higher"),
    "eos4zfy": dict(role="activity", recipe="malaria", direction="higher"),
    "eos80ch": dict(role="activity", recipe="malaria", direction="higher"),
    # --- Shared across every recipe ---------------------------------------------
    "eos7dg4": dict(role="annotation", recipe="all", direction="na"),
    "eos42ez": dict(role="counter", recipe="all", direction="lower"),
    # MMV HepG2 cytotoxicity (added 2026-12-07); in config/cytotoxicity_models.csv, like eos42ez.
    "eos3le9": dict(role="counter", recipe="all", direction="lower"),
    "eos7ye0": dict(role="counter", recipe="all", direction="lower"),
    "eos11sm": dict(role="abx", recipe="all", direction="higher"),
    "eos2xeq": dict(role="abx", recipe="all", direction="higher"),
    "eos6ojg": dict(role="abx", recipe="all", direction="higher"),
    "eos19mt": dict(role="abx", recipe="all", direction="higher"),
    # --- ADMET panels -----------------------------------------------------------
    # ADMET panel. eos7m30 replaces eos7d58 (identical columns). Its toxicity endpoints are
    # liabilities and its physicochemical descriptors are annotation (EOS7M30_LIABILITY and
    # EOS7M30_ANNOTATION below); every other column is ADME.
    "eos7m30": dict(role="adme", recipe="all", direction="na"),
    # PhaKinPro pharmacokinetic panel (added 2026-12-07). Carried as ADME, not scored.
    "eos39dp": dict(role="adme", recipe="all", direction="na"),
}

# The one column of a ChEMBL consensus model that is scored. Where a model emits it, its per-assay
# sub-columns (chembl_single_point_N, chembl_dose_response_N, pubchem_aid*, ...) are ALL carried as
# annotation instead. Scoring the sub-columns alongside the consensus would weight a model by how
# many assays happened to be curated for its organism — eos4an7 would contribute 21 columns to the
# malaria rank and eos46ev just 1. Matches SCORE_COL in src/default.py, which is how steps 05 and 06
# already read these models.
CONSENSUS_COLUMN = "consensus_score"

# Columns whose direction is the opposite of their model's default.
DIRECTION_OVERRIDES = {
    ("eos74km", "inactive"): "lower",
}

# eos74km predicts which class of organism a compound is active against, so its five columns do not
# all belong to the same recipe: ranking an antibacterial ESKAPE selection on `fungi` or `acid_fast`
# would be wrong. Each column is routed to the recipe it actually speaks to, and `fungi` is carried
# as annotation because none of the four recipes is antifungal.
COLUMN_OVERRIDES = {
    ("eos74km", "gram_negative"): dict(recipe="gramneg|eskape"),
    ("eos74km", "gram_positive"): dict(recipe="eskape"),
    ("eos74km", "acid_fast"): dict(recipe="mtb"),
    ("eos74km", "inactive"): dict(recipe="gramneg|mtb|eskape"),
    ("eos74km", "fungi"): dict(role="annotation", direction="na", recipe="all"),
}

# eos7m30 columns that are not ADME: toxicity endpoints (liability, lower is better) and
# physicochemical descriptors (annotation).
EOS7M30_LIABILITY = [
    "ames",
    "carcinogens_lagunin",
    "clintox",
    "dili",
    "herg",
    "ld50_zhu",
    "nr_ahr",
    "nr_ar",
    "nr_ar_lbd",
    "nr_aromatase",
    "nr_er",
    "nr_er_lbd",
    "nr_ppar_gamma",
    "skin_reaction",
    "sr_are",
    "sr_atad5",
    "sr_hse",
    "sr_mmp",
    "sr_p53",
]
EOS7M30_ANNOTATION = [
    "hydrogen_bond_acceptors",
    "hydrogen_bond_donors",
    "lipinski",
    "logp",
    "molecular_weight",
    "qed",
    "stereo_centers",
    "tpsa",
]
for _col in EOS7M30_LIABILITY:
    COLUMN_OVERRIDES[("eos7m30", _col)] = dict(role="liability", direction="lower")
for _col in EOS7M30_ANNOTATION:
    COLUMN_OVERRIDES[("eos7m30", _col)] = dict(role="annotation")

# Roles never scored by the legacy `scored` column of config/molport_endpoints.csv. That column
# is now only a staging-time default: since 2026-12-05 the recipes decide what is scored, in
# config/molport_recipe_blocks.csv.
NEVER_SCORED = {"abx", "annotation", "counter", "liability", "adme", "complexity"}


def find_file(snapshot):
    """Return the path of a model's MolPort prediction file in data/raw, or None if absent."""
    for sub in MOLPORT_PREDICTION_DIRS:
        path = os.path.join(raw_dir, *sub.split("/"), f"{snapshot}.csv")
        if os.path.exists(path):
            return path
    return None


def read_columns(path):
    """Read the output column names of a prediction file.

    Parameters
    ----------
    path : str
        Path to a per-model MolPort prediction CSV.

    Returns
    -------
    list of str
        Output columns, with the shared `key` and `input` columns removed.
    """
    with open(path, newline="") as fh:
        header = next(csv.reader(fh))
    return [c for c in header if c not in ("key", "input")]


def classify(model_id, spec, column, has_consensus):
    """Assign role, direction and scored flag to one model output column.

    Parameters
    ----------
    model_id : str
        Ersilia identifier.
    spec : dict
        The model's entry in SPECS.
    column : str
        Output column name.
    has_consensus : bool
        Whether this model emits a `consensus_score` column. If it does, that column alone is
        scored and every sibling column is demoted to annotation.

    Returns
    -------
    tuple of (str, str, str, str)
        (role, direction, recipe, scored) where scored is "Yes" or "No".
    """
    role = spec["role"]
    direction = spec["direction"]
    recipe = spec["recipe"]

    if role == "activity" and has_consensus and column != CONSENSUS_COLUMN:
        role = "annotation"
        direction = "na"

    direction = DIRECTION_OVERRIDES.get((model_id, column), direction)

    override = COLUMN_OVERRIDES.get((model_id, column), {})
    role = override.get("role", role)
    direction = override.get("direction", direction)
    recipe = override.get("recipe", recipe)

    scored = "No" if role in NEVER_SCORED else "Yes"
    return role, direction, recipe, scored


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--force",
        action="store_true",
        help="Overwrite the config file if it already exists.",
    )
    parser.add_argument(
        "--allow-missing",
        action="store_true",
        help="Leave out models whose prediction file is absent instead of stopping.",
    )
    parser.add_argument("--out", help="Write here instead of config/ (for checks).")
    args = parser.parse_args()

    out_path = args.out or os.path.join(config_dir, MOLPORT_ENDPOINT_CONFIG)
    if os.path.exists(out_path) and not args.force:
        print(
            f"{out_path} already exists. Re-run with --force to overwrite hand edits."
        )
        return

    meta = load_airtable_metadata(verbose=False)
    rows, missing = [], []
    for model_id, spec in SPECS.items():
        version = prediction_version(model_id, meta)
        path = find_file(f"{model_id}_{version}")
        if path is None:
            missing.append(f"{model_id}_{version}")
            continue
        columns = read_columns(path)
        has_consensus = CONSENSUS_COLUMN in columns
        marker = " (consensus)" if has_consensus else ""
        print(f"  {model_id}_{version:<3} {len(columns):4d} columns{marker}")
        for column in columns:
            role, direction, recipe, scored = classify(
                model_id, spec, column, has_consensus
            )
            rows.append(
                {
                    "model_id": model_id,
                    "version": version,
                    "column_name": column,
                    "direction": direction,
                    "role": role,
                    "recipe": recipe,
                    "staged": "Yes",
                    "scored": scored,
                }
            )

    if missing:
        dirs = ", ".join(f"data/raw/{d}" for d in MOLPORT_PREDICTION_DIRS)
        msg = f"{len(missing)} models have no prediction file in {dirs}: {', '.join(missing)}"
        if not args.allow_missing:
            sys.exit(
                msg
                + "\nDownload them, or re-run with --allow-missing to leave them out."
            )
        print(f"\nSkipped {msg}")

    fieldnames = [
        "model_id",
        "version",
        "column_name",
        "direction",
        "role",
        "recipe",
        "staged",
        "scored",
    ]
    with open(out_path, "w", newline="") as fh:
        writer = csv.DictWriter(fh, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)

    n_scored = sum(1 for r in rows if r["scored"] == "Yes")
    print(f"\n-> {out_path}")
    print(
        f"   {len(SPECS) - len(missing)} models, {len(rows)} columns, {n_scored} scored by default"
    )


if __name__ == "__main__":
    main()

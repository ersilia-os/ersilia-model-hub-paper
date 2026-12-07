"""Generate the reviewable endpoint template for config/22_molport_endpoints.csv.

The MolPort screen (5.3M compounds) was run against 70 Ersilia model snapshots on the AI2050
cluster. Only a subset is useful for compound selection: the featurizers are embeddings (and 634 GB
of the 694 GB total), so they are excluded outright. This tool reads the real CSV headers of the
retained models straight from S3 and emits one row per model column, tagged with the role it plays
in a recipe.

The emitted file is a TEMPLATE. It is committed to git and meant to be edited by hand — the
`scored` column in particular encodes threshold-like decisions that are the user's to make, not the
pipeline's. Regenerating overwrites those edits, so regenerate only when the model set changes.

Columns of the emitted CSV
--------------------------
model_id     Ersilia identifier, e.g. eos5nqn.
version      Major version of the snapshot used, e.g. v2. Highest available version per model.
column_name  The output column as it appears in the prediction CSVs.
direction    higher | lower | na — which end of the column is the desirable one.
role         activity | gate | counter | abx | annotation (see below).
recipe       Pipe-separated recipe names the column belongs to, or `all`.
staged       Yes/No — pull this column into the condensed table (step 22).
scored       Yes/No — let this column contribute to the recipe score (step 23).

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
    AWS_PROFILE=ai2050 python tools/build_molport_endpoint_config.py
    AWS_PROFILE=ai2050 python tools/build_molport_endpoint_config.py --force   # overwrite

Requires the `ai2050` AWS profile (account 240359167062).
"""

import argparse
import csv
import os
import sys

import boto3

root = os.path.dirname(os.path.abspath(__file__))
repo_root = os.path.abspath(os.path.join(root, ".."))
sys.path.append(os.path.join(root, "..", "src"))

from default import (  # noqa: E402
    AI2050_BUCKET,
    AI2050_PROFILE,
    AI2050_REGION,
    MOLPORT_ENDPOINT_CONFIG,
    MOLPORT_OUTPUT_PREFIX,
)

config_dir = os.path.join(repo_root, "config")
os.makedirs(config_dir, exist_ok=True)

# ---------------------------------------------------------------------------
# The model set
# ---------------------------------------------------------------------------
# Version is the highest major version precalculated on MolPort. Several models were recalculated
# on 1-2 Dec 2026 (the _v5/_v6 snapshots); the older _v3/_v4 outputs are left alone.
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
#       positionally aligned, but staging it would force the row-alignment assertion in step 22 to
#       carry an exception, and the assertion is the thing keeping the whole positional-concatenation
#       approach honest. Its only needed output is the Murcko scaffold, which step 23 computes with
#       rdkit on the few thousand top-ranked compounds instead of all 5.3M.
SPECS = {
    # --- Pathogen panel added 2026-12-05 ----------------------------------------
    # These are models from the manuscript's own panel (config/08_endpoint_selection.csv and
    # config/pathogens_of_interest.csv) that were precalculated on MolPort but never staged here.
    # Recipe membership for all models now lives in config/23_molport_recipe_blocks.csv; the
    # `recipe` tag below only groups them for readability.
    "eos81zy": dict(version="v6", role="activity", recipe="grampos", direction="higher"),
    "eos5q52": dict(version="v5", role="activity", recipe="grampos", direction="higher"),
    "eos18ie": dict(version="v1", role="activity", recipe="grampos", direction="higher"),
    "eos69jj": dict(version="v1", role="activity", recipe="gonorrhoea", direction="higher"),
    "eos5qya": dict(version="v5", role="activity", recipe="gonorrhoea", direction="higher"),
    "eos7iak": dict(version="v5", role="activity", recipe="enteric", direction="higher"),
    "eos9eyo": dict(version="v5", role="activity", recipe="enteric", direction="higher"),
    "eos8jx6": dict(version="v5", role="activity", recipe="fungal", direction="higher"),
    "eos8v1a": dict(version="v5", role="activity", recipe="helminth", direction="higher"),
    # Liability / developability blocks.
    "eos2egp": dict(version="v1", role="liability", recipe="all", direction="lower"),
    "eos9cvt": dict(version="v1", role="adme", recipe="all", direction="na"),
    "eos12x7": dict(version="v1", role="complexity", recipe="all", direction="na"),
    "eos96f4": dict(version="v1", role="complexity", recipe="all", direction="na"),
    # --- Gram-negative activity -------------------------------------------------
    "eos5nqn": dict(version="v2", role="activity", recipe="gramneg", direction="higher"),
    "eos5eya": dict(version="v5", role="activity", recipe="gramneg|eskape", direction="higher"),
    "eos2e3s": dict(version="v5", role="activity", recipe="gramneg|eskape", direction="higher"),
    "eos6wb7": dict(version="v5", role="activity", recipe="gramneg|eskape", direction="higher"),
    "eos9bpi": dict(version="v5", role="activity", recipe="gramneg|eskape", direction="higher"),
    "eos21dr": dict(version="v6", role="activity", recipe="gramneg|eskape", direction="higher"),
    "eos3804": dict(version="v1", role="activity", recipe="gramneg|eskape", direction="higher"),
    # --- Gram-negative accumulation / efflux ------------------------------------
    "eos4r1g": dict(version="v1", role="gate", recipe="gramneg", direction="higher"),
    "eos4n4d": dict(version="v1", role="gate", recipe="gramneg", direction="higher"),
    "eos3lyd": dict(version="v1", role="gate", recipe="gramneg", direction="higher"),
    "eos7l5m": dict(version="v1", role="gate", recipe="gramneg", direction="lower"),
    "eos5bsw": dict(version="v1", role="gate", recipe="gramneg", direction="higher"),
    # --- M. tuberculosis --------------------------------------------------------
    "eos46ev": dict(version="v1", role="activity", recipe="mtb", direction="higher"),
    "eos9ivc": dict(version="v2", role="activity", recipe="mtb", direction="higher"),
    "eos43d6": dict(version="v5", role="activity", recipe="mtb", direction="higher"),
    "eos3ujl": dict(version="v1", role="gate", recipe="mtb", direction="higher"),
    "eos5jv3": dict(version="v1", role="gate", recipe="mtb", direction="higher"),
    "eos8d8a": dict(version="v2", role="gate", recipe="mtb", direction="higher"),
    "eos1lb5": dict(version="v2", role="gate", recipe="mtb", direction="higher"),
    # --- Broad-spectrum ESKAPE --------------------------------------------------
    "eos8lcw": dict(version="v5", role="activity", recipe="eskape", direction="higher"),
    "eos4e40": dict(version="v1", role="activity", recipe="eskape", direction="higher"),
    "eos74km": dict(version="v1", role="activity", recipe="eskape", direction="higher"),
    # --- Malaria ----------------------------------------------------------------
    "eos4an7": dict(version="v5", role="activity", recipe="malaria", direction="higher"),
    # NOTE: no ADMET annotation block. `eos7d58_v1` was dropped at the user's request; the
    # preferred alternative, `eos7m30`, was never run on this library (it is absent from
    # output/Molport_Screening_Compounds_5.3M/). Malaria developability therefore rests on
    # eos7dg4 alone until eos7m30 is screened.
    # --- Shared across every recipe ---------------------------------------------
    "eos7dg4": dict(version="v1", role="annotation", recipe="all", direction="na"),
    "eos42ez": dict(version="v1", role="counter", recipe="all", direction="lower"),
    "eos7ye0": dict(version="v2", role="counter", recipe="all", direction="lower"),
    "eos11sm": dict(version="v1", role="abx", recipe="all", direction="higher"),
    "eos2xeq": dict(version="v1", role="abx", recipe="all", direction="higher"),
    "eos6ojg": dict(version="v1", role="abx", recipe="all", direction="higher"),
    "eos19mt": dict(version="v2", role="abx", recipe="all", direction="higher"),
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

# Roles that never contribute to a recipe score.
# Roles never scored by the legacy `scored` column of config/22_molport_endpoints.csv. That column
# is now only a staging-time default: since 2026-12-05 the recipes decide what is scored, in
# config/23_molport_recipe_blocks.csv.
NEVER_SCORED = {"abx", "annotation", "counter", "liability", "adme", "complexity"}


def fetch_columns(session, model_id, version):
    """Read the output column names of a model's MolPort predictions from S3.

    Parameters
    ----------
    session : boto3.Session
        Session bound to the AI2050 account.
    model_id : str
        Ersilia identifier, e.g. "eos5nqn".
    version : str
        Major version, e.g. "v2".

    Returns
    -------
    list of str
        Output columns, with the shared `key` and `input` columns removed.

    Raises
    ------
    RuntimeError
        If the model's first result chunk is absent from the bucket.
    """
    s3 = session.client("s3", region_name=AI2050_REGION)
    snapshot = f"{model_id}_{version}"
    key = f"{MOLPORT_OUTPUT_PREFIX}{snapshot}/{snapshot}_results_000.csv"
    try:
        body = s3.get_object(Bucket=AI2050_BUCKET, Key=key, Range="bytes=0-8000")["Body"].read()
    except Exception as exc:
        raise RuntimeError(f"Could not read {key}: {exc}") from exc
    header = body.decode("utf8", "replace").split("\n")[0].strip()
    return [c for c in header.split(",") if c not in ("key", "input")]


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
        "--force", action="store_true", help="Overwrite the config file if it already exists."
    )
    args = parser.parse_args()

    out_path = os.path.join(config_dir, MOLPORT_ENDPOINT_CONFIG)
    if os.path.exists(out_path) and not args.force:
        print(f"{out_path} already exists. Re-run with --force to overwrite hand edits.")
        return

    try:
        session = boto3.Session(profile_name=AI2050_PROFILE)
    except Exception as exc:
        sys.exit(f"Could not open AWS profile '{AI2050_PROFILE}': {exc}")

    rows = []
    for model_id, spec in SPECS.items():
        columns = fetch_columns(session, model_id, spec["version"])
        has_consensus = CONSENSUS_COLUMN in columns
        marker = " (consensus)" if has_consensus else ""
        print(f"  {model_id}_{spec['version']:<3} {len(columns):4d} columns{marker}")
        for column in columns:
            role, direction, recipe, scored = classify(model_id, spec, column, has_consensus)
            rows.append({
                "model_id": model_id,
                "version": spec["version"],
                "column_name": column,
                "direction": direction,
                "role": role,
                "recipe": recipe,
                "staged": "Yes",
                "scored": scored,
            })

    fieldnames = [
        "model_id", "version", "column_name", "direction", "role", "recipe", "staged", "scored"
    ]
    with open(out_path, "w", newline="") as fh:
        writer = csv.DictWriter(fh, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)

    n_scored = sum(1 for r in rows if r["scored"] == "Yes")
    print(f"\n-> {out_path}")
    print(f"   {len(SPECS)} models, {len(rows)} columns, {n_scored} scored by default")


if __name__ == "__main__":
    main()

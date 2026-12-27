"""Generate config/molport_recipe_blocks.csv, the declarative definition of every MolPort recipe.

Why this file exists
--------------------
Recipe membership used to live in the `recipe` column of config/molport_endpoints.csv, which
worked while there were four recipes and stopped working at fourteen: a model belongs to many
recipes, in different blocks, sometimes in opposite directions (an organism scored UP in one recipe
is scored DOWN in a selectivity recipe). One row per (recipe, block, column) expresses that; a
pipe-joined string in a shared column does not.

config/molport_endpoints.csv therefore keeps one job — deciding what step 24 downloads — and
this file decides what each recipe scores.

Organism registry
-----------------
Models are grouped by the pathogen they predict, following the manuscript's own panel
(config/pathogens_of_interest.csv, config/endpoint_selection.csv) and taxonomy
(config/organism_taxonomy.csv). Each organism may carry two INDEPENDENT kinds of evidence:

  curated      - a consensus model trained on public ChEMBL/PubChem bioactivity records
  experimental - a model trained on one laboratory whole-cell screen

That distinction is what makes the `orthogonal` scoring mode possible, and it is recorded per row.

Versions
--------
Models are listed here without versions. Each row takes the major version of the model's release in
the Airtable snapshot (AIRTABLE_METADATA_FILE), the same version config/molport_endpoints.csv and
steps 24-25 use.

Usage
-----
    python tools/build_molport_recipe_blocks.py [--force]
"""

import argparse
import os
import sys

import pandas as pd

root = os.path.dirname(os.path.abspath(__file__))
repo_root = os.path.abspath(os.path.join(root, ".."))
sys.path.append(os.path.join(repo_root, "src"))

from airtable_utils import load_airtable_metadata, prediction_version  # noqa: E402

config_dir = os.path.join(repo_root, "config")
OUTPUT = "molport_recipe_blocks.csv"

# ---------------------------------------------------------------------------
# Organism registry: pathogen -> the model columns that speak to it
# ---------------------------------------------------------------------------
# (model_id, column_name, evidence). Every column listed here is scored "higher is more
# active"; recipes that want the opposite sense set the direction themselves.
ORGANISMS = {
    "Escherichia coli": [
        ("eos5eya", "consensus_score", "curated"),
        ("eos5nqn", "tolc_activity", "experimental"),
        ("eos5nqn", "hts_activity", "experimental"),
        ("eos4e40", "inhibition_50um", "experimental"),
    ],
    "Pseudomonas aeruginosa": [("eos2e3s", "consensus_score", "curated")],
    "Klebsiella pneumoniae": [("eos6wb7", "consensus_score", "curated")],
    "Enterobacter": [("eos9bpi", "consensus_score", "curated")],
    "Acinetobacter baumannii": [
        ("eos21dr", "consensus_score", "curated"),
        ("eos3804", "abaumannii_inhibition_probability", "experimental"),
    ],
    "Neisseria gonorrhoeae": [
        ("eos5qya", "chembl_dose_response_0", "curated"),
        ("eos69jj", "activity_score", "experimental"),
    ],
    "Campylobacter": [("eos7iak", "chembl_dose_response_0", "curated")],
    "Helicobacter pylori": [("eos9eyo", "chembl_dose_response_0", "curated")],
    "Staphylococcus aureus": [
        ("eos8lcw", "consensus_score", "curated"),
        ("eos18ie", "saureus_inhibition_probability", "experimental"),
    ],
    "Enterococcus faecium": [("eos81zy", "consensus_score", "curated")],
    "Streptococcus pneumoniae": [("eos5q52", "consensus_score", "curated")],
    "Mycobacterium tuberculosis": [
        ("eos43d6", "consensus_score", "curated"),
        ("eos46ev", "proba_chemtb", "experimental"),
        ("eos9ivc", "wcs_70percent_rank", "experimental"),
        ("eos9ivc", "mic50_10um_rank", "experimental"),
        ("eos9ivc", "mic90_10um_rank", "experimental"),
    ],
    "Candida albicans": [("eos8jx6", "consensus_score", "curated")],
    "Schistosoma mansoni": [("eos8v1a", "consensus_score", "curated")],
}

# Antimicrobial class-specificity heads (eos74km). Used as a weak organism-class prior.
CLASS_HEADS = {
    "gram_negative": "Gram-negative bacteria",
    "gram_positive": "Gram-positive bacteria",
    "acid_fast": "Mycobacteria (acid-fast)",
    "fungi": "Fungi",
}

# Gram-negative accumulation / efflux gate.
GRAMNEG_GATE = [
    ("eos4r1g", "entry_rank", "higher"),
    ("eos4n4d", "weighted_accumulation", "higher"),
    ("eos3lyd", "efflux_evader_rank", "higher"),
    ("eos5bsw", "retention_rank", "higher"),
    ("eos7l5m", "pumped_rank", "lower"),
    ("eos7l5m", "effluxed_rank", "lower"),
]

# Mycomembrane permeability gate.
MTB_GATE = [
    ("eos3ujl", "permeability_probability", "higher"),
    ("eos5jv3", "mycomembrane_permeation", "higher"),
    ("eos8d8a", "mycpermcheck_rank", "higher"),
    ("eos1lb5", "epr_rank", "higher"),
    ("eos1lb5", "diff_rank", "higher"),
    ("eos1lb5", "perm_rank_janardhan", "higher"),
    ("eos1lb5", "perm_rank_mtbpen", "higher"),
    ("eos1lb5", "perm_rank_lepori_mtb", "higher"),
    ("eos1lb5", "perm_rank_lepori_msm", "higher"),
]

# Liability block, all scored DOWN. Human cytotoxicity is the manuscript's own definition
# (config/cytotoxicity_models.csv); the rest are assay-interference and structural-alert counts.
LIABILITIES = [
    ("eos42ez", "cytotoxicity_hepg2", "lower"),
    ("eos42ez", "cytotoxicity_hskmc", "lower"),
    ("eos42ez", "cytotoxicity_imr90", "lower"),
    ("eos7ye0", "promiscuous", "lower"),
    ("eos7ye0", "reactive", "lower"),
    ("eos7ye0", "colloidal_aggregator", "lower"),
    ("eos7ye0", "other_assay_interference", "lower"),
    ("eos7ye0", "lilly_medchem_rule", "lower"),
    ("eos7ye0", "potential_electrophilic_rule", "lower"),
    ("eos2egp", "n_hits", "lower"),
    ("eos7dg4", "n_hits", "lower"),
    ("eos2xeq", "has_pains", "lower"),
    ("eos2xeq", "has_brenk", "lower"),
]

# Passive permeability / efflux in a human cell line. The broader eos7m30 ADMET panel is staged in
# config/molport_endpoints.csv but not scored by any recipe.
ADME = [
    ("eos9cvt", "caco2_papp", "higher"),
    ("eos9cvt", "caco2_er", "lower"),
    ("eos9cvt", "mdck_er", "lower"),
    ("eos9cvt", "nih_mdck_er", "lower"),
]

# Default block weights. Activity carries the recipe; a gate or a liability modulates it but must
# not outvote it. Applied AFTER each block is reduced to one value per model, so a model emitting
# 17 columns counts once - see score_blocks() in scripts/25_molport_selection_tree.py.
WEIGHTS = {
    "activity": 1.0,
    "gate": 0.5,
    "liability": 0.5,
    "adme": 0.5,
    "chemotype": 0.5,
}

# ---------------------------------------------------------------------------
# Recipe definitions
# ---------------------------------------------------------------------------
# organisms:      scored UP in the activity block
# against:        scored DOWN (selectivity recipes), or used as the comparison set
# gate:           "gramneg", "mtb" or None
# class_heads:    eos74km heads scored UP; `inactive` is always scored DOWN alongside them
# scoring:        depth | breadth | orthogonal | selective
RECIPES = {
    "gramneg": dict(
        label="Gram-negative (E. coli-led)",
        scoring="depth",
        gate="gramneg",
        organisms=[
            "Escherichia coli",
            "Pseudomonas aeruginosa",
            "Klebsiella pneumoniae",
            "Enterobacter",
            "Acinetobacter baumannii",
        ],
        class_heads=["gram_negative"],
        story="The original recipe: whole-cell Gram-negative activity plus the accumulation and "
        "efflux gate that decides whether a compound ever reaches its target.",
    ),
    "gramneg_who": dict(
        label="WHO critical Gram-negatives",
        scoring="depth",
        gate="gramneg",
        organisms=[
            "Acinetobacter baumannii",
            "Pseudomonas aeruginosa",
            "Klebsiella pneumoniae",
            "Enterobacter",
        ],
        class_heads=["gram_negative"],
        story="The carbapenem-resistant critical-priority tier, with E. coli deliberately removed. "
        "E. coli is the field's tool organism, not its clinical problem; excluding it stops "
        "the easiest target from carrying the ranking.",
    ),
    "grampos": dict(
        label="Gram-positive priority",
        scoring="depth",
        gate=None,
        organisms=[
            "Staphylococcus aureus",
            "Enterococcus faecium",
            "Streptococcus pneumoniae",
        ],
        class_heads=["gram_positive"],
        story="The half of ESKAPE that outer-membrane-focused screening ignores. No permeability "
        "gate is applied: Gram-positives have no outer membrane, so the Gram-negative "
        "accumulation rules do not describe entry here.",
    ),
    "eskape": dict(
        label="ESKAPE panel",
        scoring="breadth",
        gate=None,
        organisms=[
            "Enterococcus faecium",
            "Staphylococcus aureus",
            "Klebsiella pneumoniae",
            "Acinetobacter baumannii",
            "Pseudomonas aeruginosa",
            "Enterobacter",
            "Escherichia coli",
        ],
        class_heads=["gram_negative", "gram_positive"],
        story="The six ESKAPE organisms, now including Enterococcus faecium, which the earlier "
        "version was missing entirely. E. coli is retained by request, so read this as "
        "ESKAPE+E. coli rather than ESKAPE proper.",
    ),
    "mtb": dict(
        label="Mycobacterium tuberculosis",
        scoring="depth",
        gate="mtb",
        organisms=["Mycobacterium tuberculosis"],
        class_heads=["acid_fast"],
        story="Tuberculosis needs months of dosing, so the liability block matters more here than "
        "anywhere else in this set.",
    ),
    "respiratory": dict(
        label="Respiratory pathogens",
        scoring="breadth",
        gate=None,
        organisms=[
            "Streptococcus pneumoniae",
            "Klebsiella pneumoniae",
            "Staphylococcus aureus",
            "Acinetobacter baumannii",
        ],
        class_heads=[],
        story="Community- and hospital-acquired pneumonia in one panel, crossing the Gram divide. "
        "Pneumonia remains a leading infectious cause of death in children under five.",
    ),
    "enteric": dict(
        label="Enteric and gastric pathogens",
        scoring="breadth",
        gate=None,
        organisms=[
            "Campylobacter",
            "Helicobacter pylori",
            "Escherichia coli",
            "Enterobacter",
        ],
        class_heads=["gram_negative"],
        story="Diarrhoeal disease is among the largest causes of child mortality worldwide. "
        "EXPLORATORY: the Campylobacter and H. pylori models rest on 96 and ~1 training "
        "series respectively, the thinnest evidence in this whole set.",
    ),
    "gonorrhoea": dict(
        label="Neisseria gonorrhoeae",
        scoring="orthogonal",
        gate=None,
        organisms=["Neisseria gonorrhoeae"],
        class_heads=["gram_negative"],
        story="Untreatable gonorrhoea is a declared WHO high-priority threat as last-line "
        "cephalosporins fail. Two independent models exist - one curated, one a whole-cell "
        "screen - so agreement between them can be demanded rather than assumed. "
        "EXPLORATORY: the curated model saw only 438 compounds.",
    ),
    "orthogonal": dict(
        label="Orthogonal evidence",
        scoring="orthogonal",
        gate=None,
        organisms=[
            "Escherichia coli",
            "Staphylococcus aureus",
            "Acinetobacter baumannii",
            "Neisseria gonorrhoeae",
        ],
        class_heads=[],
        story="The strongest methodological guard available here. A compound only scores where a "
        "ChEMBL-curated consensus model AND an independent laboratory whole-cell screen "
        "agree, for the same organism. Single-model artefacts cannot survive it.",
    ),
    "broad_spectrum": dict(
        label="Broad spectrum across phyla",
        scoring="breadth",
        gate=None,
        organisms=[
            "Escherichia coli",
            "Pseudomonas aeruginosa",
            "Klebsiella pneumoniae",
            "Enterobacter",
            "Acinetobacter baumannii",
            "Neisseria gonorrhoeae",
            "Campylobacter",
            "Helicobacter pylori",
            "Staphylococcus aureus",
            "Enterococcus faecium",
            "Streptococcus pneumoniae",
            "Mycobacterium tuberculosis",
        ],
        class_heads=[],
        story="Twelve organisms spanning four phyla (Pseudomonadota, Campylobacterota, Bacillota, "
        "Actinomycetota). Scored for breadth, so this asks which compounds reach across the "
        "deepest evolutionary divides in bacteria.",
    ),
    "narrow_selective": dict(
        label="Narrow spectrum (selective)",
        scoring="selective",
        gate=None,
        organisms=[
            "Escherichia coli",
            "Pseudomonas aeruginosa",
            "Klebsiella pneumoniae",
            "Enterobacter",
            "Acinetobacter baumannii",
            "Neisseria gonorrhoeae",
            "Campylobacter",
            "Helicobacter pylori",
            "Staphylococcus aureus",
            "Enterococcus faecium",
            "Streptococcus pneumoniae",
            "Mycobacterium tuberculosis",
        ],
        class_heads=[],
        story="The deliberate mirror of broad_spectrum: strong against ONE organism and weak "
        "against the other eleven. Narrow-spectrum agents exert less selection pressure for "
        "resistance and spare the commensal flora. The selected organism is reported per "
        "compound, so this recipe answers 'selective against what?'.",
    ),
    "narrow_selective_strong": dict(
        label="Narrow spectrum, well-evidenced models only",
        scoring="selective",
        gate=None,
        organisms=[
            "Escherichia coli",
            "Pseudomonas aeruginosa",
            "Klebsiella pneumoniae",
            "Enterobacter",
            "Acinetobacter baumannii",
            "Staphylococcus aureus",
            "Enterococcus faecium",
            "Streptococcus pneumoniae",
            "Mycobacterium tuberculosis",
        ],
        class_heads=[],
        story="narrow_selective restricted to the nine organisms whose models saw at least 3,000 "
        "training compounds. The unrestricted version returns 72 of 100 compounds selective "
        "for Campylobacter, whose model was trained on 96 compounds - selectivity against a "
        "thin model measures the model, not the biology. This version drops Campylobacter "
        "(96), N. gonorrhoeae (438) and H. pylori (779) so the selectivity claim rests only "
        "on models that can support it.",
    ),
    "bacteria_specific": dict(
        label="Bacteria-specific (not a general poison)",
        scoring="selective",
        gate=None,
        organisms=[
            "Escherichia coli",
            "Pseudomonas aeruginosa",
            "Klebsiella pneumoniae",
            "Acinetobacter baumannii",
            "Staphylococcus aureus",
            "Enterococcus faecium",
            "Streptococcus pneumoniae",
        ],
        against=["Candida albicans", "Schistosoma mansoni"],
        class_heads=["gram_negative", "gram_positive"],
        story="Antibacterial but NOT antifungal and NOT antiparasitic, with human cytotoxicity "
        "scored down hard. A compound that looks active against every kingdom at once is "
        "usually a membrane disruptor or a reactive species, not a drug. This recipe is "
        "built to find the opposite: evidence of a bacteria-specific target.",
    ),
    "novel_chemotype": dict(
        label="Novel chemotype",
        scoring="depth",
        gate=None,
        organisms=[
            "Escherichia coli",
            "Pseudomonas aeruginosa",
            "Klebsiella pneumoniae",
            "Acinetobacter baumannii",
            "Staphylococcus aureus",
            "Enterococcus faecium",
            "Streptococcus pneumoniae",
        ],
        class_heads=[],
        chemotype=True,
        story="Active, and claimed by none of the 38 known antibiotic classes that eos19mt can "
        "recognise. The novelty filter removes compounds that RESEMBLE known antibiotics; "
        "this goes further and asks for compounds that do not belong to any described class "
        "at all - the new-scaffold story, stated as a score rather than hoped for.",
    ),
    "developable": dict(
        label="Developable broad-spectrum",
        scoring="depth",
        gate=None,
        organisms=[
            "Escherichia coli",
            "Klebsiella pneumoniae",
            "Acinetobacter baumannii",
            "Staphylococcus aureus",
            "Enterococcus faecium",
            "Streptococcus pneumoniae",
        ],
        class_heads=["gram_negative", "gram_positive"],
        adme=True,
        story="Activity weighted by whether the compound could ever become a drug: passive "
        "permeability up, efflux ratio down, liabilities down. The deliberate contrast to "
        "the pure-potency recipes, and the one whose hits should be the least exciting and "
        "the most progressable.",
    ),
}

# ---------------------------------------------------------------------------
# STEP 2 tracks
# ---------------------------------------------------------------------------
# Each track scores exactly like its base recipe; only the label and story differ. What sets a
# track apart is its eligibility (the "doors" a compound enters through), which is applied in
# scripts/25_molport_selection_tree.py, not here. Listed in the order step 25 reports them.
TRACKS = {
    "track21_gramneg": dict(
        base="gramneg",
        label="Track 2.1 - Gram-negative (three-door entry)",
        story=(
            "STEP 2's Gram-negative track. Eligibility is a union, not a cascade: a compound enters "
            "through GNEProp (eos5nqn, both endpoints at 0.2), through the Collins-lab Chemprop "
            "models (eos4e40 or eos3804 at 0.5), or through the ChEMBL consensus models (at least 3 "
            "of 5 Gram-negative organisms at 0.5). The doors share almost nothing, so they act as "
            "independent votes. The route column records which door(s) admitted each compound."
        ),
    ),
    "track22_grampos": dict(
        base="grampos",
        label="Track 2.2 - Gram-positive (two-door entry)",
        story=(
            "STEP 2's Gram-positive track, drawing from the STEP 1 survivors. Eligibility is a "
            "union of doors: the Collins-lab S. aureus model (eos18ie, Wong et al. 2024) at 0.3, or "
            "the ChEMBL consensus models with S. aureus at 0.5 required plus E. faecium or S. "
            "pneumoniae at 0.5. Ranking inside the pool is the Gram-positive recipe's own, with no "
            "permeability gate. The route column records which door(s) admitted each compound."
        ),
    ),
    "track21b_gramneg_selective": dict(
        base="gramneg",
        label="Track 2.1b - Gram-negative, selective (not Gram-positive)",
        story=(
            "The Track 2.1 pool, kept only where no Gram-positive model predicts activity: the "
            "Collins-lab S. aureus model and the three Gram-positive ChEMBL consensus models must "
            "all score below the library 75th percentile. 'Selective' means 'not predicted "
            "Gram-positive active', which is enrichment rather than proof."
        ),
    ),
    "track22b_broad": dict(
        base="eskape",
        label="Track 2.2b - Broad-spectrum (Gram-positive and Gram-negative)",
        story=(
            "The narrowed Track 2.2 pool, kept only where there is also Gram-negative evidence that "
            "does not come from the ChEMBL consensus models: the GNEProp door, the Collins-lab "
            "Gram-negative models, or a CO-ADD / EU-OpenScreen Gram-negative hit (0.65). The ChEMBL "
            "Gram-negative models are left out because they track general antibacterial activity. "
            "Ranked by the ESKAPE breadth recipe. The route column shows the Gram-positive door(s), "
            "then the Gram-negative evidence."
        ),
    ),
}
for _name, _track in TRACKS.items():
    RECIPES[_name] = dict(
        RECIPES[_track["base"]], label=_track["label"], story=_track["story"]
    )


def taxonomy():
    """Return {organism: (organism_class, phylum)} from the manuscript's taxonomy config."""
    tax = pd.read_csv(os.path.join(config_dir, "organism_taxonomy.csv"))
    sel = pd.read_csv(os.path.join(config_dir, "endpoint_selection.csv"))
    klass = dict(zip(sel["organism"], sel["organism_class"]))
    return {
        r.organism: (klass.get(r.organism, "Unknown"), r.phylum)
        for r in tax.itertuples()
    }


def rows_for_recipe(name, spec, tax, meta):
    """Expand one recipe definition into per-column rows, at snapshot versions."""
    rows = []

    def add(block, model_id, column, direction, organism="", evidence="na"):
        version = prediction_version(model_id, meta)
        oclass, phylum = tax.get(organism, ("", ""))
        rows.append(
            dict(
                recipe=name,
                scoring=spec["scoring"],
                label=spec["label"],
                block=block,
                weight=WEIGHTS[block],
                model_id=model_id,
                version=version,
                column_name=column,
                direction=direction,
                organism=organism,
                organism_class=oclass,
                phylum=phylum,
                evidence=evidence,
            )
        )

    for organism in spec["organisms"]:
        for model_id, column, evidence in ORGANISMS[organism]:
            add("activity", model_id, column, "higher", organism, evidence)

    # Selectivity recipes score a second organism set DOWN, in the same activity block.
    for organism in spec.get("against", []):
        for model_id, column, evidence in ORGANISMS[organism]:
            add("activity", model_id, column, "lower", organism, evidence)

    for head in spec.get("class_heads", []):
        add("activity", "eos74km", head, "higher", "", "class_prior")
    if spec.get("class_heads"):
        add("activity", "eos74km", "inactive", "lower", "", "class_prior")

    gate = {"gramneg": GRAMNEG_GATE, "mtb": MTB_GATE}.get(spec.get("gate"))
    if gate:
        for model_id, column, direction in gate:
            add("gate", model_id, column, direction)

    for model_id, column, direction in LIABILITIES:
        add("liability", model_id, column, direction)

    if spec.get("adme"):
        for model_id, column, direction in ADME:
            add("adme", model_id, column, direction)

    if spec.get("chemotype"):
        classes = pd.read_csv(os.path.join(config_dir, "antibiotic_resemblance.csv"))
        for column in classes.loc[classes.model_id == "eos19mt", "column_name"]:
            add("chemotype", "eos19mt", column, "lower")

    return rows


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--force", action="store_true", help="Overwrite an existing file."
    )
    parser.add_argument("--out", help="Write here instead of config/ (for checks).")
    args = parser.parse_args()

    path = args.out or os.path.join(config_dir, OUTPUT)
    if os.path.exists(path) and not args.force:
        sys.exit(f"{path} already exists. Re-run with --force to overwrite hand edits.")

    tax = taxonomy()
    meta = load_airtable_metadata(verbose=False)
    rows = []
    for name, spec in RECIPES.items():
        rows += rows_for_recipe(name, spec, tax, meta)
    df = pd.DataFrame(rows)

    staged = pd.read_csv(os.path.join(config_dir, "molport_endpoints.csv"))
    have = {(r.model_id, r.version, r.column_name) for r in staged.itertuples()}
    want = {(r.model_id, r.version, r.column_name) for r in df.itertuples()}
    unstaged = sorted(want - have)
    if unstaged:
        sys.exit(
            f"{len(unstaged)} recipe columns are not staged in molport_endpoints.csv, so no "
            f"recipe could read them. Add their models to SPECS in "
            f"tools/build_molport_endpoint_config.py first.\n  "
            + "\n  ".join(f"{m}_{v}__{c}" for m, v, c in unstaged[:15])
        )

    df.to_csv(path, index=False)
    print(f"-> {path}\n   {df.recipe.nunique()} recipes, {len(df)} rows")
    summary = (
        df[df.block == "activity"]
        .groupby("recipe")
        .agg(
            scoring=("scoring", "first"),
            organisms=("organism", lambda x: len({o for o in x if o})),
            activity_cols=("column_name", "size"),
        )
    )
    blocks = df.groupby("recipe")["block"].apply(lambda x: ",".join(sorted(set(x))))
    print(summary.join(blocks.rename("blocks")).to_string())

    # Write the stories next to the config so the narrative and the numbers cannot drift apart.
    story_dir = os.path.dirname(args.out) if args.out else config_dir
    story_path = os.path.join(story_dir, "molport_recipe_stories.csv")
    pd.DataFrame(
        [
            dict(
                recipe=n,
                label=s["label"],
                scoring=s["scoring"],
                story=" ".join(s["story"].split()),
            )
            for n, s in RECIPES.items()
        ]
    ).to_csv(story_path, index=False)
    print(f"-> {story_path}")


if __name__ == "__main__":
    main()

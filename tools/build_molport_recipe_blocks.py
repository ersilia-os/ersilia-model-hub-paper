"""Generate config/23_molport_recipe_blocks.csv, the declarative definition of every MolPort recipe.

Why this file exists
--------------------
Recipe membership used to live in the `recipe` column of config/22_molport_endpoints.csv, which
worked while there were four recipes and stopped working at fourteen: a model belongs to many
recipes, in different blocks, sometimes in opposite directions (an organism scored UP in one recipe
is scored DOWN in a selectivity recipe). One row per (recipe, block, column) expresses that; a
pipe-joined string in a shared column does not.

config/22_molport_endpoints.csv therefore keeps one job — deciding what step 22 downloads — and
this file decides what each recipe scores.

Organism registry
-----------------
Models are grouped by the pathogen they predict, following the manuscript's own panel
(config/pathogens_of_interest.csv, config/08_endpoint_selection.csv) and taxonomy
(config/organism_taxonomy.csv). Each organism may carry two INDEPENDENT kinds of evidence:

  curated      - a consensus model trained on public ChEMBL/PubChem bioactivity records
  experimental - a model trained on one laboratory whole-cell screen

That distinction is what makes the `orthogonal` scoring mode possible, and it is recorded per row.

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

config_dir = os.path.join(repo_root, "config")
OUTPUT = "23_molport_recipe_blocks.csv"

# ---------------------------------------------------------------------------
# Organism registry: pathogen -> the model columns that speak to it
# ---------------------------------------------------------------------------
# (model_id, version, column_name, evidence). Every column listed here is scored "higher is more
# active"; recipes that want the opposite sense set the direction themselves.
ORGANISMS = {
    "Escherichia coli": [
        ("eos5eya", "v5", "consensus_score", "curated"),
        ("eos5nqn", "v2", "tolc_activity", "experimental"),
        ("eos5nqn", "v2", "hts_activity", "experimental"),
        ("eos4e40", "v1", "inhibition_50um", "experimental"),
    ],
    "Pseudomonas aeruginosa": [("eos2e3s", "v5", "consensus_score", "curated")],
    "Klebsiella pneumoniae": [("eos6wb7", "v5", "consensus_score", "curated")],
    "Enterobacter": [("eos9bpi", "v5", "consensus_score", "curated")],
    "Acinetobacter baumannii": [
        ("eos21dr", "v6", "consensus_score", "curated"),
        ("eos3804", "v1", "abaumannii_inhibition_probability", "experimental"),
    ],
    "Neisseria gonorrhoeae": [
        ("eos5qya", "v5", "chembl_dose_response_0", "curated"),
        ("eos69jj", "v1", "activity_score", "experimental"),
    ],
    "Campylobacter": [("eos7iak", "v5", "chembl_dose_response_0", "curated")],
    "Helicobacter pylori": [("eos9eyo", "v5", "chembl_dose_response_0", "curated")],
    "Staphylococcus aureus": [
        ("eos8lcw", "v5", "consensus_score", "curated"),
        ("eos18ie", "v1", "saureus_inhibition_probability", "experimental"),
    ],
    "Enterococcus faecium": [("eos81zy", "v6", "consensus_score", "curated")],
    "Streptococcus pneumoniae": [("eos5q52", "v5", "consensus_score", "curated")],
    "Mycobacterium tuberculosis": [
        ("eos43d6", "v5", "consensus_score", "curated"),
        ("eos46ev", "v1", "proba_chemtb", "experimental"),
        ("eos9ivc", "v2", "wcs_70percent", "experimental"),
        ("eos9ivc", "v2", "mic50_10um", "experimental"),
        ("eos9ivc", "v2", "mic90_10um", "experimental"),
    ],
    "Candida albicans": [("eos8jx6", "v5", "consensus_score", "curated")],
    "Schistosoma mansoni": [("eos8v1a", "v5", "consensus_score", "curated")],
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
    ("eos4r1g", "v1", "entry_proba", "higher"),
    ("eos4n4d", "v1", "weighted_accumulation", "higher"),
    ("eos3lyd", "v1", "efflux_evader_proba", "higher"),
    ("eos5bsw", "v1", "retention_proba", "higher"),
    ("eos7l5m", "v1", "pumped_proba", "lower"),
    ("eos7l5m", "v1", "effluxed_proba", "lower"),
]

# Mycomembrane permeability gate.
MTB_GATE = [
    ("eos3ujl", "v1", "permeability_probability", "higher"),
    ("eos5jv3", "v1", "mycomembrane_permeation", "higher"),
    ("eos8d8a", "v2", "mycpermcheck", "higher"),
    ("eos1lb5", "v2", "epr_proba", "higher"),
    ("eos1lb5", "v2", "diff_proba", "higher"),
    ("eos1lb5", "v2", "perm_proba_janardhan", "higher"),
    ("eos1lb5", "v2", "perm_proba_mtbpen", "higher"),
    ("eos1lb5", "v2", "perm_proba_lepori_mtb", "higher"),
    ("eos1lb5", "v2", "perm_proba_lepori_msm", "higher"),
]

# Liability block, all scored DOWN. Human cytotoxicity is the manuscript's own definition
# (config/cytotoxicity_models.csv); the rest are assay-interference and structural-alert counts.
LIABILITIES = [
    ("eos42ez", "v1", "cytotoxicity_hepg2", "lower"),
    ("eos42ez", "v1", "cytotoxicity_hskmc", "lower"),
    ("eos42ez", "v1", "cytotoxicity_imr90", "lower"),
    ("eos7ye0", "v2", "promiscuous", "lower"),
    ("eos7ye0", "v2", "reactive", "lower"),
    ("eos7ye0", "v2", "colloidal_aggregator", "lower"),
    ("eos7ye0", "v2", "other_assay_interference", "lower"),
    ("eos7ye0", "v2", "lilly_medchem_rule", "lower"),
    ("eos7ye0", "v2", "potential_electrophilic_rule", "lower"),
    ("eos2egp", "v1", "n_hits", "lower"),
    ("eos7dg4", "v1", "n_hits", "lower"),
    ("eos2xeq", "v1", "has_pains", "lower"),
    ("eos2xeq", "v1", "has_brenk", "lower"),
]

# Passive permeability / efflux in a human cell line. Partly replaces the ADMET annotation lost
# when eos7d58 was dropped; eos7m30, the model actually wanted, was never run on this library.
ADME = [
    ("eos9cvt", "v1", "caco2_papp", "higher"),
    ("eos9cvt", "v1", "caco2_er", "lower"),
    ("eos9cvt", "v1", "mdck_er", "lower"),
    ("eos9cvt", "v1", "nih_mdck_er", "lower"),
]

# Default block weights. Activity carries the recipe; a gate or a liability modulates it but must
# not outvote it. Applied AFTER each block is reduced to one value per model, so a model emitting
# 17 columns counts once - see score_blocks() in scripts/23_molport_recipes.py.
WEIGHTS = {"activity": 1.0, "gate": 0.5, "liability": 0.5, "adme": 0.5, "chemotype": 0.5}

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
        label="Gram-negative (E. coli-led)", scoring="depth", gate="gramneg",
        organisms=["Escherichia coli", "Pseudomonas aeruginosa", "Klebsiella pneumoniae",
                   "Enterobacter", "Acinetobacter baumannii"],
        class_heads=["gram_negative"],
        story="The original recipe: whole-cell Gram-negative activity plus the accumulation and "
              "efflux gate that decides whether a compound ever reaches its target.",
    ),
    "gramneg_who": dict(
        label="WHO critical Gram-negatives", scoring="depth", gate="gramneg",
        organisms=["Acinetobacter baumannii", "Pseudomonas aeruginosa", "Klebsiella pneumoniae",
                   "Enterobacter"],
        class_heads=["gram_negative"],
        story="The carbapenem-resistant critical-priority tier, with E. coli deliberately removed. "
              "E. coli is the field's tool organism, not its clinical problem; excluding it stops "
              "the easiest target from carrying the ranking.",
    ),
    "grampos": dict(
        label="Gram-positive priority", scoring="depth", gate=None,
        organisms=["Staphylococcus aureus", "Enterococcus faecium", "Streptococcus pneumoniae"],
        class_heads=["gram_positive"],
        story="The half of ESKAPE that outer-membrane-focused screening ignores. No permeability "
              "gate is applied: Gram-positives have no outer membrane, so the Gram-negative "
              "accumulation rules do not describe entry here.",
    ),
    "eskape": dict(
        label="ESKAPE panel", scoring="breadth", gate=None,
        organisms=["Enterococcus faecium", "Staphylococcus aureus", "Klebsiella pneumoniae",
                   "Acinetobacter baumannii", "Pseudomonas aeruginosa", "Enterobacter",
                   "Escherichia coli"],
        class_heads=["gram_negative", "gram_positive"],
        story="The six ESKAPE organisms, now including Enterococcus faecium, which the earlier "
              "version was missing entirely. E. coli is retained by request, so read this as "
              "ESKAPE+E. coli rather than ESKAPE proper.",
    ),
    "mtb": dict(
        label="Mycobacterium tuberculosis", scoring="depth", gate="mtb",
        organisms=["Mycobacterium tuberculosis"], class_heads=["acid_fast"],
        story="Tuberculosis needs months of dosing, so the liability block matters more here than "
              "anywhere else in this set.",
    ),
    "respiratory": dict(
        label="Respiratory pathogens", scoring="breadth", gate=None,
        organisms=["Streptococcus pneumoniae", "Klebsiella pneumoniae", "Staphylococcus aureus",
                   "Acinetobacter baumannii"],
        class_heads=[],
        story="Community- and hospital-acquired pneumonia in one panel, crossing the Gram divide. "
              "Pneumonia remains a leading infectious cause of death in children under five.",
    ),
    "enteric": dict(
        label="Enteric and gastric pathogens", scoring="breadth", gate=None,
        organisms=["Campylobacter", "Helicobacter pylori", "Escherichia coli", "Enterobacter"],
        class_heads=["gram_negative"],
        story="Diarrhoeal disease is among the largest causes of child mortality worldwide. "
              "EXPLORATORY: the Campylobacter and H. pylori models rest on 96 and ~1 training "
              "series respectively, the thinnest evidence in this whole set.",
    ),
    "gonorrhoea": dict(
        label="Neisseria gonorrhoeae", scoring="orthogonal", gate=None,
        organisms=["Neisseria gonorrhoeae"], class_heads=["gram_negative"],
        story="Untreatable gonorrhoea is a declared WHO high-priority threat as last-line "
              "cephalosporins fail. Two independent models exist - one curated, one a whole-cell "
              "screen - so agreement between them can be demanded rather than assumed. "
              "EXPLORATORY: the curated model saw only 438 compounds.",
    ),
    "orthogonal": dict(
        label="Orthogonal evidence", scoring="orthogonal", gate=None,
        organisms=["Escherichia coli", "Staphylococcus aureus", "Acinetobacter baumannii",
                   "Neisseria gonorrhoeae"],
        class_heads=[],
        story="The strongest methodological guard available here. A compound only scores where a "
              "ChEMBL-curated consensus model AND an independent laboratory whole-cell screen "
              "agree, for the same organism. Single-model artefacts cannot survive it.",
    ),
    "broad_spectrum": dict(
        label="Broad spectrum across phyla", scoring="breadth", gate=None,
        organisms=["Escherichia coli", "Pseudomonas aeruginosa", "Klebsiella pneumoniae",
                   "Enterobacter", "Acinetobacter baumannii", "Neisseria gonorrhoeae",
                   "Campylobacter", "Helicobacter pylori", "Staphylococcus aureus",
                   "Enterococcus faecium", "Streptococcus pneumoniae",
                   "Mycobacterium tuberculosis"],
        class_heads=[],
        story="Twelve organisms spanning four phyla (Pseudomonadota, Campylobacterota, Bacillota, "
              "Actinomycetota). Scored for breadth, so this asks which compounds reach across the "
              "deepest evolutionary divides in bacteria.",
    ),
    "narrow_selective": dict(
        label="Narrow spectrum (selective)", scoring="selective", gate=None,
        organisms=["Escherichia coli", "Pseudomonas aeruginosa", "Klebsiella pneumoniae",
                   "Enterobacter", "Acinetobacter baumannii", "Neisseria gonorrhoeae",
                   "Campylobacter", "Helicobacter pylori", "Staphylococcus aureus",
                   "Enterococcus faecium", "Streptococcus pneumoniae",
                   "Mycobacterium tuberculosis"],
        class_heads=[],
        story="The deliberate mirror of broad_spectrum: strong against ONE organism and weak "
              "against the other eleven. Narrow-spectrum agents exert less selection pressure for "
              "resistance and spare the commensal flora. The selected organism is reported per "
              "compound, so this recipe answers 'selective against what?'.",
    ),
    "narrow_selective_strong": dict(
        label="Narrow spectrum, well-evidenced models only", scoring="selective", gate=None,
        organisms=["Escherichia coli", "Pseudomonas aeruginosa", "Klebsiella pneumoniae",
                   "Enterobacter", "Acinetobacter baumannii", "Staphylococcus aureus",
                   "Enterococcus faecium", "Streptococcus pneumoniae",
                   "Mycobacterium tuberculosis"],
        class_heads=[],
        story="narrow_selective restricted to the nine organisms whose models saw at least 3,000 "
              "training compounds. The unrestricted version returns 72 of 100 compounds selective "
              "for Campylobacter, whose model was trained on 96 compounds - selectivity against a "
              "thin model measures the model, not the biology. This version drops Campylobacter "
              "(96), N. gonorrhoeae (438) and H. pylori (779) so the selectivity claim rests only "
              "on models that can support it.",
    ),
    "bacteria_specific": dict(
        label="Bacteria-specific (not a general poison)", scoring="selective", gate=None,
        organisms=["Escherichia coli", "Pseudomonas aeruginosa", "Klebsiella pneumoniae",
                   "Acinetobacter baumannii", "Staphylococcus aureus", "Enterococcus faecium",
                   "Streptococcus pneumoniae"],
        against=["Candida albicans", "Schistosoma mansoni"],
        class_heads=["gram_negative", "gram_positive"],
        story="Antibacterial but NOT antifungal and NOT antiparasitic, with human cytotoxicity "
              "scored down hard. A compound that looks active against every kingdom at once is "
              "usually a membrane disruptor or a reactive species, not a drug. This recipe is "
              "built to find the opposite: evidence of a bacteria-specific target.",
    ),
    "novel_chemotype": dict(
        label="Novel chemotype", scoring="depth", gate=None,
        organisms=["Escherichia coli", "Pseudomonas aeruginosa", "Klebsiella pneumoniae",
                   "Acinetobacter baumannii", "Staphylococcus aureus", "Enterococcus faecium",
                   "Streptococcus pneumoniae"],
        class_heads=[], chemotype=True,
        story="Active, and claimed by none of the 38 known antibiotic classes that eos19mt can "
              "recognise. The novelty filter removes compounds that RESEMBLE known antibiotics; "
              "this goes further and asks for compounds that do not belong to any described class "
              "at all - the new-scaffold story, stated as a score rather than hoped for.",
    ),
    "developable": dict(
        label="Developable broad-spectrum", scoring="depth", gate=None,
        organisms=["Escherichia coli", "Klebsiella pneumoniae", "Acinetobacter baumannii",
                   "Staphylococcus aureus", "Enterococcus faecium", "Streptococcus pneumoniae"],
        class_heads=["gram_negative", "gram_positive"], adme=True,
        story="Activity weighted by whether the compound could ever become a drug: passive "
              "permeability up, efflux ratio down, liabilities down. The deliberate contrast to "
              "the pure-potency recipes, and the one whose hits should be the least exciting and "
              "the most progressable.",
    ),
}


def taxonomy():
    """Return {organism: (organism_class, phylum)} from the manuscript's taxonomy config."""
    tax = pd.read_csv(os.path.join(config_dir, "organism_taxonomy.csv"))
    sel = pd.read_csv(os.path.join(config_dir, "08_endpoint_selection.csv"))
    klass = dict(zip(sel["organism"], sel["organism_class"]))
    return {
        r.organism: (klass.get(r.organism, "Unknown"), r.phylum) for r in tax.itertuples()
    }


def rows_for_recipe(name, spec, tax):
    """Expand one recipe definition into per-column rows."""
    rows = []

    def add(block, model_id, version, column, direction, organism="", evidence="na"):
        oclass, phylum = tax.get(organism, ("", ""))
        rows.append(dict(
            recipe=name, scoring=spec["scoring"], label=spec["label"], block=block,
            weight=WEIGHTS[block], model_id=model_id, version=version, column_name=column,
            direction=direction, organism=organism, organism_class=oclass, phylum=phylum,
            evidence=evidence,
        ))

    for organism in spec["organisms"]:
        for model_id, version, column, evidence in ORGANISMS[organism]:
            add("activity", model_id, version, column, "higher", organism, evidence)

    # Selectivity recipes score a second organism set DOWN, in the same activity block.
    for organism in spec.get("against", []):
        for model_id, version, column, evidence in ORGANISMS[organism]:
            add("activity", model_id, version, column, "lower", organism, evidence)

    for head in spec.get("class_heads", []):
        add("activity", "eos74km", "v1", head, "higher", "", "class_prior")
    if spec.get("class_heads"):
        add("activity", "eos74km", "v1", "inactive", "lower", "", "class_prior")

    gate = {"gramneg": GRAMNEG_GATE, "mtb": MTB_GATE}.get(spec.get("gate"))
    if gate:
        for model_id, version, column, direction in gate:
            add("gate", model_id, version, column, direction)

    for model_id, version, column, direction in LIABILITIES:
        add("liability", model_id, version, column, direction)

    if spec.get("adme"):
        for model_id, version, column, direction in ADME:
            add("adme", model_id, version, column, direction)

    if spec.get("chemotype"):
        classes = pd.read_csv(os.path.join(config_dir, "antibiotic_resemblance.csv"))
        for column in classes.loc[classes.model_id == "eos19mt", "column_name"]:
            add("chemotype", "eos19mt", "v2", column, "lower")

    return rows


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--force", action="store_true", help="Overwrite an existing file.")
    args = parser.parse_args()

    path = os.path.join(config_dir, OUTPUT)
    if os.path.exists(path) and not args.force:
        sys.exit(f"{path} already exists. Re-run with --force to overwrite hand edits.")

    tax = taxonomy()
    rows = []
    for name, spec in RECIPES.items():
        rows += rows_for_recipe(name, spec, tax)
    df = pd.DataFrame(rows)

    staged = pd.read_csv(os.path.join(config_dir, "22_molport_endpoints.csv"))
    have = {(r.model_id, r.version, r.column_name) for r in staged.itertuples()}
    want = {(r.model_id, r.version, r.column_name) for r in df.itertuples()}
    unstaged = sorted(want - have)
    if unstaged:
        sys.exit(
            f"{len(unstaged)} recipe columns are not staged in 22_molport_endpoints.csv, so no "
            f"recipe could read them. Add their models to SPECS in "
            f"tools/build_molport_endpoint_config.py first.\n  "
            + "\n  ".join(f"{m}_{v}__{c}" for m, v, c in unstaged[:15])
        )

    df.to_csv(path, index=False)
    print(f"-> {path}\n   {df.recipe.nunique()} recipes, {len(df)} rows")
    summary = df[df.block == "activity"].groupby("recipe").agg(
        scoring=("scoring", "first"),
        organisms=("organism", lambda x: len({o for o in x if o})),
        activity_cols=("column_name", "size"),
    )
    blocks = df.groupby("recipe")["block"].apply(lambda x: ",".join(sorted(set(x))))
    print(summary.join(blocks.rename("blocks")).to_string())

    # Write the stories next to the config so the narrative and the numbers cannot drift apart.
    story_path = os.path.join(config_dir, "23_molport_recipe_stories.csv")
    pd.DataFrame([
        dict(recipe=n, label=s["label"], scoring=s["scoring"], story=" ".join(s["story"].split()))
        for n, s in RECIPES.items()
    ]).to_csv(story_path, index=False)
    print(f"-> {story_path}")


if __name__ == "__main__":
    main()

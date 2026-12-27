"""Apply the selection recipes to the condensed MolPort table.

The selection tree (default, 2026-12-08)
----------------------------------------
The deliverable is a tree of named datasets, each the one before it narrowed by one step:

    molport_data --a--> molport_a --b--> molport_ab                      (malaria, leaf)
                                  --c--> molport_ac --d--> molport_acd --e--> molport_acde (narrow, leaf)
                                                                       --f--> molport_acdf (broad, leaf)

    a  screenable: physchem, structural alerts, toxicity (incl. CO-ADD cytotoxicity, haemolysis)
    b  malaria: at least two of MMV, MAIP, ChEMBL agree
    c  Gram-negative: GNEProp, Collins or (ChEMBL confirmed by CO-ADD / EU-OS)
    d  novel: not like known antibiotics (four signed-off rows + beta-lactam motif)
    e  narrow spectrum: no Gram-positive signal
    f  broad spectrum: not in e, and Gram-positive evidence built like c's doors

Each leaf keeps EVERY compound, ranked, with a `scaffold_representative` flag on the best of each
Murcko scaffold. Nothing is cut to a fixed size. Every cutoff is a constant below, with the date
it was signed off; scripts/README.md carries the rationale.

The older recipes (below) still run with --recipes all. Their shared pre-filter "STEP 1" is now
step a plus the four antibiotic rows of step d, i.e. the 2026-12-07 STEP 1 plus the CO-ADD
toxicity filters, which moved into step a on 2026-12-08.

A "recipe" is an explicit, reviewable chain over the precalculated endpoints: an activity block for
a pathogen, an optional permeability/efflux gate, and a diversity pick. Four are defined in
config/molport_endpoints.csv — gramneg, mtb, eskape, malaria.

How a compound is scored
------------------------
Each scored endpoint is converted to a PERCENTILE RANK over the whole library, flipped where the
config says `lower` is better, and the recipe score is the mean of those ranks. This is the same
`rank_pct` -> `mean` convention steps 10 and 11 already use (ORGANISM_MERGE_METHOD /
ORGANISM_MERGE_AGG in src/default.py).

Ranking rather than thresholding is not a stylistic choice. eos5nqn's outputs have a median of
0.0004 and a 99th percentile of 0.07, so any absolute probability cutoff would be arbitrary and
would not transfer to the other models, whose scores live on completely different scales.

ESKAPE is scored differently: for breadth, a compound's score is how many organism activity blocks
it ranks highly in, not how extreme it is in any single one. Depth on one organism is what the
gramneg and mtb recipes already measure.

What is NOT applied
-------------------
Antibiotic-similarity (eos11sm, eos2xeq, eos6ojg, eos19mt) and the counter-screens (eos42ez,
eos7ye0) are carried into the output as COLUMNS and never filter or score anything. Their cutoffs
are decisions for a human to make while looking at the table — see scripts/README.md.

Output
------
    output/25_molport_selection_tree/25_molport_{ab,acde,acdf}_selection.csv  the three tree leaves
    output/25_molport_selection_tree/25_tree_counts.csv          size and scaffolds of every tree dataset
    output/25_molport_selection_tree/25_step_{a,b,c,d,e,f}.csv   what each step's criteria admit or remove
    output/25_molport_selection_tree/25_{recipe}_selection.csv   older recipes, ~100 scaffold-diverse compounds
    output/25_molport_selection_tree/25_recipe_summary.csv       one row per recipe, pool sizes and medians

Usage
-----
    python scripts/25_molport_selection_tree.py                   # the tree (default)
    python scripts/25_molport_selection_tree.py --recipes all     # every older recipe
    python scripts/25_molport_selection_tree.py --recipes gramneg,mtb
    python scripts/25_molport_selection_tree.py --pool-size 20000 --n-select 150

Requires scripts/24_molport_condense.py to have run first.
"""

import argparse
import os
import sys

import pandas as pd
import pyarrow.parquet as pq

root = os.path.dirname(os.path.abspath(__file__))
repo_root = os.path.abspath(os.path.join(root, ".."))
sys.path.append(os.path.join(root, "..", "src"))

from default import (  # noqa: E402
    MOLPORT_CHUNK_SIZE,
    MOLPORT_CONDENSED_SUBDIR,
    MOLPORT_ENDPOINT_CONFIG,
    MOLPORT_LAST_CHUNK_SIZE,
    MOLPORT_N_CHUNKS,
    MOLPORT_N_COMPOUNDS,
    MOLPORT_SMILES_IDS_FILE,
    RANDOM_SEED,
)

config_dir = os.path.join(repo_root, "config")
tmp_dir = os.path.join(repo_root, "tmp")
condensed_dir = os.path.join(tmp_dir, MOLPORT_CONDENSED_SUBDIR)
molport_dir = os.path.join(repo_root, "data", "raw", "molport")
output_dir = os.path.join(repo_root, "output", "25_molport_selection_tree")
os.makedirs(output_dir, exist_ok=True)

# Size of the ranked pool handed to the scaffold pick. Not a scientific cutoff: the pick walks the
# pool in rank order and stops once it has enough distinct scaffolds, so this only has to be large
# enough to contain that many. Raise it with --pool-size if a recipe runs out of scaffolds.
DEFAULT_POOL_SIZE = 10_000

# Compounds returned per recipe, after the scaffold pick.
DEFAULT_N_SELECT = 100

# Median pairwise Tanimoto at or above which a selection is called out as probably one chemical
# series. Only controls a printed warning — nothing is filtered or dropped on this basis.
ONE_SERIES_TANIMOTO = 0.40

# Breadth threshold for the ESKAPE recipe: an organism block "counts" for a compound when the
# compound sits in the top this-fraction of the library for that block. 0.01 = top 1%.
BREADTH_PERCENTILE = 0.99

# Catalogue alignment check. Not a quality threshold on the data: it only distinguishes "the ID
# mapping is right" from "the ID mapping is off". Measured agreement at the true offset is 80-98%
# depending on chunk (standardization strips salts and shifts tautomers, so a raw SMILES need not
# canonicalise to its standardized form), while a shifted offset lands near 0%. The floor is
# therefore loose and the ratio against a shifted control does the real work.
CATALOGUE_MATCH_MIN = 0.50
CATALOGUE_CONTROL_SHIFT = 7
CATALOGUE_CONTROL_RATIO = 5.0
CATALOGUE_SAMPLE_PER_PART = 200

# The three antibiotic-likeness diagnostics reported next to the library baseline in the summary.
# These are the REPORTING columns; the filter that acts on them is NOVELTY_PRESETS. These three
# columns summarise the three different
# ways the screen expresses it, and the summary carries each one for the selection next to the same
# figure for the whole library, so "is this recipe just rediscovering known antibiotics?" is
# answerable from the summary table instead of by eye. The first run made the question concrete:
# the top gramneg compounds were all fluoroquinolone analogues.
ABX_DIAGNOSTICS = {
    "abx_score": "eos11sm_v1__abx_score",
    "antibioticdb_neighbours_t05": "eos6ojg_v1__num_sim_0_5_all",
    "similar_to_known_ab": "eos2xeq_v2__is_sim_known_ab",
}

# Columns the antibiotic-novelty filter reads across the whole library.
NOVELTY_COLUMNS = [
    "eos11sm_v1__abx_score",
    "eos6ojg_v1__num_sim_0_5_all",
    "eos6ojg_v1__num_sim_0_3_all",
    "eos2xeq_v2__is_sim_known_ab",
    "eos2xeq_v2__fluoroquinolone_motif",
    "eos2xeq_v2__nitrofuran_motif",
    "eos2xeq_v2__betalactam_motif",
    "eos2xeq_v2__carbepenem_motif",
]

# Antibiotic-novelty presets. Every preset excludes compounds flagged `is_sim_known_ab`, compounds
# with any AntibioticDB neighbour within Tanimoto 0.5, and compounds bearing a beta-lactam,
# fluoroquinolone, nitrofuran or carbapenem motif; they differ only in the two settings below.
# `strong` is the level signed off by the user on 2026-12-05 and is the default. These are
# deliberately named rather than free numbers so a selection can say which rule produced it.
NOVELTY_PRESETS = {
    "moderate": dict(max_abx_score=0.50, require_no_t03_neighbour=False),
    "strong": dict(max_abx_score=0.25, require_no_t03_neighbour=True),
    "maximum": dict(max_abx_score=0.121, require_no_t03_neighbour=True),
}
DEFAULT_NOVELTY_PRESET = "strong"

# --- STEP 1: the pre-filter shared by every recipe ----------------------------------------
# One library-wide gate, applied before any recipe-specific scoring, on four axes. Signed off
# by the user on 2026-12-07 after being shown what each criterion costs; it keeps
# 1,202,677 of 5,322,799 compounds (22.59%), measured on that date.
#
# Each criterion is named and listed separately rather than collapsed into one expression, so
# the run log and the methods table can report what each one removes on its own and
# cumulatively. Overlap between the axes is large and is meant to be visible.
#
# Three decisions recorded at sign-off, because none is self-evident from the numbers:
#
#  1. The Tox21 count uses the TWELVE Tox21 assays proper (nr_*/sr_*), not the seven clinical
#     endpoints. hERG and DILI are deliberately NOT filtered: on this library their medians
#     are 0.62 and 0.92, so a 0.5 cut-off would remove 64% and 77% of compounds on model
#     calibration rather than on toxicity. If they are ever wanted, they belong as
#     within-library percentile ranks, not absolute cut-offs.
#  2. "ChemFH flags" are the seven mechanism probabilities at >= 0.5, not the ten
#     substructure alert-rule counts eos7ye0 also emits.
#  3. This axis supersedes the older --novelty presets and OMITS their four structural
#     motifs. 1,318 beta-lactam-motif compounds (0.11% of the pool) survive STEP 1 as a
#     result; fluoroquinolone, nitrofuran and carbapenem motifs are removed anyway by Brenk
#     and the class filter. Layer `--novelty strong` on top to exclude the beta-lactams too.
STEP1_MW_RANGE = (300, 600)
STEP1_MIN_QED = 0.4
STEP1_MAX_LOGP = 5.0
STEP1_MIN_NSPS = 12.0
STEP1_MAX_CHEMFH_FLAGS = 3
STEP1_MAX_HEPG2 = 0.2
STEP1_MAX_OTHER_CYTOTOX = 0.5
STEP1_MAX_TOX21_POSITIVE = 3
STEP1_TOX21_THRESHOLD = 0.5
STEP1_MAX_ABX_SCORE = 0.2

# The twelve Tox21 assays. Not the clinical endpoints — see note 1 above.
STEP1_TOX21 = [
    "nr_ar", "nr_ar_lbd", "nr_ahr", "nr_aromatase", "nr_er", "nr_er_lbd", "nr_ppar_gamma",
    "sr_are", "sr_atad5", "sr_hse", "sr_mmp", "sr_p53",
]
# The seven ChemFH mechanism probabilities. Not the alert-rule counts — see note 2 above.
STEP1_CHEMFH = [
    "colloidal_aggregator", "fluc_inhibitor", "blue_fluorescence", "green_fluorescence",
    "reactive", "promiscuous", "other_assay_interference",
]

# --- TRACK 2.1: Gram-negative entry gate ---------------------------------------------------
# STEP 2 splits into two tracks. Track 2.1 asks for Gram-negative whole-cell activity, and a
# compound enters through ANY of three independent doors — a UNION, not a cascade. Signed off
# by the user on 2026-12-07.
#
# Door 1, "gneprop": eos5nqn (Genentech GNEProp), BOTH endpoints at >= 0.2.
#   The model is calibrated: its mean over the whole library is 0.00434 (tolc) and 0.00235
#   (hts), implying base hit rates of 0.43% and 0.24%. Those land inside the 0.1-0.5% the
#   source screen reports, so the calibration assumption is checkable and checks out. 0.2 is
#   therefore ~46x (tolc) and ~85x (hts) the screen's own hit rate. NOTE: this multiple is
#   OUR justification, not a threshold taken from the paper — bioRxiv refused every automated
#   fetch, so the authors' own criterion was never read.
#
# Door 2, "collins": the two Collins-lab Chemprop models, EITHER at >= 0.5.
#   eos4e40 (Stokes 2020, halicin, E. coli at 50 uM) and eos3804 (Liu 2023, abaucin,
#   A. baumannii). The x-hit-rate logic does NOT transfer: their library means are 0.0274 and
#   0.0438, so matching 46x would need a probability above 1. 0.5 is ~18x and ~11x their own
#   screens' rates, and the top 0.034% / 0.013% of the STEP 1 pool.
#
# The union is justified by how little the doors agree. Inside the STEP 1 pool the Spearman
# correlation between eos5nqn tolc and the Collins models is 0.16 and 0.28, and at >= 0.4 the
# two doors share ZERO compounds. They are independent votes, not a stricter version of each
# other. Measured 2026-12-07: 318 through gneprop, 562 through collins, 880 in the union, 534
# distinct Murcko scaffolds, median pairwise Tanimoto 0.128 (lower, i.e. more diverse, than
# gneprop's 318 alone at 0.150).
#
# Not used as a cross-check: eos74km's gram_negative class probability correlates with none of
# these three (|rho| < 0.05). It is not measuring the same thing.
TRACK21_GNEPROP = {
    "eos5nqn_v2__tolc_activity": 0.2,
    "eos5nqn_v2__hts_activity": 0.2,
}
TRACK21_COLLINS = {
    "eos4e40_v1__inhibition_50um": 0.5,
    "eos3804_v1__abaumannii_inhibition_probability": 0.5,
}
# Door 3, "chembl": Ersilia's curated ChEMBL consensus models for five Gram-negatives, at
# >= 0.5 (a LazyQSAR rank: beats 90% of drug-like space; the hit boundary is 0.65) in AT
# LEAST 3 of the 5. Signed off
# 2026-12-07. Measured that day: 19,601 compounds in the STEP 1 pool, 19,471 of them new to
# the other two doors, taking Track 2.1 from 880 to 20,351.
#
# Two caveats recorded at sign-off:
#  - 0.5 is not equally strict per organism. Share of the STEP 1 pool at >= 0.5: E. coli 1.0%,
#    A. baumannii 2.6%, K. pneumoniae 5.4%, Enterobacter 6.2%, P. aeruginosa 7.3%. A 3-of-5
#    vote can be met by the three most permissive models alone.
#  - These scores are not calibrated like GNEProp (library means 0.17-0.22), so 0.5 is only
#    ~2.5x the mean: far weaker enrichment than the other two doors. The door is meant to be
#    narrowed afterwards with the EU-OpenScreen (eos3f8h) and CO-ADD (eos3dys) models, which
#    were never precalculated on MolPort and are run on the Track 2.1 pool only.
#
# The three doors are near-orthogonal: these scores correlate with eos5nqn tolc at -0.25 to
# -0.01 inside the STEP 1 pool.
TRACK21_CHEMBL = [
    "eos5eya_v1__consensus_score",  # E. coli
    "eos2e3s_v1__consensus_score",  # P. aeruginosa
    "eos6wb7_v1__consensus_score",  # K. pneumoniae
    "eos9bpi_v1__consensus_score",  # Enterobacter
    "eos21dr_v1__consensus_score",  # A. baumannii
]
TRACK21_CHEMBL_THRESHOLD = 0.5
TRACK21_CHEMBL_MIN_ORGANISMS = 3

# --- EU-OpenScreen (eos3f8h) and CO-ADD (eos3dys) predictions --------------------------------
# Read from the condensed table (step 24, `role = external` in config/molport_endpoints.csv):
# since 2026-12-08 both models are precalculated on all 5.3M compounds (cluster, eosvc
# data/raw/molport). Until then they were run locally on 24,567 track-pool compounds
# (tmp/euos_coadd/); on that overlap the two agree at Spearman 1.0 on all 29 columns and give
# identical hit calls at 0.65.
#
# Both report LazyQSAR (3.9.2) RANK scores anchored to a fixed reference library of drug-like
# molecules: 0.25 = reference p50, 0.50 = p90 ("beats 90% of drug-like space"), 0.65 = p99 —
# the models' own decision boundary for a hit — and 0.75 = p99.9. Checked in the lazyqsar
# source at v3.9.2 (lazyqsar/utils/ranking.py, TAIL_ANCHORS / DECISION_RANK).
#
# Caution: CO-ADD and EU-OpenScreen are this paper's VALIDATION sets (scripts 05 and 06).
# Selecting compounds with models trained on them is fine; using these selections to support
# a claim about model performance would be circular.
# Track 2.1 narrowing, signed off 2026-12-07:
#  - the chembl door must be CONFIRMED: at least one CO-ADD or EU-OS Gram-negative column is a
#    hit (>= 0.65). CO-ADD agrees with the ChEMBL consensus at Spearman 0.36-0.38 inside the
#    pool, EU-OS at 0.19. EU-OS rarely calls a hit (56 of 19,601; its training screens had
#    14-139 actives), so CO-ADD does most of the confirming. Unverified: if the curated ChEMBL
#    models were trained on CO-ADD data deposited in ChEMBL, part of the agreement is shared
#    training data rather than independent confirmation.
#  - EVERY door must pass CO-ADD toxicity. MOVED to step a (the screenable set) on 2026-12-08,
#    so it now applies to every branch and every recipe; the track gates no longer repeat it.
#    Cytotoxicity AND haemolysis < 0.50 (not in the top
#    10% of drug-like space). Removes ~7% of each door. New information: Spearman with STEP 1's
#    HepG2 model is 0.12 (cytotoxicity) and 0.01 (haemolysis), and haemolysis is checked
#    nowhere else.
#  Measured: Track 2.1 goes 20,351 -> 2,057 (chembl 1,339, collins 403, gneprop 291,
#  chembl+collins 24); Track 2.1b goes 625 -> 197.
#  Not applied, recorded: CO-ADD predicts the gneprop door weak against wild-type
#  Gram-negatives (median 0.117 vs 0.314 for chembl) and EFFLUX-DEPENDENT (tolC minus wild-type
#  +0.154 vs -0.147), independently corroborating the tolC-training caveat on eos5nqn.
TRACK21_CONFIRM = [
    "eos3dys_v3__ecoli_atcc25922_inhib_50", "eos3dys_v3__ecoli_atcc25922_mic_25",
    "eos3dys_v3__kpneumoniae_atcc700603_inhib_50", "eos3dys_v3__kpneumoniae_atcc700603_mic_25",
    "eos3dys_v3__abaumannii_atcc19606_inhib_50", "eos3dys_v3__abaumannii_atcc19606_mic_25",
    "eos3dys_v3__paeruginosa_atcc27853_inhib_50", "eos3dys_v3__paeruginosa_atcc27853_mic_25",
    "eos3dys_v3__paeruginosa_pao397_inhib_50", "eos3dys_v3__paeruginosa_pao397_mic_25",
    "eos3f8h_v3__ecoli", "eos3f8h_v3__kpneumoniae", "eos3f8h_v3__abaumannii", "eos3f8h_v3__paeruginosa",
]
TRACK21_CONFIRM_RANK = 0.65
TRACK21_CONFIRMED_DOORS = {"chembl"}
COADD_TOX = ["eos3dys_v3__cytotoxicity_ic50", "eos3dys_v3__hemolitic_activity"]
TRACK21_TOX_MAX_RANK = 0.50

# Recipes the Track 2.1 entry gate applies to. Every other recipe draws from STEP 1 directly.
TRACK21_RECIPES = {"track21_gramneg"}

# --- TRACK 2.2: Gram-positive entry gate ---------------------------------------------------
# The second STEP 2 track, also drawing from the STEP 1 survivors. Built door by door, like
# Track 2.1; doors are combined as a UNION. Two doors so far.
#
# Door 1, "collins": eos18ie (Wong et al. 2024 Nature, Collins lab), S. aureus growth
# inhibition, at >= 0.3. Signed off 2026-12-07.
#   Facts checked at the source, the authors' repository felixjwong/antibioticsai (Nature and
#   Europe PMC both refused the full text): the training screen has 512 actives in 39,312
#   compounds (1.30%, counted from their train.csv); "active" means >= 80% inhibition at
#   50 uM (Ersilia metadata); their README calls 0.409 "a high antibiotic prediction score"
#   for a worked example — an anchor, NOT a stated selection cutoff.
#   Calibration is weaker than GNEProp's: the MolPort mean is 0.0368, 2.8x the training hit
#   rate, so the model over-predicts here and "x hit rate" multiples are inflated by ~2.8x.
#   0.3 is ~23x the training rate on paper, ~8x the model's own MolPort mean, and the top
#   0.04% of the STEP 1 pool.
#   Measured 2026-12-07: 493 compounds in the STEP 1 pool, 359 Murcko scaffolds, median
#   pairwise Tanimoto 0.155; 201 of them are also in Track 2.1. Above 0.35 the set narrows
#   into series (Tanimoto 0.188 at 0.4, 41 compounds).
#   STEP 1 removes 1,272 of the 1,273 MolPort compounds this model scores >= 0.5, 91% of them
#   on the antibiotic axis: its confident calls are mostly known anti-staphylococcal chemistry.
#   STEP 1's toxicity axis already applies this paper's own counter-screen: eos42ez is the
#   Wong et al. HepG2 / skeletal muscle / IMR-90 cytotoxicity ensemble.
TRACK22_COLLINS = {
    "eos18ie_v1__saureus_inhibition_probability": 0.3,
}
# Door 2, "chembl": Ersilia's curated ChEMBL consensus models. S. aureus (eos8lcw) >= 0.5 is
# REQUIRED, plus at least one of E. faecium (eos81zy) / S. pneumoniae (eos5q52) >= 0.5.
# Signed off 2026-12-07. 0.5 is a LazyQSAR rank (drug-like p90), not the 0.65 hit boundary.
#   Anchored on S. aureus because it is the priority pathogen and the strictest,
#   best-supported of the three models (19 sub-models vs 9; 0.96% of the STEP 1 pool at
#   >= 0.5, vs E. faecium 1.74% and S. pneumoniae 6.74%). A plain "2 of 3" rule, the direct
#   analogue of Track 2.1's chembl door, would admit 12,486 — but 5,490 of those on
#   E. faecium + the permissive S. pneumoniae model alone, with S. aureus below 0.5.
#   Measured 2026-12-07: 6,996 compounds in the STEP 1 pool, 4,512 Murcko scaffolds, median
#   pairwise Tanimoto 0.148; nearly all new to the collins door; 3,068 (44%) also in
#   Track 2.1 — the ChEMBL consensus scores track general antibacterial activity
#   (S. aureus vs E. coli ChEMBL: Spearman 0.61). Track 2.2 becomes 7,451.
TRACK22_CHEMBL_REQUIRED = "eos8lcw_v1__consensus_score"  # S. aureus
TRACK22_CHEMBL_OTHERS = [
    "eos81zy_v1__consensus_score",  # E. faecium
    "eos5q52_v1__consensus_score",  # S. pneumoniae
]
TRACK22_CHEMBL_THRESHOLD = 0.5
TRACK22_CHEMBL_MIN_OTHERS = 1
# Narrowing with EU-OpenScreen (eos3f8h) and CO-ADD (eos3dys), the same scheme as Track 2.1:
# the chembl door must be CONFIRMED by at least one Gram-positive column, and every door must
# pass the CO-ADD toxicity filter (COADD_TOX, TRACK21_TOX_MAX_RANK). Signed off 2026-12-07.
#   The confirmation cutoff is 0.50 (beats 90% of drug-like space), NOT Track 2.1's 0.65:
#   these models rarely call a Gram-positive hit. Measured 2026-12-07 on the 2.2 chembl door,
#   share >= 0.50 / >= 0.65: CO-ADD MRSA inhibition 3.2% / 0.0%, CO-ADD MRSA MIC 24.2% / 1.2%,
#   EU-OS S. aureus 0.4% / 0.0%, EU-OS E. faecalis 1.3% / 0.0%. At 0.65 the chembl door keeps
#   41 compounds (Track 2.2 = 504); at 0.50 Track 2.2 = 1,737 (chembl 1,284, collins 463).
#   Tox pass rates: chembl door 85.2%, collins door 93.9%.
#   Caution: CO-ADD and EU-OS are this paper's validation sets (scripts 05, 06).
TRACK22_CONFIRM = [
    "eos3dys_v3__saureus_atcc43300_inhib_50",  # CO-ADD MRSA
    "eos3dys_v3__saureus_atcc43300_mic_25",
    "eos3f8h_v3__saureus",  # EU-OS
    "eos3f8h_v3__efaecalis",
]
TRACK22_CONFIRM_RANK = 0.50
TRACK22_CONFIRMED_DOORS = {"chembl"}
TRACK22_RECIPES = {"track22_grampos"}

# --- TRACK 2.1b: Gram-negative SELECTIVITY -------------------------------------------------
# Takes the Track 2.1 output and keeps only compounds NOT predicted active against
# Gram-positives: EVERY Gram-positive model must score below the library 75th percentile.
# Signed off 2026-12-07 (the user's choice of p75, over the p90 first proposed).
#   Percentiles are over the full 5.3M library (pandas rank(pct=True), ties averaged), the
#   same convention the recipe scoring uses. A percentile treats the four models on one scale,
#   so the permissive S. pneumoniae model (47% of the Track 2.1 pool at its own 0.5 cut) cannot
#   dominate, as it would under a raw-score cut. The library p75 values are low raw scores:
#   eos18ie 0.050, eos8lcw 0.280, eos81zy 0.319, eos5q52 0.337 — a survivor's predicted
#   Gram-positive activity is no higher than an ordinary MolPort compound's, on all four.
#   No single model decides: each removes 10-17k of the 20,351 alone, and is the SOLE reason
#   for removal in only 117-1,076 cases.
#   Measured 2026-12-07 on the 20,351-compound Track 2.1 pool (before the EU-OS / CO-ADD
#   narrowing of its chembl door): 625 kept, 411 Murcko scaffolds, median pairwise Tanimoto
#   0.128; by door chembl 440 / gneprop 115 (of 318) / collins 70 (of 562).
#   Caveat: "selective" here means "not predicted Gram-positive active" — weaker evidence than
#   a positive prediction. Treat it as enrichment, not proof.
TRACK21B_GRAMPOS = [
    "eos18ie_v1__saureus_inhibition_probability",  # S. aureus (Wong 2024)
    "eos8lcw_v1__consensus_score",  # S. aureus (ChEMBL)
    "eos81zy_v1__consensus_score",  # E. faecium (ChEMBL)
    "eos5q52_v1__consensus_score",  # S. pneumoniae (ChEMBL)
]
TRACK21B_MAX_PERCENTILE = 0.75
TRACK21B_RECIPES = {"track21b_gramneg_selective"}

# --- TRACK 2.2b: BROAD-SPECTRUM ------------------------------------------------------------
# Takes the narrowed Track 2.2 output (Gram-positive) and keeps only compounds that ALSO carry
# Gram-negative evidence that does NOT come from the ChEMBL consensus models. Signed off
# 2026-12-07 (chosen over a Gram-positive-selective 2.2b).
#   Gram-negative evidence, any of: the GNEProp door (TRACK21_GNEPROP, both endpoints), the
#   Collins door (TRACK21_COLLINS, either model), or a CO-ADD / EU-OS Gram-negative hit
#   (TRACK21_CONFIRM >= TRACK22B_GRAMNEG_RANK, the models' own decision boundary).
#   The ChEMBL Gram-negative models are excluded on purpose: they track general antibacterial
#   activity (S. aureus vs E. coli ChEMBL Spearman 0.61), so they would make most Gram-positive
#   compounds look broad-spectrum (664 extra compounds admitted by them alone).
#   Measured 2026-12-07: 250 kept, 202 Murcko scaffolds; evidence from CO-ADD / EU-OS 222,
#   collins 38, gneprop 1 (a compound can have several). Disjoint from Track 2.1b by design.
#   Most of the evidence is CO-ADD, so this set leans hardest on a validation set.
TRACK22B_GRAMNEG_RANK = 0.65
TRACK22B_RECIPES = {"track22b_broad"}

# === THE SELECTION TREE (2026-12-08) ========================================================
# Step by step, as signed off by the user on 2026-12-08. Counts measured that day on the condensed
# table rebuilt from the 2026-12-06 model snapshots.
#
# a  screenable — the STEP 1 physchem / alerts / toxicity rows (signed off 2026-12-07, constants
#    STEP1_* above), plus CO-ADD cytotoxicity AND haemolysis < 0.50 (moved here from Track 2.1 on
#    2026-12-08). The four antibiotic rows moved OUT, to step d: eos19mt's classes overlap
#    antimalarial chemotypes (quinolines, peroxides) and must not filter the malaria branch.
#    -> 1,557,947 (29.3%). The CO-ADD cutoff is TRACK21_TOX_MAX_RANK (0.50 = beats 90% of
#    drug-like space).
#
# b  malaria — at least MALARIA_MIN_DOORS of three doors, within a:
#      mmv    eos4rta, either single-point NF54 output (LDH or luminescence, 72 h) in the library
#             top MALARIA_TOP_FRACTION. Raw cut at 0.5%: LDH >= 0.604, lum >= 0.640. The two
#             IC50 outputs and the MAM model (eos80ch) are not used, by choice.
#      maip   eos4zfy maip_score in the library top MALARIA_TOP_FRACTION (raw >= 60.1). MAIP's
#             authors give no cutoff; their 2023 prospective screen took the top ~1% of 7.6M
#             MolPort compounds per method.
#      chembl eos4an7 consensus_score >= 0.5 (LazyQSAR rank: the drug-like p90; 2.94% of MolPort).
#    Agreement replaces the CO-ADD / EU-OS confirmation of the bacterial branch: there is no
#    independent malaria model precalculated on MolPort. -> 168 (131 scaffolds); routes
#    mmv+chembl 95, mmv+maip 38, maip+chembl 31, all three 4. Measured alternatives: top 1% -> 430,
#    top 0.1% -> 29. 57 compounds in a have no MAIP score and can enter only via the other two.
#
# c  Gram-negative — Track 2.1's three doors and chembl confirmation, unchanged (track21_entry);
#    its toxicity narrowing now lives in step a. -> 3,805.
#    The chembl door's 0.5 is a LazyQSAR rank (drug-like p90); the confirmation's 0.65 is
#    the p99, the documented hit boundary.
#
# d  novel — the four antibiotic rows of STEP 1 (signed off 2026-12-07) plus no beta-lactam motif
#    (eos2xeq betalactam_motif < 0.5, added 2026-12-08 to close the 1,318-compound gap the
#    2026-12-07 note records). Applied to c only. -> 1,953 (1,463 scaffolds).
#
# e  narrow spectrum — every Gram-positive model below the library p75 (TRACK21B_*, signed off
#    2026-12-07), AND no CO-ADD MRSA or EU-OS S. aureus / E. faecalis score >= NARROW_GRAMPOS_RANK
#    (2026-12-08; removes 20). -> 217 (153 scaffolds).
#
# f  broad spectrum — not in e, AND Gram-positive evidence built like c's doors (2026-12-08):
#      collins  eos18ie >= 0.3 (TRACK22_COLLINS)
#      chembl   ChEMBL Gram-positive consensus >= 0.5 in >= BROAD_CHEMBL_MIN of the three
#               (eos8lcw, eos81zy, eos5q52), confirmed by any TRACK22_CONFIRM >= 0.50
#    There is no Gram-positive equivalent of the GNEProp door. -> 109 (95 scaffolds).
#
# Each leaf keeps every compound and flags one per Murcko scaffold (scaffold_representative),
# the best by the leaf's ranking: b by the number of doors, then the mean library percentile of
# the three malaria scores (MMV as the higher of LDH and luminescence); e by the
# track21b_gramneg_selective recipe score; f by the eskape (breadth) recipe score.
MALARIA_MMV = [
    "eos4rta_v3__perc_nf54_ldh_72h_50_rank",
    "eos4rta_v3__perc_nf54_lum_72h_50_rank",
]
MALARIA_MAIP = "eos4zfy_v2__maip_score"
MALARIA_CHEMBL = "eos4an7_v1__consensus_score"
MALARIA_TOP_FRACTION = 0.005
MALARIA_CHEMBL_THRESHOLD = 0.5
MALARIA_MIN_DOORS = 2

NOVEL_BETALACTAM = "eos2xeq_v2__betalactam_motif"

NARROW_GRAMPOS_RANK = 0.50

BROAD_CHEMBL = [
    "eos8lcw_v1__consensus_score",  # S. aureus
    "eos81zy_v1__consensus_score",  # E. faecium
    "eos5q52_v1__consensus_score",  # S. pneumoniae
]
BROAD_CHEMBL_THRESHOLD = 0.5
BROAD_CHEMBL_MIN = 2

# Leaf -> (label, recipe whose score ranks it, or None for the malaria ranking).
TREE_LEAVES = {
    "molport_ab": ("malaria", None),
    "molport_acde": ("narrow spectrum (Gram-negative only)", "track21b_gramneg_selective"),
    "molport_acdf": ("broad spectrum (Gram-negative and Gram-positive)", "eskape"),
}

# Roles from config/molport_endpoints.csv always carried into a selection, whatever it scored.
CARRIED_ROLES = {"abx"}

# The declarative recipe definition written by tools/build_molport_recipe_blocks.py.
RECIPE_BLOCKS_CONFIG = "molport_recipe_blocks.csv"
RECIPE_STORIES_CONFIG = "molport_recipe_stories.csv"

MODE_LABELS = {
    "depth": "depth (mean organism percentile)",
    "breadth": "breadth (fraction of organisms above the 99% percentile)",
    "orthogonal": "orthogonal (curated AND experimental must agree, per organism)",
    "selective": "selective (best organism minus the mean of the others)",
}


def column_key(row):
    """Return the condensed-table column name for a config row."""
    return f"{row.model_id}_{row.version}__{row.column_name}"


def load_config():
    """Read config/molport_endpoints.csv.

    Returns
    -------
    pandas.DataFrame
        The endpoint spec with an added `column_key` matching the condensed table's columns.

    Raises
    ------
    SystemExit
        If the config is absent.
    """
    path = os.path.join(config_dir, MOLPORT_ENDPOINT_CONFIG)
    if not os.path.exists(path):
        sys.exit(f"{path} not found — run tools/build_molport_endpoint_config.py first.")
    cfg = pd.read_csv(path)
    cfg["column_key"] = [column_key(r) for r in cfg.itertuples()]
    return cfg


def load_recipe_blocks():
    """Read the declarative recipe definition and attach condensed-table column keys.

    Raises
    ------
    SystemExit
        If the config is absent.
    """
    path = os.path.join(config_dir, RECIPE_BLOCKS_CONFIG)
    if not os.path.exists(path):
        sys.exit(
            f"{path} not found - generate it first with:\n"
            f"  python tools/build_molport_recipe_blocks.py"
        )
    blocks = pd.read_csv(path).fillna({"organism": "", "evidence": "na", "organism_class": ""})
    blocks["column_key"] = [column_key(r) for r in blocks.itertuples()]
    return blocks


def recipe_columns(cfg, recipe, scored_only=True):
    """Select the config rows belonging to one recipe.

    Parameters
    ----------
    cfg : pandas.DataFrame
        The endpoint spec from load_config.
    recipe : str
        Recipe name, e.g. "gramneg".
    scored_only : bool
        Keep only rows flagged `scored == Yes`.

    Returns
    -------
    pandas.DataFrame
        The matching config rows.
    """
    belongs = cfg["recipe"].apply(lambda s: recipe in str(s).split("|") or str(s) == "all")
    sub = cfg[belongs]
    if scored_only:
        sub = sub[sub["scored"] == "Yes"]
    return sub


def part_chunk(path):
    """Return the chunk index encoded in a part's filename."""
    return int(os.path.basename(path).split("_")[1].split(".")[0])


def expected_raw_rows(chunk):
    """Rows the RAW library holds for a chunk. Uniform except the last."""
    return MOLPORT_LAST_CHUNK_SIZE if chunk == MOLPORT_N_CHUNKS - 1 else MOLPORT_CHUNK_SIZE


def survey_parts(parts):
    """Count rows per staged chunk and flag those where standardization dropped molecules.

    The catalogue follows RAW library order, in which every chunk is exactly MOLPORT_CHUNK_SIZE
    rows (except the last), so a compound's catalogue position is `chunk * MOLPORT_CHUNK_SIZE +
    row` — but only while the standardized chunk the models consumed still has one row per raw row.
    Where standardization dropped molecules (22 chunks, e.g. chunk 12 loses 2), every row after
    the first drop shifts by an unknown amount and no catalogue position can be trusted.

    Row counts come from each part's parquet footer, so nothing is read from disk twice.

    Parameters
    ----------
    parts : list of str
        Parquet part paths.

    Returns
    -------
    tuple of (dict, set, int)
        {chunk: row count}, the set of chunks safe for ID assignment, and the total row count.
    """

    counts = {part_chunk(p): pq.ParquetFile(p).metadata.num_rows for p in parts}
    clean = {c for c, n in counts.items() if n == expected_raw_rows(c)}
    return counts, clean, sum(counts.values())


def list_parts():
    """Return the condensed parquet parts, sorted by chunk index.

    Raises
    ------
    SystemExit
        If step 24 has not produced any parts.
    """
    if not os.path.isdir(condensed_dir):
        sys.exit(f"{condensed_dir} not found — run scripts/24_molport_condense.py first.")
    parts = sorted(f for f in os.listdir(condensed_dir) if f.endswith(".parquet"))
    if not parts:
        sys.exit(f"No parquet parts in {condensed_dir} — run scripts/24_molport_condense.py first.")
    return [os.path.join(condensed_dir, f) for f in parts]


def read_columns(parts, columns):
    """Read a column subset across every part into one frame.

    Parameters
    ----------
    parts : list of str
        Parquet part paths.
    columns : list of str
        Columns to read, in addition to the `chunk`/`row` index columns.

    Returns
    -------
    pandas.DataFrame
        Concatenated frame with a fresh RangeIndex.
    """
    wanted = ["chunk", "row"] + [c for c in columns if c not in ("chunk", "row")]
    frames = [pd.read_parquet(p, columns=wanted) for p in parts]
    return pd.concat(frames, ignore_index=True)


def read_rows_for_pool(parts, columns, pool):
    """Read a column subset for the pool's rows only, one part at a time.

    Reading these columns across the whole library would mean holding 5.3M rows x ~460 columns in
    memory (~10 GB) purely to throw all but the pool away. Each part is instead read, subset to the
    rows that part contributes, and released.

    Parameters
    ----------
    parts : list of str
        Parquet part paths.
    columns : list of str
        Columns to read, besides `chunk` and `row`.
    pool : pandas.DataFrame
        The ranked pool, carrying `chunk` and `row`.

    Returns
    -------
    pandas.DataFrame
        One row per pool compound, indexed by (chunk, row).
    """
    wanted = ["chunk", "row"] + [c for c in columns if c not in ("chunk", "row")]
    needed = pool.groupby("chunk")["row"].apply(set).to_dict()

    frames = []
    for path in parts:
        chunk = int(os.path.basename(path).split("_")[1].split(".")[0])
        if chunk not in needed:
            continue
        df = pd.read_parquet(path, columns=wanted)
        frames.append(df[df["row"].isin(needed[chunk])])
    return pd.concat(frames, ignore_index=True).set_index(["chunk", "row"])


def percentile_ranks(df, spec):
    """Convert each scored endpoint to a percentile rank in its desirable direction.

    Parameters
    ----------
    df : pandas.DataFrame
        Frame holding the endpoint columns.
    spec : pandas.DataFrame
        Config rows for the endpoints to rank, carrying `column_key` and `direction`.

    Returns
    -------
    pandas.DataFrame
        One column per endpoint, values in [0, 1] where 1 is always the desirable end.
    """
    out = {}
    for row in spec.itertuples():
        series = df[row.column_key]
        ranks = series.rank(pct=True, method="average", na_option="keep")
        out[row.column_key] = 1.0 - ranks if row.direction == "lower" else ranks
    return pd.DataFrame(out, index=df.index)


def organism_scores(ranks, spec):
    """Reduce percentile ranks to ONE value per organism.

    Two reductions happen here, in this order, and both matter:

    1. columns -> model. A model that emits nine columns (a consensus plus its per-assay
       sub-scores) must not outvote one that emits a single probability, so each model is first
       reduced to the mean of its own columns.
    2. models -> organism. An organism with both a curated and an experimental model must not
       outweigh one with a single model, so each organism is reduced to the mean of its models.

    Without this, a recipe's ranking would be driven by how many assays happened to be curated for
    each organism rather than by activity.

    Parameters
    ----------
    ranks : pandas.DataFrame
        Percentile ranks from percentile_ranks.
    spec : pandas.DataFrame
        Config rows carrying `column_key`, `model_id` and `organism`.

    Returns
    -------
    pandas.DataFrame
        One column per organism.
    """
    per_model = {}
    for (organism, model), grp in spec.groupby(["organism", "model_id"], sort=False):
        per_model.setdefault(organism, []).append(ranks[list(grp["column_key"])].mean(axis=1))
    return pd.DataFrame(
        {org: pd.concat(cols, axis=1).mean(axis=1) for org, cols in per_model.items()},
        index=ranks.index,
    )


def block_value(ranks, spec):
    """Reduce one block's percentile ranks to a single series, one vote per model."""
    per_model = [
        ranks[list(grp["column_key"])].mean(axis=1)
        for _, grp in spec.groupby("model_id", sort=False)
    ]
    return pd.concat(per_model, axis=1).mean(axis=1)


def score_depth(ranks, spec):
    """Depth: mean organism score, for named organisms, else one vote per model.

    Rows with no organism (the eos74km class priors) join as a single extra vote so that a
    four-column class prior cannot outweigh a whole organism.
    """
    named = spec[spec["organism"].astype(str) != ""]
    unnamed = spec[spec["organism"].astype(str) == ""]
    parts = []
    if not named.empty:
        parts.append(organism_scores(ranks, named).mean(axis=1))
    if not unnamed.empty:
        parts.append(block_value(ranks, unnamed))
    return pd.concat(parts, axis=1).mean(axis=1)


def score_breadth(ranks, spec, threshold):
    """Breadth: the fraction of distinct ORGANISMS a compound ranks highly in.

    Counting organisms rather than columns or models is what makes this a spectrum measure: an
    organism backed by two models still counts once.

    Returns
    -------
    pandas.Series
        Fraction of organisms passed, in [0, 1]. Ties are broken by the mean organism score,
        scaled small enough never to reorder the counts themselves.
    """
    named = spec[spec["organism"].astype(str) != ""]
    orgs = organism_scores(ranks, named)
    counts = (orgs >= threshold).sum(axis=1) / orgs.shape[1]
    return counts + orgs.mean(axis=1) * 1e-6


def score_orthogonal(ranks, spec):
    """Orthogonal evidence: per organism take the WEAKER of two independent evidence types.

    For each organism the curated (ChEMBL/PubChem consensus) and experimental (laboratory
    whole-cell screen) models are reduced separately, then combined with `min`. Taking the minimum
    is the whole point: a compound scores only where BOTH lines of evidence agree, so a single
    over-confident model cannot carry it. Organisms are then combined with `max`, i.e. strong
    agreed evidence for at least one organism.

    Organisms that lack one of the two evidence types contribute nothing and are skipped, with the
    count returned so the caller can report how many pairs actually backed the score.

    Returns
    -------
    tuple of (pandas.Series, list of str)
        The score, and the organisms that had a usable evidence pair.
    """
    agreed = {}
    for organism, grp in spec.groupby("organism", sort=False):
        if not organism:
            continue
        sides = {}
        for evidence in ("curated", "experimental"):
            side = grp[grp["evidence"] == evidence]
            if not side.empty:
                sides[evidence] = block_value(ranks, side)
        if len(sides) == 2:
            agreed[organism] = pd.concat(sides.values(), axis=1).min(axis=1)
    if not agreed:
        raise RuntimeError(
            "orthogonal scoring needs at least one organism with BOTH a curated and an "
            "experimental model, and this recipe has none."
        )
    frame = pd.DataFrame(agreed, index=ranks.index)
    return frame.max(axis=1), sorted(agreed)


def score_selective(ranks, spec):
    """Selectivity: strong against ONE organism and weak against the rest.

    The score is `best - mean(others)`, rescaled to [0, 1]. Organisms carrying `direction == lower`
    in the config (the cross-kingdom counter-set of `bacteria_specific`) are never eligible to be
    the winner; they only ever count against a compound, which is what makes that recipe ask for a
    bacteria-specific target rather than a general poison.

    Returns
    -------
    tuple of (pandas.Series, pandas.Series)
        The score, and the name of the organism each compound is selective FOR.
    """
    up = spec[spec["direction"] == "higher"]
    down = spec[spec["direction"] == "lower"]

    orgs = organism_scores(ranks, up[up["organism"].astype(str) != ""])
    if orgs.shape[1] < 2:
        raise RuntimeError("selective scoring needs at least two organisms scored upward.")

    # A handful of compounds (2 in 5.3M, in chunk 528) have NaN from every organism model, and
    # idxmax raises on an all-NaN row. They keep a NaN score, which sorts them out of the pool, and
    # a blank winner — never a guessed one.
    usable = orgs.notna().any(axis=1)
    best = orgs.max(axis=1)
    winner = pd.Series("", index=orgs.index, dtype=object)
    winner.loc[usable] = orgs.loc[usable].idxmax(axis=1)
    # mean of the non-winning organisms: (sum - best) / (n - 1)
    others = (orgs.sum(axis=1) - best) / (orgs.shape[1] - 1)

    penalty = 0.0
    down_named = down[down["organism"].astype(str) != ""]
    if not down_named.empty:
        # `ranks` already flipped these to "1 = desirably inactive", so a high value is good and
        # enters the score positively.
        penalty = organism_scores(ranks, down_named).mean(axis=1)

    margin = (best - others + 1.0) / 2.0  # (-1, 1) -> (0, 1)
    if isinstance(penalty, float):
        return margin, winner
    return (margin + penalty) / 2.0, winner


def murcko_scaffolds(smiles):
    """Compute Bemis-Murcko scaffolds for a list of SMILES.

    Done here rather than read from eos4k4f: that model was run on the raw library and so is not
    string-comparable with the standardized inputs used everywhere else (see
    tools/build_molport_endpoint_config.py). Computing on the ranked pool costs seconds.

    Parameters
    ----------
    smiles : iterable of str
        Input SMILES.

    Returns
    -------
    list of str
        Canonical scaffold SMILES; the empty string where parsing fails or the molecule is acyclic.
    """
    from rdkit import Chem, RDLogger
    from rdkit.Chem.Scaffolds import MurckoScaffold

    RDLogger.DisableLog("rdApp.*")
    out = []
    for smi in smiles:
        try:
            mol = Chem.MolFromSmiles(smi)
            if mol is None:
                out.append("")
                continue
            out.append(Chem.MolToSmiles(MurckoScaffold.GetScaffoldForMol(mol)))
        except Exception:
            out.append("")
    return out


def internal_similarity(smiles):
    """Median pairwise Tanimoto within a selection (Morgan r2, 2048 bits).

    A direct measure of "is this one chemical series?", which the scaffold count does not answer:
    the first `gramneg` run returned 20 distinct Murcko scaffolds that were all fluoroquinolones.
    Reported, never thresholded. A diverse pick sits low (~0.1-0.2); one series sits high.

    Parameters
    ----------
    smiles : iterable of str
        The selection's SMILES.

    Returns
    -------
    float or None
        Median pairwise Tanimoto, or None if fewer than two molecules parse.
    """
    from rdkit import Chem, DataStructs, RDLogger
    from rdkit.Chem import rdFingerprintGenerator

    RDLogger.DisableLog("rdApp.*")
    gen = rdFingerprintGenerator.GetMorganGenerator(radius=2, fpSize=2048)
    fps = []
    for smi in smiles:
        mol = Chem.MolFromSmiles(str(smi))
        if mol is not None:
            fps.append(gen.GetFingerprint(mol))
    if len(fps) < 2:
        return None

    sims = []
    for i in range(1, len(fps)):
        sims.extend(DataStructs.BulkTanimotoSimilarity(fps[i], fps[:i]))
    return float(pd.Series(sims).median())


def scaffold_pick(pool, n_select):
    """Take the best-ranked compound of each distinct Murcko scaffold, in rank order.

    Acyclic compounds (empty scaffold) are each treated as their own scaffold rather than collapsed
    into one group, which would silently discard all but one of them.

    Parameters
    ----------
    pool : pandas.DataFrame
        Rank-ordered pool carrying `murcko_scaffold`.
    n_select : int
        How many compounds to return.

    Returns
    -------
    pandas.DataFrame
        Up to n_select rows, still in rank order.
    """
    seen = set()
    keep = []
    for idx, scaffold in zip(pool.index, pool["murcko_scaffold"]):
        marker = scaffold if scaffold else f"__acyclic_{idx}"
        if marker in seen:
            continue
        seen.add(marker)
        keep.append(idx)
        if len(keep) >= n_select:
            break
    return pool.loc[keep]


def load_catalogue(total_rows):
    """Load the MolPort SMILES -> catalogue ID map and check it lines up with the library.

    Parameters
    ----------
    total_rows : int
        Rows covered by the staged condensed parts.

    Returns
    -------
    pandas.DataFrame or None
        `smiles` and `collection_id` in RAW library row order, or None when the file is absent.
    """
    path = os.path.join(molport_dir, MOLPORT_SMILES_IDS_FILE)
    if not os.path.exists(path):
        print(
            f"  NOTE: {path} not found — selections will have no MolPort catalogue IDs.\n"
            f"        Get it from this repo's eosvc: eosvc download --path data/raw/molport"
        )
        return None
    cat = pd.read_csv(path, usecols=["smiles", "collection_id"])
    print(f"  catalogue: {len(cat):,} MolPort IDs")
    if len(cat) != MOLPORT_N_COMPOUNDS:
        sys.exit(
            f"Catalogue holds {len(cat):,} rows, expected {MOLPORT_N_COMPOUNDS:,}. The raw library "
            f"is not the one these constants describe, so catalogue positions cannot be trusted."
        )
    if total_rows > len(cat):
        sys.exit(
            f"Staged parts cover {total_rows:,} rows but the catalogue holds {len(cat):,}."
        )
    return cat


def verify_catalogue_alignment(parts, clean, catalogue, n_sample, seed):
    """Check that the computed global offsets really index the catalogue correctly.

    The catalogue holds the RAW library SMILES while the condensed table holds the STANDARDIZED
    ones, so the two strings differ for most molecules and cannot be compared directly. Running the
    raw SMILES through rdkit's canonicaliser reproduces the standardized form for most but not all
    compounds — standardization also strips salts and adjusts tautomers — and the agreement falls
    with chunk index as the library's molecules get larger (98% at chunk 0, ~80% at chunk 40).

    An absolute floor would therefore be unreliable. The test is RELATIVE instead: the same sample
    is scored at the true offset and at a deliberately shifted one. Correct alignment beats a
    shifted one overwhelmingly, so the comparison stays valid wherever the baseline agreement sits.

    Parameters
    ----------
    parts : list of str
        Parquet part paths.
    clean : set of int
        Chunks whose standardized row count matches the raw library's.
    catalogue : pandas.DataFrame
        The staged catalogue.
    n_sample : int
        Rows to sample per sampled part.
    seed : int
        Seed for the sample.

    Raises
    ------
    SystemExit
        If the true offset does not clearly beat the shifted control.
    """
    from rdkit import Chem, RDLogger

    RDLogger.DisableLog("rdApp.*")

    usable = [p for p in parts if part_chunk(p) in clean]
    # Sample across the whole range, including the far end, where a bad offset shows up worst.
    sampled = usable if len(usable) <= 6 else [
        usable[i] for i in (0, 1, len(usable) // 2, -3, -2, -1)
    ]

    shifts = (0, CATALOGUE_CONTROL_SHIFT)
    hits = dict.fromkeys(shifts, 0)
    compared = dict.fromkeys(shifts, 0)

    for path in sampled:
        base = part_chunk(path) * MOLPORT_CHUNK_SIZE
        df = pd.read_parquet(path, columns=["row", "input"])
        rows = df.sample(min(n_sample, len(df)), random_state=seed)
        for row, standardized in zip(rows["row"], rows["input"]):
            for shift in shifts:
                pos = base + int(row) + shift
                if not 0 <= pos < len(catalogue):
                    continue
                mol = Chem.MolFromSmiles(str(catalogue["smiles"].iloc[pos]))
                if mol is None:
                    continue
                compared[shift] += 1
                if Chem.MolToSmiles(mol) == standardized:
                    hits[shift] += 1

    if compared[0] == 0:
        sys.exit("Could not parse any catalogue SMILES — cannot verify the catalogue alignment.")

    true_rate = hits[0] / compared[0]
    control_rate = hits[CATALOGUE_CONTROL_SHIFT] / max(compared[CATALOGUE_CONTROL_SHIFT], 1)
    print(
        f"  catalogue alignment: {true_rate:.1%} at the true offset vs "
        f"{control_rate:.1%} at a {CATALOGUE_CONTROL_SHIFT:+d}-row control"
    )
    if true_rate < CATALOGUE_MATCH_MIN or true_rate < control_rate * CATALOGUE_CONTROL_RATIO:
        sys.exit(
            f"Catalogue alignment check FAILED ({true_rate:.1%} true vs {control_rate:.1%} "
            f"control). MolPort IDs would be wrong; not writing any selection."
        )


def abx_library_medians(parts):
    """Median of each antibiotic-likeness diagnostic over the whole staged library.

    Three narrow columns, so this is a cheap pass that gives the per-recipe medians something to be
    compared against.

    Returns
    -------
    dict
        {diagnostic name: median}, empty if the columns are not staged.
    """

    schema = set(pq.ParquetFile(parts[0]).schema.names)
    available = [(n, c) for n, c in ABX_DIAGNOSTICS.items() if c in schema]
    if not available:
        return {}

    df = read_columns(parts, [c for _, c in available])
    return {name: round(float(df[column].median()), 4) for name, column in available}


def library_criteria(parts):
    """Build every named library-wide criterion of steps a and d, in the order signed off.

    The columns are read once. Steps a and d, and the legacy STEP 1, are then cascades over
    subsets of this list (see `cascade`), so each criterion is defined in exactly one place.

    Axes: `physchem`, `alerts` and `toxicity` make step a (the screenable set). `antibiotic` is
    the four rows of the 2026-12-07 STEP 1; with `antibiotic_motif` (beta-lactam, 2026-12-08)
    they make step d. The legacy STEP 1 used by the older recipes is every axis but
    `antibiotic_motif`.

    Parameters
    ----------
    parts : list of str
        Parquet part paths.

    Returns
    -------
    list of (str, str, pandas.Series)
        (axis, criterion name, boolean keep-mask aligned to read_columns' row order).

    Raises
    ------
    SystemExit
        If a column is absent from the condensed table.
    """
    available = set(pq.ParquetFile(parts[0]).schema.names)
    classes = sorted(c for c in available if c.startswith("eos19mt_v3__"))
    fixed = (
        [f"eos7m30_v1__{c}" for c in ["molecular_weight", "qed", "logp"] + STEP1_TOX21]
        + [f"eos7ye0_v3__{c}" for c in STEP1_CHEMFH]
        + ["eos12x7_v1__nsps_score",
           "eos42ez_v1__cytotoxicity_hepg2", "eos42ez_v1__cytotoxicity_hskmc",
           "eos42ez_v1__cytotoxicity_imr90",
           "eos2xeq_v2__has_pains", "eos2xeq_v2__has_brenk",
           "eos2xeq_v2__is_sim_known_ab", "eos6ojg_v1__num_sim_0_3_all",
           "eos11sm_v1__abx_score", NOVEL_BETALACTAM]
        + COADD_TOX
    )
    missing = [c for c in fixed if c not in available]
    if missing:
        sys.exit(
            f"Steps a and d need columns absent from the condensed table: {missing}. "
            f"Re-run scripts/24_molport_condense.py with those models staged."
        )
    if not classes:
        sys.exit(
            "Step d needs the eos19mt antibiotic-class columns, which are absent from the "
            "condensed table. Re-run scripts/24_molport_condense.py with eos19mt staged."
        )

    df = read_columns(parts, fixed + classes)

    def admet(name):
        return df[f"eos7m30_v1__{name}"]

    n_tox21 = (df[[f"eos7m30_v1__{c}" for c in STEP1_TOX21]]
               > STEP1_TOX21_THRESHOLD).sum(axis=1)
    # NaN ChemFH (205 compounds) counts as zero flags; every other NaN fails its comparison.
    n_chemfh = (df[[f"eos7ye0_v3__{c}" for c in STEP1_CHEMFH]] >= 0.5).sum(axis=1)
    lo, hi = STEP1_MW_RANGE
    tox = TRACK21_TOX_MAX_RANK

    return [
        ("physchem", f"MW between {lo} and {hi}",
         admet("molecular_weight").between(lo, hi)),
        ("physchem", f"QED > {STEP1_MIN_QED}", admet("qed") > STEP1_MIN_QED),
        ("physchem", f"logP <= {STEP1_MAX_LOGP}", admet("logp") <= STEP1_MAX_LOGP),
        ("physchem", f"nsps_score > {STEP1_MIN_NSPS}",
         df["eos12x7_v1__nsps_score"] > STEP1_MIN_NSPS),
        ("alerts", "no PAINS alert", df["eos2xeq_v2__has_pains"] < 0.5),
        ("alerts", "no Brenk alert", df["eos2xeq_v2__has_brenk"] < 0.5),
        ("alerts", f"at most {STEP1_MAX_CHEMFH_FLAGS} of 7 ChemFH flags",
         n_chemfh <= STEP1_MAX_CHEMFH_FLAGS),
        ("toxicity", f"HepG2 cytotoxicity <= {STEP1_MAX_HEPG2}",
         df["eos42ez_v1__cytotoxicity_hepg2"] <= STEP1_MAX_HEPG2),
        ("toxicity", f"skeletal muscle and lung fibroblast <= {STEP1_MAX_OTHER_CYTOTOX}",
         (df["eos42ez_v1__cytotoxicity_hskmc"] <= STEP1_MAX_OTHER_CYTOTOX)
         & (df["eos42ez_v1__cytotoxicity_imr90"] <= STEP1_MAX_OTHER_CYTOTOX)),
        ("toxicity",
         f"at most {STEP1_MAX_TOX21_POSITIVE} of 12 Tox21 > {STEP1_TOX21_THRESHOLD}",
         n_tox21 <= STEP1_MAX_TOX21_POSITIVE),
        ("toxicity", f"CO-ADD cytotoxicity < {tox} (eos3dys)", df[COADD_TOX[0]] < tox),
        ("toxicity", f"CO-ADD haemolysis < {tox} (eos3dys)", df[COADD_TOX[1]] < tox),
        ("antibiotic", "no antibiotic class fires (eos19mt)",
         df[classes].max(axis=1) < 0.5),
        ("antibiotic", "not similar to known antibiotics (eos2xeq)",
         df["eos2xeq_v2__is_sim_known_ab"] < 0.5),
        ("antibiotic", "no AntibioticDB neighbour at Tanimoto >= 0.3",
         df["eos6ojg_v1__num_sim_0_3_all"] == 0),
        ("antibiotic", f"abx_score <= {STEP1_MAX_ABX_SCORE}",
         df["eos11sm_v1__abx_score"] <= STEP1_MAX_ABX_SCORE),
        ("antibiotic_motif", "no beta-lactam motif (eos2xeq)", df[NOVEL_BETALACTAM] < 0.5),
    ]


def cascade(criteria, axes, within=None, label="survivors"):
    """Apply the criteria on the given axes in order, recording what each removes.

    Parameters
    ----------
    criteria : list of (str, str, pandas.Series)
        From library_criteria.
    axes : set of str
        Axes to apply; the others are skipped.
    within : pandas.Series, optional
        Starting mask (the dataset this step narrows). All compounds when omitted.
    label : str
        Name of the closing record row.

    Returns
    -------
    tuple of (pandas.Series, list of dict)
        The final mask, and one record per criterion: what it removes on its own within the
        starting set, what it removes at its place in the order, and what remains.
    """
    start = pd.Series(True, index=criteria[0][2].index) if within is None else within
    mask = start.copy()
    record = []
    for axis, name, keep in criteria:
        if axis not in axes:
            continue
        before = int(mask.sum())
        mask &= keep
        after = int(mask.sum())
        record.append({
            "axis": axis,
            "criterion": name,
            "removes_alone": int((start & ~keep).sum()),
            "removes_here": before - after,
            "remaining": after,
        })
    record.append({
        "axis": "", "criterion": label, "removes_alone": pd.NA,
        "removes_here": int(start.sum()) - int(mask.sum()), "remaining": int(mask.sum()),
    })
    return mask, record


SCREENABLE_AXES = {"physchem", "alerts", "toxicity"}
LEGACY_STEP1_AXES = SCREENABLE_AXES | {"antibiotic"}
NOVEL_AXES = {"antibiotic", "antibiotic_motif"}


def load_external(parts, columns):
    """Read EU-OpenScreen / CO-ADD prediction columns from the condensed table.

    Parameters
    ----------
    parts : list of str
        Parquet part paths.
    columns : list of str
        eos3dys_v3__ / eos3f8h_v3__ columns.

    Returns
    -------
    pandas.DataFrame
        The columns, in read_columns row order.

    Raises
    ------
    SystemExit
        If a column is absent (step 24 run without the `external` rows of the endpoint config).
    """
    available = set(pq.ParquetFile(parts[0]).schema.names)
    missing = [c for c in columns if c not in available]
    if missing:
        sys.exit(
            f"EU-OS / CO-ADD columns absent from the condensed table: {missing}. Re-run "
            f"scripts/24_molport_condense.py with the eos3dys / eos3f8h rows of "
            f"config/{MOLPORT_ENDPOINT_CONFIG} staged."
        )
    return read_columns(parts, columns).drop(columns=["chunk", "row"])


def track21_entry(parts):
    """Build the Track 2.1 Gram-negative entry gate: a UNION of three independent doors.

    A compound enters if GNEProp calls it active on BOTH its endpoints, if EITHER Collins-lab
    model calls it active, or if at least TRACK21_CHEMBL_MIN_ORGANISMS of the five ChEMBL
    consensus models do. The doors are nearly orthogonal (see the TRACK21_* constants above), so
    these are independent votes rather than a stricter single criterion.

    The union is then NARROWED with the EU-OpenScreen / CO-ADD models: the chembl door must be
    confirmed by a Gram-negative hit (TRACK21_CONFIRM). CO-ADD toxicity, once applied here, is
    part of step a since 2026-12-08.

    The gate is an ELIGIBILITY filter only. Like STEP 1 it is applied after scoring, so it never
    changes a compound's rank — only whether it can be picked.

    Parameters
    ----------
    parts : list of str
        Parquet part paths.

    Returns
    -------
    tuple of (pandas.Series, pandas.Series, list of dict, pandas.Series)
        The boolean entry mask; a per-row route label listing every door that admitted the
        compound joined by "+" (e.g. "chembl+collins"; "" if none); a record of what each door
        and narrowing step admits; and a mask of compounds the narrowing needed EU-OS / CO-ADD
        predictions for but found none, which the caller checks against STEP 1.
    """
    columns = list(TRACK21_GNEPROP) + list(TRACK21_COLLINS) + TRACK21_CHEMBL
    available = set(pq.ParquetFile(parts[0]).schema.names)
    missing = [c for c in columns if c not in available]
    if missing:
        sys.exit(
            f"Track 2.1 needs columns absent from the condensed table: {missing}. "
            f"Re-run scripts/24_molport_condense.py with those models staged."
        )

    df = read_columns(parts, columns)
    # Door 1 needs BOTH GNEProp endpoints; door 2 needs EITHER Collins model.
    gneprop = pd.Series(True, index=df.index)
    for col, threshold in TRACK21_GNEPROP.items():
        gneprop &= df[col] >= threshold
    collins = pd.Series(False, index=df.index)
    for col, threshold in TRACK21_COLLINS.items():
        collins |= df[col] >= threshold

    # Door 3 needs at least N of the five ChEMBL organisms at the threshold.
    n_chembl = (df[TRACK21_CHEMBL] >= TRACK21_CHEMBL_THRESHOLD).sum(axis=1)
    chembl = n_chembl >= TRACK21_CHEMBL_MIN_ORGANISMS
    union = gneprop | collins | chembl

    # Narrowing with EU-OS / CO-ADD. NaN (no prediction) does not confirm, and is reported
    # through `uncovered` rather than silently dropped.
    ext = load_external(parts, TRACK21_CONFIRM)
    confirmed = (ext[TRACK21_CONFIRM] >= TRACK21_CONFIRM_RANK).any(axis=1)
    uncovered = union & ext[TRACK21_CONFIRM].isna().any(axis=1)

    doors = {"chembl": chembl, "collins": collins, "gneprop": gneprop}
    narrowed = {n: (d & confirmed if n in TRACK21_CONFIRMED_DOORS else d)
                for n, d in doors.items()}
    mask = narrowed["chembl"] | narrowed["collins"] | narrowed["gneprop"]
    route = pd.Series("", index=df.index, dtype=object)
    for name, door in narrowed.items():
        sep = route.where(route == "", route + "+")
        route = route.where(~door, sep + name)

    record = []
    for col, threshold in TRACK21_GNEPROP.items():
        record.append({"door": "gneprop", "criterion": f"{col} >= {threshold}",
                       "admits_library": int((df[col] >= threshold).sum())})
    record.append({"door": "gneprop", "criterion": "BOTH GNEProp endpoints",
                   "admits_library": int(gneprop.sum())})
    for col, threshold in TRACK21_COLLINS.items():
        record.append({"door": "collins", "criterion": f"{col} >= {threshold}",
                       "admits_library": int((df[col] >= threshold).sum())})
    record.append({"door": "collins", "criterion": "EITHER Collins model",
                   "admits_library": int(collins.sum())})
    for col in TRACK21_CHEMBL:
        record.append({"door": "chembl", "criterion": f"{col} >= {TRACK21_CHEMBL_THRESHOLD}",
                       "admits_library": int((df[col] >= TRACK21_CHEMBL_THRESHOLD).sum())})
    record.append({"door": "chembl",
                   "criterion": f"at least {TRACK21_CHEMBL_MIN_ORGANISMS} of "
                                f"{len(TRACK21_CHEMBL)} ChEMBL organisms",
                   "admits_library": int(chembl.sum())})
    record.append({"door": "", "criterion": "TRACK 2.1 union, before narrowing",
                   "admits_library": int(union.sum())})
    record.append({"door": "narrowing",
                   "criterion": f"chembl confirmed: any CO-ADD / EU-OS Gram-neg >= "
                                f"{TRACK21_CONFIRM_RANK} (predicted rows only)",
                   "admits_library": int((chembl & confirmed).sum())})
    record.append({"door": "", "criterion": "admitted by more than one door, after narrowing",
                   "admits_library": int((route.str.contains(r"\+", regex=True)).sum())})
    record.append({"door": "", "criterion": "TRACK 2.1 union, narrowed",
                   "admits_library": int(mask.sum())})
    return mask, route, record, uncovered


def track22_entry(parts):
    """Build the Track 2.2 Gram-positive entry gate, a UNION of doors.

    A compound enters if the Collins-lab S. aureus model calls it active, or if the ChEMBL
    S. aureus consensus model AND at least TRACK22_CHEMBL_MIN_OTHERS of the other Gram-positive
    ChEMBL models do. See the TRACK22_* constants for the evidence behind each cutoff.

    The union is then NARROWED as in Track 2.1: the chembl door must be confirmed by a CO-ADD /
    EU-OS Gram-positive column (TRACK22_CONFIRM).

    Same contract as track21_entry: an eligibility filter applied after scoring, so it never
    changes a compound's rank.

    Parameters
    ----------
    parts : list of str
        Parquet part paths.

    Returns
    -------
    tuple of (pandas.Series, pandas.Series, list of dict, pandas.Series)
        The boolean entry mask, a per-row route label listing every door that admitted the
        compound joined by "+" ("" if none), a record of what each door and narrowing step
        admits, and a mask of compounds lacking the EU-OS / CO-ADD predictions the narrowing
        needs.
    """
    columns = list(TRACK22_COLLINS) + [TRACK22_CHEMBL_REQUIRED] + TRACK22_CHEMBL_OTHERS
    available = set(pq.ParquetFile(parts[0]).schema.names)
    missing = [c for c in columns if c not in available]
    if missing:
        sys.exit(
            f"Track 2.2 needs columns absent from the condensed table: {missing}. "
            f"Re-run scripts/24_molport_condense.py with those models staged."
        )

    df = read_columns(parts, columns)
    collins = pd.Series(False, index=df.index)
    for col, threshold in TRACK22_COLLINS.items():
        collins |= df[col] >= threshold

    # Door 2 REQUIRES S. aureus, then asks for enough of the others.
    n_others = (df[TRACK22_CHEMBL_OTHERS] >= TRACK22_CHEMBL_THRESHOLD).sum(axis=1)
    chembl = (df[TRACK22_CHEMBL_REQUIRED] >= TRACK22_CHEMBL_THRESHOLD) & (
        n_others >= TRACK22_CHEMBL_MIN_OTHERS
    )

    union = chembl | collins

    # Narrowing with EU-OS / CO-ADD, as in Track 2.1; NaN does not confirm and is reported
    # through `uncovered`. CO-ADD toxicity is part of step a since 2026-12-08.
    ext = load_external(parts, TRACK22_CONFIRM)
    confirmed = (ext[TRACK22_CONFIRM] >= TRACK22_CONFIRM_RANK).any(axis=1)
    uncovered = union & ext[TRACK22_CONFIRM].isna().any(axis=1)

    doors = {"chembl": chembl, "collins": collins}
    narrowed = {n: (d & confirmed if n in TRACK22_CONFIRMED_DOORS else d)
                for n, d in doors.items()}
    mask = pd.Series(False, index=df.index)
    route = pd.Series("", index=df.index, dtype=object)
    for name, door in narrowed.items():
        mask |= door
        sep = route.where(route == "", route + "+")
        route = route.where(~door, sep + name)

    record = []
    for col, threshold in TRACK22_COLLINS.items():
        record.append({"door": "collins", "criterion": f"{col} >= {threshold}",
                       "admits_library": int((df[col] >= threshold).sum())})
    for col in [TRACK22_CHEMBL_REQUIRED] + TRACK22_CHEMBL_OTHERS:
        record.append({"door": "chembl", "criterion": f"{col} >= {TRACK22_CHEMBL_THRESHOLD}",
                       "admits_library": int((df[col] >= TRACK22_CHEMBL_THRESHOLD).sum())})
    record.append({"door": "chembl",
                   "criterion": f"S. aureus AND >= {TRACK22_CHEMBL_MIN_OTHERS} of "
                                f"{len(TRACK22_CHEMBL_OTHERS)} other organisms",
                   "admits_library": int(chembl.sum())})
    record.append({"door": "", "criterion": "TRACK 2.2 union, before narrowing",
                   "admits_library": int(union.sum())})
    record.append({"door": "narrowing",
                   "criterion": f"chembl confirmed: any CO-ADD / EU-OS Gram-pos >= "
                                f"{TRACK22_CONFIRM_RANK} (predicted rows only)",
                   "admits_library": int((chembl & confirmed).sum())})
    record.append({"door": "", "criterion": "admitted by more than one door, after narrowing",
                   "admits_library": int((route.str.contains(r"\+", regex=True)).sum())})
    record.append({"door": "", "criterion": "TRACK 2.2 union, narrowed",
                   "admits_library": int(mask.sum())})
    return mask, route, record, uncovered


def track21b_entry(parts):
    """Build the Track 2.1b gate: the Track 2.1 gate AND Gram-negative selectivity.

    Built on track21_entry rather than on its output file, so any later change to Track 2.1
    (such as narrowing its chembl door) flows into 2.1b automatically. The route label is
    Track 2.1's, unchanged.

    Parameters
    ----------
    parts : list of str
        Parquet part paths.

    Returns
    -------
    tuple of (pandas.Series, pandas.Series, list of dict, pandas.Series)
        The boolean mask, the Track 2.1 route label, Track 2.1's record extended with what the
        selectivity criterion removes, and Track 2.1's mask of compounds lacking EU-OS / CO-ADD
        predictions.
    """
    mask21, route, record, uncovered = track21_entry(parts)

    available = set(pq.ParquetFile(parts[0]).schema.names)
    missing = [c for c in TRACK21B_GRAMPOS if c not in available]
    if missing:
        sys.exit(
            f"Track 2.1b needs columns absent from the condensed table: {missing}. "
            f"Re-run scripts/24_molport_condense.py with those models staged."
        )

    df = read_columns(parts, TRACK21B_GRAMPOS)
    # Library-wide percentiles. NaN (2 organometallics with no predictions) never passes.
    pct = df[TRACK21B_GRAMPOS].rank(pct=True)
    selective = (pct < TRACK21B_MAX_PERCENTILE).all(axis=1)

    record = list(record)
    for col in TRACK21B_GRAMPOS:
        record.append({"door": "selectivity",
                       "criterion": f"{col} below library p{TRACK21B_MAX_PERCENTILE * 100:g} "
                                    f"(raw < {df[col].quantile(TRACK21B_MAX_PERCENTILE):.3f})",
                       "admits_library": int((pct[col] < TRACK21B_MAX_PERCENTILE).sum())})
    record.append({"door": "selectivity", "criterion": "ALL Gram-positive models below it",
                   "admits_library": int(selective.sum())})
    mask = mask21 & selective
    record.append({"door": "", "criterion": "TRACK 2.1 union AND selective",
                   "admits_library": int(mask.sum())})
    return mask, route, record, uncovered


def track22b_entry(parts):
    """Build the Track 2.2b gate: the Track 2.2 gate AND non-ChEMBL Gram-negative evidence.

    Built on track22_entry, so later changes to Track 2.2 flow in. The route label is Track
    2.2's door(s), then " | gramneg:" and the Gram-negative evidence that qualified it
    (gneprop, collins, coadd_euos; joined by "+").

    Parameters
    ----------
    parts : list of str
        Parquet part paths.

    Returns
    -------
    tuple of (pandas.Series, pandas.Series, list of dict, pandas.Series)
        The boolean mask, the extended route label, Track 2.2's record extended with the
        Gram-negative evidence counts, and the union of Track 2.2's uncovered mask with
        Track 2.2 compounds lacking Gram-negative EU-OS / CO-ADD predictions.
    """
    mask22, route22, record, uncovered = track22_entry(parts)

    columns = list(TRACK21_GNEPROP) + list(TRACK21_COLLINS)
    df = read_columns(parts, columns)
    gneprop = pd.Series(True, index=df.index)
    for col, threshold in TRACK21_GNEPROP.items():
        gneprop &= df[col] >= threshold
    collins = pd.Series(False, index=df.index)
    for col, threshold in TRACK21_COLLINS.items():
        collins |= df[col] >= threshold
    ext = load_external(parts, TRACK21_CONFIRM)
    external = (ext[TRACK21_CONFIRM] >= TRACK22B_GRAMNEG_RANK).any(axis=1)
    uncovered = uncovered | (mask22 & ext[TRACK21_CONFIRM].isna().any(axis=1))

    evidence = {"gneprop": gneprop, "collins": collins, "coadd_euos": external}
    gramneg = gneprop | collins | external
    mask = mask22 & gramneg

    label = pd.Series("", index=df.index, dtype=object)
    for name, ev in evidence.items():
        sep = label.where(label == "", label + "+")
        label = label.where(~ev, sep + name)
    route = route22.where(~mask, route22 + " | gramneg:" + label)

    record = list(record)
    for name, ev in evidence.items():
        record.append({"door": "gramneg", "criterion": f"TRACK 2.2 AND {name} evidence",
                       "admits_library": int((mask22 & ev).sum())})
    record.append({"door": "", "criterion": "TRACK 2.2 union AND Gram-negative evidence",
                   "admits_library": int(mask.sum())})
    return mask, route, record, uncovered


# Entry gates by recipe: (track label, gate function, output file stem). A recipe absent here
# draws from STEP 1 directly.
ENTRY_GATES = {
    **{r: ("TRACK 2.1 — Gram-negative", track21_entry, "track21") for r in TRACK21_RECIPES},
    **{r: ("TRACK 2.1b — Gram-negative, selective", track21b_entry, "track21b")
       for r in TRACK21B_RECIPES},
    **{r: ("TRACK 2.2 — Gram-positive", track22_entry, "track22") for r in TRACK22_RECIPES},
    **{r: ("TRACK 2.2b — broad-spectrum", track22b_entry, "track22b")
       for r in TRACK22B_RECIPES},
}


def join_routes(doors, index):
    """Label each row with every door that admitted it, joined by "+" ("" if none).

    Parameters
    ----------
    doors : dict of {str: pandas.Series}
        Door name -> boolean mask, in the order the names should appear.
    index : pandas.Index
        The rows to label.

    Returns
    -------
    pandas.Series
        The route label per row.
    """
    route = pd.Series("", index=index, dtype=object)
    for name, door in doors.items():
        sep = route.where(route == "", route + "+")
        route = route.where(~door, sep + name)
    return route


def require_columns(parts, columns, step):
    """Exit with a clear message if any column is absent from the condensed table."""
    available = set(pq.ParquetFile(parts[0]).schema.names)
    missing = [c for c in columns if c not in available]
    if missing:
        sys.exit(
            f"{step} needs columns absent from the condensed table: {missing}. "
            f"Re-run scripts/24_molport_condense.py with those models staged."
        )


def malaria_step(parts, screenable):
    """Step b: compounds of molport_a on which at least MALARIA_MIN_DOORS malaria doors agree.

    Percentiles are over the whole library (pandas rank(pct=True), ties averaged), so a door's
    cutoff does not depend on step a.

    Parameters
    ----------
    parts : list of str
        Parquet part paths.
    screenable : pandas.Series
        The step a mask.

    Returns
    -------
    tuple of (pandas.Series, pandas.Series, pandas.DataFrame, list of dict)
        The molport_ab mask; the route label; per-compound ranking columns (n_doors, the three
        library percentiles and their mean, the raw scores); and a record of what each door admits.
    """
    columns = MALARIA_MMV + [MALARIA_MAIP, MALARIA_CHEMBL]
    require_columns(parts, columns, "Step b (malaria)")
    df = read_columns(parts, columns)
    pct = df[columns].rank(pct=True)
    top = 1.0 - MALARIA_TOP_FRACTION

    doors = {
        "mmv": (pct[MALARIA_MMV] >= top).any(axis=1),
        "maip": pct[MALARIA_MAIP] >= top,
        "chembl": df[MALARIA_CHEMBL] >= MALARIA_CHEMBL_THRESHOLD,
    }
    n_doors = sum(d.astype(int) for d in doors.values())
    mask = screenable & (n_doors >= MALARIA_MIN_DOORS)

    scores = pd.DataFrame({
        "n_doors": n_doors,
        "mmv_percentile": pct[MALARIA_MMV].max(axis=1),
        "maip_percentile": pct[MALARIA_MAIP],
        "chembl_percentile": pct[MALARIA_CHEMBL],
    })
    # The mean skips a missing score (57 compounds in molport_a have no MAIP score).
    scores["malaria_mean_percentile"] = scores[
        ["mmv_percentile", "maip_percentile", "chembl_percentile"]].mean(axis=1)
    for col in columns:
        scores[col] = df[col]

    pct_label = f"top {MALARIA_TOP_FRACTION * 100:g}%"
    cut = {c: float(df[c].quantile(top)) for c in MALARIA_MMV + [MALARIA_MAIP]}
    criteria = {
        "mmv": f"{MALARIA_MMV[0]} >= {cut[MALARIA_MMV[0]]:.3f} or {MALARIA_MMV[1]} >= "
               f"{cut[MALARIA_MMV[1]]:.3f} (library {pct_label})",
        "maip": f"{MALARIA_MAIP} >= {cut[MALARIA_MAIP]:.1f} (library {pct_label})",
        "chembl": f"{MALARIA_CHEMBL} >= {MALARIA_CHEMBL_THRESHOLD}",
    }
    record = [{"door": name, "criterion": criteria[name],
               "admits_library": int(door.sum()),
               "admits_molport_a": int((door & screenable).sum())}
              for name, door in doors.items()]
    record.append({"door": "", "criterion": f"at least {MALARIA_MIN_DOORS} of 3 doors",
                   "admits_library": int((n_doors >= MALARIA_MIN_DOORS).sum()),
                   "admits_molport_a": int(mask.sum())})
    return mask, join_routes(doors, df.index), scores, record


def spectrum_steps(parts, novel):
    """Steps e (narrow spectrum) and f (broad spectrum), both from molport_acd.

    Parameters
    ----------
    parts : list of str
        Parquet part paths.
    novel : pandas.Series
        The molport_acd mask.

    Returns
    -------
    tuple of (pandas.Series, list of dict, pandas.Series, pandas.Series, list of dict)
        The molport_acde mask and its record; the molport_acdf mask, its Gram-positive route
        label, and its record.
    """
    collins_cols = list(TRACK22_COLLINS)
    columns = list(dict.fromkeys(TRACK21B_GRAMPOS + BROAD_CHEMBL + collins_cols))
    require_columns(parts, columns, "Steps e and f")
    df = read_columns(parts, columns)
    ext = load_external(parts, TRACK22_CONFIRM)

    # Step e. Library-wide percentiles; NaN (2 organometallics) never passes.
    pct = df[TRACK21B_GRAMPOS].rank(pct=True)
    below = (pct < TRACK21B_MAX_PERCENTILE).all(axis=1)
    no_external = ~(ext[TRACK22_CONFIRM] >= NARROW_GRAMPOS_RANK).any(axis=1)
    raw = ", ".join(f"{c} < {df[c].quantile(TRACK21B_MAX_PERCENTILE):.3f}"
                    for c in TRACK21B_GRAMPOS)
    narrow_criteria = [
        ("grampos", f"all four Gram-positive models below library "
                    f"p{TRACK21B_MAX_PERCENTILE * 100:g} ({raw})", below),
        ("grampos", f"no CO-ADD MRSA / EU-OS S. aureus, E. faecalis >= {NARROW_GRAMPOS_RANK}",
         no_external),
    ]
    narrow, narrow_record = cascade(narrow_criteria, {"grampos"}, within=novel,
                                    label="molport_acde")

    # Step f: not in e, and a Gram-positive door.
    collins = pd.Series(False, index=df.index)
    for col, threshold in TRACK22_COLLINS.items():
        collins |= df[col] >= threshold
    n_chembl = (df[BROAD_CHEMBL] >= BROAD_CHEMBL_THRESHOLD).sum(axis=1)
    confirmed = (ext[TRACK22_CONFIRM] >= TRACK22_CONFIRM_RANK).any(axis=1)
    chembl = (n_chembl >= BROAD_CHEMBL_MIN) & confirmed
    pool = novel & ~narrow
    doors = {"collins": collins, "chembl": chembl}
    broad = pool & (collins | chembl)
    broad_record = [
        {"door": "collins", "criterion": " or ".join(f"{c} >= {t}"
                                                     for c, t in TRACK22_COLLINS.items()),
         "in_pool": int((pool & collins).sum())},
        {"door": "chembl", "criterion": f"ChEMBL Gram-positive consensus >= "
                                        f"{BROAD_CHEMBL_THRESHOLD} in >= {BROAD_CHEMBL_MIN} of "
                                        f"{len(BROAD_CHEMBL)}",
         "in_pool": int((pool & (n_chembl >= BROAD_CHEMBL_MIN)).sum())},
        {"door": "chembl", "criterion": f"... confirmed by any CO-ADD MRSA / EU-OS Gram-positive "
                                        f">= {TRACK22_CONFIRM_RANK}",
         "in_pool": int((pool & chembl).sum())},
        {"door": "", "criterion": "molport_acdf (molport_acd not in molport_acde, union)",
         "in_pool": int(broad.sum())},
    ]
    return narrow, narrow_record, broad, join_routes(doors, df.index), broad_record


def flag_scaffold_representatives(ranked):
    """Flag the best-ranked compound of each Murcko scaffold; nothing is removed.

    Parameters
    ----------
    ranked : pandas.DataFrame
        Rows in rank order, carrying `murcko_scaffold`.

    Returns
    -------
    pandas.DataFrame
        The same rows with a boolean `scaffold_representative` column.
    """
    reps = scaffold_pick(ranked, len(ranked)).index
    ranked = ranked.copy()
    ranked["scaffold_representative"] = ranked.index.isin(reps)
    return ranked


def malaria_leaf(parts, clean, catalogue, mask, route, scores):
    """Write-ready molport_ab: every compound, ranked, with MolPort IDs and scaffold flags.

    Ranked by the number of doors, then the mean library percentile of the three malaria scores.
    """
    leaf = read_columns(parts, [])[mask]
    leaf = leaf.join(read_rows_for_pool(parts, ["input"], leaf), on=["chunk", "row"])
    leaf["route"] = route[mask]
    leaf = leaf.join(scores[mask])
    leaf = leaf.sort_values(["n_doors", "malaria_mean_percentile"], ascending=False)
    leaf["murcko_scaffold"] = murcko_scaffolds(leaf["input"])
    leaf = flag_scaffold_representatives(leaf)
    leaf.insert(0, "rank", range(1, len(leaf) + 1))
    leaf["catalogue_row"] = [c * MOLPORT_CHUNK_SIZE + r if c in clean else pd.NA
                             for c, r in zip(leaf["chunk"], leaf["row"])]
    if catalogue is not None:
        leaf.insert(1, "molport_id", [catalogue["collection_id"].iloc[int(p)] if pd.notna(p)
                                      else "" for p in leaf["catalogue_row"]])
    return leaf


def scaffold_count(smiles):
    """Number of distinct Murcko scaffolds, each acyclic compound counted on its own."""
    scaffolds = pd.Series(murcko_scaffolds(smiles))
    return int(scaffolds[scaffolds != ""].nunique() + (scaffolds == "").sum())


def tree_columns(parts):
    """Every column a step of the tree filters on, with the direction the step favours.

    Assembled from the constants the steps use, so it follows them. Directions (user sign-off
    2026-12-08): ``higher`` or ``lower`` is favourable; ``range`` (molecular weight, kept between
    two bounds) has none; ``grampos`` is favourable low for the narrow leaf and high for the broad
    one.

    Parameters
    ----------
    parts : list of str
        Parquet part paths.

    Returns
    -------
    list of (str, str)
        (column, direction), each column once.
    """
    available = set(pq.ParquetFile(parts[0]).schema.names)
    classes = sorted(c for c in available if c.startswith("eos19mt_v3__"))
    out = [("eos7m30_v1__molecular_weight", "range"), ("eos7m30_v1__qed", "higher"),
           ("eos7m30_v1__logp", "lower"), ("eos12x7_v1__nsps_score", "higher")]
    lower = (
        ["eos2xeq_v2__has_pains", "eos2xeq_v2__has_brenk"]
        + [f"eos7ye0_v3__{c}" for c in STEP1_CHEMFH]
        + ["eos42ez_v1__cytotoxicity_hepg2", "eos42ez_v1__cytotoxicity_hskmc",
           "eos42ez_v1__cytotoxicity_imr90"]
        + [f"eos7m30_v1__{c}" for c in STEP1_TOX21]
        + COADD_TOX
        + classes
        + ["eos2xeq_v2__is_sim_known_ab", "eos6ojg_v1__num_sim_0_3_all",
           "eos11sm_v1__abx_score", NOVEL_BETALACTAM]
    )
    higher = (
        MALARIA_MMV + [MALARIA_MAIP, MALARIA_CHEMBL]
        + list(TRACK21_GNEPROP) + list(TRACK21_COLLINS) + TRACK21_CHEMBL + TRACK21_CONFIRM
    )
    grampos = TRACK21B_GRAMPOS + BROAD_CHEMBL + list(TRACK22_COLLINS) + TRACK22_CONFIRM
    out += [(c, "lower") for c in lower] + [(c, "higher") for c in higher]
    out += [(c, "grampos") for c in grampos]
    seen = {}
    for col, direction in out:
        seen.setdefault(col, direction)
    return list(seen.items())


def tree_column_steps(columns):
    """The steps (a to f) that filter on each tree column, as ``"e;f"``; mirrors :func:`tree_columns`.

    Step 28 draws the dots of a map's own step in front (user, 2026-12-15).
    """
    groups = {
        "a": ["eos7m30_v1__molecular_weight", "eos7m30_v1__qed", "eos7m30_v1__logp",
              "eos12x7_v1__nsps_score", "eos2xeq_v2__has_pains", "eos2xeq_v2__has_brenk",
              "eos42ez_v1__cytotoxicity_hepg2", "eos42ez_v1__cytotoxicity_hskmc",
              "eos42ez_v1__cytotoxicity_imr90"]
             + [f"eos7ye0_v3__{c}" for c in STEP1_CHEMFH]
             + [f"eos7m30_v1__{c}" for c in STEP1_TOX21] + COADD_TOX,
        "b": MALARIA_MMV + [MALARIA_MAIP, MALARIA_CHEMBL],
        "c": list(TRACK21_GNEPROP) + list(TRACK21_COLLINS) + TRACK21_CHEMBL + TRACK21_CONFIRM,
        "d": [c for c in columns if c.startswith("eos19mt_v3__")]
             + ["eos2xeq_v2__is_sim_known_ab", "eos6ojg_v1__num_sim_0_3_all",
                "eos11sm_v1__abx_score", NOVEL_BETALACTAM, TREE_ANY_CLASS],
        "e": TRACK21B_GRAMPOS + TRACK22_CONFIRM,
        "f": BROAD_CHEMBL + list(TRACK22_COLLINS) + TRACK22_CONFIRM,
    }
    out = {}
    for step, cols in groups.items():
        for c in cols:
            out.setdefault(c, [])
            if step not in out[c]:
                out[c].append(step)
    missing = [c for c in columns if c not in out]
    if missing:
        raise ValueError(f"tree columns without a step: {missing}")
    return {c: ";".join(v) for c, v in out.items()}


# Binary filters of the tree: a compound is flagged when the value is > 0 (0/1 alerts, motifs and
# classes; any AntibioticDB neighbour). Their percentiles are almost all ties, so step 28 shows the
# flagged share instead (user decision 2026-12-08).
TREE_FLAG_COLUMNS = {"eos2xeq_v2__has_pains", "eos2xeq_v2__has_brenk",
                     "eos2xeq_v2__is_sim_known_ab", NOVEL_BETALACTAM,
                     "eos6ojg_v1__num_sim_0_3_all"}
TREE_FLAG_PREFIXES = ("eos19mt_v3__",)
TREE_ANY_CLASS = "eos19mt_v3__any_class"  # pseudo-column: any of the classes fires (the step d rule)
# Tail for the step 28 enrichment of continuous columns: the top 10% of MolPort (mid-rank percentile >= 0.90),
# user decision 2026-12-08.
TREE_TAIL_PERCENTILE = 0.90


def tree_percentiles(parts, datasets, group_size=16):
    """Mean MolPort percentile of every tree column over each dataset of the tree.

    The percentile is the mid-rank over all screenable MolPort compounds (the share below, ties
    counted half; missing values stay missing), as in tools/molport_scaled_sample.py. Binary
    filters (``TREE_FLAG_COLUMNS``, the eos19mt classes) also carry the share of flagged compounds
    (value > 0), and one extra row, ``TREE_ANY_CLASS``, gives the share where any class fires.
    Feeds the pipeline dots of step 28.

    Parameters
    ----------
    parts : list of str
        Parquet part paths.
    datasets : dict
        Dataset name -> boolean mask aligned to read_columns' row order (None: every compound).
    group_size : int
        Columns read at a time, to bound memory.

    Returns
    -------
    list of dict
        One row per dataset and column: dataset, column, direction, steps (the steps that filter on it,
        such as ``e;f``), mean_percentile, n,
        flag_share (missing for non-binary columns), tail_share (share in MolPort's top 10%), median_share
        (share at or above MolPort's median) and bottom_share (share in MolPort's bottom 10%); the last two feed
        the metric comparison of step 28 (2026-12-15).
    """
    columns = tree_columns(parts)
    require_columns(parts, [c for c, _ in columns], "Tree percentiles")
    steps = tree_column_steps([c for c, _ in columns])
    rows = []
    for i in range(0, len(columns), group_size):
        group = columns[i:i + group_size]
        df = read_columns(parts, [c for c, _ in group])
        for col, direction in group:
            values = df[col]
            pct = (values.rank(method="average") - 0.5) / values.notna().sum()
            is_flag = col in TREE_FLAG_COLUMNS or col.startswith(TREE_FLAG_PREFIXES)
            flag = (values > 0).where(values.notna())
            tail = (pct >= TREE_TAIL_PERCENTILE).where(values.notna())
            above = (pct >= 0.5).where(values.notna())
            bottom = (pct <= 1 - TREE_TAIL_PERCENTILE).where(values.notna())
            for name, mask in datasets.items():
                keep = slice(None) if mask is None else mask.to_numpy()
                sel = pct[keep]
                rows.append({"dataset": name, "column": col, "direction": direction,
                             "steps": steps[col],
                             "mean_percentile": float(sel.mean()),
                             "n": int(sel.notna().sum()),
                             "flag_share": float(flag[keep].mean()) if is_flag else float("nan"),
                             "tail_share": float(tail[keep].mean()),
                             "median_share": float(above[keep].mean()),
                             "bottom_share": float(bottom[keep].mean())})
    classes = [c for c, _ in columns if c.startswith("eos19mt_v3__")]
    df = read_columns(parts, classes)
    fires = (df[classes] > 0).any(axis=1)
    for name, mask in datasets.items():
        keep = slice(None) if mask is None else mask.to_numpy()
        rows.append({"dataset": name, "column": TREE_ANY_CLASS, "direction": "lower",
                     "steps": steps[TREE_ANY_CLASS],
                     "mean_percentile": float("nan"), "n": len(fires[keep]),
                     "flag_share": float(fires[keep].mean()), "tail_share": float("nan"),
                     "median_share": float("nan"), "bottom_share": float("nan")})
    return rows


def write_records(name, record):
    """Write one step's record to output_dir and echo it."""
    path = os.path.join(output_dir, f"25_{name}.csv")
    pd.DataFrame(record).to_csv(path, index=False)
    print(f"  -> {path}")


def print_cascade(record):
    """Print a cascade record as an aligned table."""
    for r in record:
        alone = "" if pd.isna(r["removes_alone"]) else f"alone -{r['removes_alone']:>9,}"
        print(f"      {r['axis']:<17}{r['criterion'][:70]:<72}{alone:<17}"
              f"here -{r['removes_here']:>9,}   left {r['remaining']:>9,}")


def run_tree(cfg, blocks, parts, clean, catalogue, abx_library, pool_size):
    """Build the selection tree, a to f, and write its three leaves.

    Returns
    -------
    list of dict
        One summary row per leaf.
    """
    criteria = library_criteria(parts)

    print("\n  step a — molport_data -> molport_a (screenable)")
    screenable, record_a = cascade(criteria, SCREENABLE_AXES, label="molport_a")
    print_cascade(record_a)
    write_records("step_a", record_a)

    print("\n  step b — molport_a -> molport_ab (malaria)")
    malaria, malaria_route, malaria_scores, record_b = malaria_step(parts, screenable)
    for r in record_b:
        print(f"      {r['door']:<8}{r['criterion'][:96]:<98}library {r['admits_library']:>9,}"
              f"   molport_a {r['admits_molport_a']:>7,}")
    write_records("step_b", record_b)

    print("\n  step c — molport_a -> molport_ac (Gram-negative)")
    gramneg_all, gramneg_route, record_c, uncovered = track21_entry(parts)
    gramneg = screenable & gramneg_all
    record_c = list(record_c) + [{"door": "", "criterion": "molport_ac (union, within molport_a)",
                                  "admits_library": int(gramneg.sum())}]
    for r in record_c:
        print(f"      {r['door']:<12}{r['criterion'][:80]:<82}admits {r['admits_library']:>9,}")
    gap = int((uncovered & screenable).sum())
    if gap:
        print(f"      NOTE: {gap:,} compounds in molport_a lack an EU-OS / CO-ADD Gram-negative "
              f"prediction; through the chembl door they cannot be confirmed.")
    write_records("step_c", record_c)

    print("\n  step d — molport_ac -> molport_acd (novel)")
    novel, record_d = cascade(criteria, NOVEL_AXES, within=gramneg, label="molport_acd")
    print_cascade(record_d)
    write_records("step_d", record_d)

    print("\n  steps e, f — molport_acd -> molport_acde (narrow), molport_acdf (broad)")
    narrow, record_e, broad, broad_route, record_f = spectrum_steps(parts, novel)
    print_cascade(record_e)
    write_records("step_e", record_e)
    for r in record_f:
        print(f"      {r['door']:<10}{r['criterion'][:90]:<92}{r['in_pool']:>7,}")
    write_records("step_f", record_f)
    assert not (narrow & broad).any(), "molport_acde and molport_acdf must not overlap"

    datasets = {"molport_data": None, "molport_a": screenable, "molport_ab": malaria,
                "molport_ac": gramneg, "molport_acd": novel, "molport_acde": narrow,
                "molport_acdf": broad}
    summaries = []
    leaves = {}

    # The malaria leaf has its own ranking; the bacterial leaves rank with a recipe score.
    leaves["molport_ab"] = malaria_leaf(parts, clean, catalogue, malaria, malaria_route,
                                        malaria_scores)
    for leaf, (label, recipe) in TREE_LEAVES.items():
        if recipe is None:
            continue
        mask = narrow if leaf == "molport_acde" else broad
        route = (gramneg_route if leaf == "molport_acde"
                 else gramneg_route + " | grampos:" + broad_route)
        selection, summary = run_recipe(
            cfg, blocks, parts, clean, recipe, max(pool_size, int(mask.sum())), 0, catalogue,
            abx_library, screenable, record_a, None, "none", {}, entry=mask, entry_route=route,
        )
        leaves[leaf] = flag_scaffold_representatives(selection)
        summary.update({"recipe": leaf, "label": label, "ranked_by": recipe})
        summaries.append(summary)

    print("\n  the tree:")
    counts = []
    for name, mask in datasets.items():
        n = len(screenable) if mask is None else int(mask.sum())
        row = {"dataset": name, "compounds": n, "scaffolds": pd.NA,
               "scaffold_representatives": pd.NA}
        if name in leaves:
            row["scaffolds"] = int(leaves[name]["scaffold_representative"].sum())
            row["scaffold_representatives"] = row["scaffolds"]
        elif mask is not None and n <= pool_size:
            smiles = read_rows_for_pool(parts, ["input"], read_columns(parts, [])[mask])
            row["scaffolds"] = scaffold_count(smiles["input"])
        counts.append(row)
        scaf = "" if pd.isna(row["scaffolds"]) else f"  ({row['scaffolds']:,} scaffolds)"
        print(f"      {name:<14}{n:>10,}{scaf}")
    write_records("tree_counts", counts)
    print("\n  mean MolPort percentile of each tree column per dataset (step 28)")
    write_records("tree_percentiles", tree_percentiles(parts, datasets))

    for leaf, table in leaves.items():
        path = os.path.join(output_dir, f"25_{leaf}_selection.csv")
        table.to_csv(path, index=False)
        print(f"  -> {path}  ({len(table):,} compounds, "
              f"{int(table['scaffold_representative'].sum()):,} scaffold representatives)")
    return summaries


def novelty_mask(parts, preset):
    """Build a library-wide mask of compounds that are NOT rediscoveries of known antibiotics.

    Applied to the whole scored library BEFORE the top-`pool_size` cut, so the pool is the best
    `pool_size` *novel* compounds rather than whatever survives a pool already dominated by known
    antibiotic chemotypes. Scores themselves are percentile ranks over the full library and are
    computed before this mask, so filtering never changes a compound's score — only whether it is
    eligible to be picked.

    This matters because antibiotic-like compounds are rare in the library (~0.8%) but dominate the
    top of the antibacterial rankings (~74% of an unfiltered selection). Filtering the pool rather
    than the library would therefore throw away most of the pool and pick from the remainder.

    Parameters
    ----------
    parts : list of str
        Parquet part paths.
    preset : str
        One of NOVELTY_PRESETS. "none" disables filtering entirely.

    Returns
    -------
    tuple of (pandas.Series or None, dict)
        A boolean mask aligned to read_columns' row order, and a per-criterion record of how many
        compounds each criterion alone would remove. (None, {}) when preset is "none".
    """
    if preset == "none":
        return None, {}

    rules = NOVELTY_PRESETS[preset]
    columns = [c for c in NOVELTY_COLUMNS if c in set(pq.ParquetFile(parts[0]).schema.names)]
    missing = [c for c in NOVELTY_COLUMNS if c not in columns]
    if missing:
        sys.exit(
            f"Novelty filter '{preset}' needs columns absent from the condensed table: {missing}. "
            f"Re-run scripts/24_molport_condense.py with those models staged."
        )

    df = read_columns(parts, columns)
    mask = pd.Series(True, index=df.index)
    removed = {}

    # Each criterion is recorded on its own (how many compounds IT would remove, library-wide) as
    # well as applied cumulatively, so overlapping criteria are visible rather than hidden.
    criteria = {
        "similar_to_known_ab": df["eos2xeq_v2__is_sim_known_ab"] < 0.5,
        "antibioticdb_t05": df["eos6ojg_v1__num_sim_0_5_all"] == 0,
        "antibiotic_motif": (
            (df["eos2xeq_v2__fluoroquinolone_motif"] < 0.5)
            & (df["eos2xeq_v2__nitrofuran_motif"] < 0.5)
            & (df["eos2xeq_v2__betalactam_motif"] < 0.5)
            & (df["eos2xeq_v2__carbepenem_motif"] < 0.5)
        ),
        "abx_score": df["eos11sm_v1__abx_score"] <= rules["max_abx_score"],
    }
    if rules["require_no_t03_neighbour"]:
        criteria["antibioticdb_t03"] = df["eos6ojg_v1__num_sim_0_3_all"] == 0

    for name, keep in criteria.items():
        removed[name] = int((~keep).sum())
        mask &= keep

    removed["_total"] = int((~mask).sum())
    return mask, removed


def run_recipe(
    cfg, blocks, parts, clean, recipe, pool_size, n_select, catalogue, abx_library,
    step1, step1_record, novelty, novelty_preset, novelty_removed,
    entry=None, entry_route=None,
):
    """Score, rank and diversity-pick one recipe.

    Returns
    -------
    tuple of (pandas.DataFrame, dict)
        The selection table and a summary row.
    """
    spec = blocks[blocks["recipe"] == recipe].copy()
    if spec.empty:
        print(f"\n{recipe}: not defined in the recipe-blocks config, skipping.")
        return None, None

    label = spec["label"].iloc[0]
    mode = spec["scoring"].iloc[0]
    activity = spec[spec["block"] == "activity"]
    organisms = sorted({o for o in activity.loc[activity["direction"] == "higher", "organism"] if o})
    against = sorted({o for o in activity.loc[activity["direction"] == "lower", "organism"] if o})
    print(f"\n--- {recipe} ({label})")
    print(
        f"  {len(spec)} columns / {spec['model_id'].nunique()} models / {len(organisms)} organisms"
        f" | blocks: {', '.join(f'{b}x{n}' for b, n in spec['block'].value_counts().items())}"
    )
    if against:
        print(f"  counter-organisms (scored DOWN): {', '.join(against)}")
    if len(organisms) == 1 and mode != "orthogonal":
        print("  WARNING: a single organism. This recipe rests on one pathogen's models.")

    scored = read_columns(parts, list(spec["column_key"].unique()))
    print(f"  library rows read: {len(scored):,}")
    ranks = percentile_ranks(scored, spec)

    # Each block is reduced to one series, then the blocks are combined by their configured
    # weights. Activity carries the recipe; a gate, a liability or an ADME block modulates it.
    pairs = []
    block_parts = {}
    for block, grp in spec.groupby("block", sort=False):
        weight = float(grp["weight"].iloc[0])
        if block == "chemotype":
            # eos19mt emits BINARY class flags, not probabilities: 8.5% of the library is assigned
            # to at least one of the 38 known antibiotic classes and 91.5% to none. Percentile
            # ranking a binary column produces tie-averaged ranks that are nearly constant, which
            # made this block inert. Read the flags directly instead: 1.0 if no class claims the
            # compound, 0.0 if any does. That is exactly what the recipe is asking.
            raw = scored[list(grp["column_key"])]
            value = (raw.max(axis=1) < 0.5).astype(float)
        elif block != "activity":
            value = block_value(ranks, grp)
        elif mode == "breadth":
            value = score_breadth(ranks, grp, BREADTH_PERCENTILE)
        elif mode == "orthogonal":
            value, agreed = score_orthogonal(ranks, grp)
            print(f"  orthogonal pairs: {', '.join(agreed)}")
        elif mode == "selective":
            value, winner = score_selective(ranks, grp)
            scored["selective_for"] = winner.to_numpy()
        else:
            value = score_depth(ranks, grp)
        block_parts[block] = value
        pairs.append((value * weight, weight))

    scored["recipe_score"] = sum(v for v, _ in pairs) / sum(w for _, w in pairs)
    for block, value in block_parts.items():
        scored[f"block_{block}"] = value.to_numpy()

    # Spectrum is reported for every recipe, not only the spectrum ones: it is the single most
    # useful piece of context for reading a hit, and it is cheap once organism scores exist.
    up_named = activity[(activity["organism"].astype(str) != "")
                        & (activity["direction"] == "higher")]
    all_orgs = organism_scores(ranks, up_named)
    scored["spectrum_breadth"] = (all_orgs >= BREADTH_PERCENTILE).sum(axis=1).to_numpy()
    for organism in all_orgs.columns:
        scored[f"org_{organism.replace(' ', '_')}"] = all_orgs[organism].to_numpy()

    print(f"  scoring: {MODE_LABELS[mode]}")

    # Eligibility: STEP 1 and, if asked for, the older novelty preset. Applied to the whole library
    # AFTER scoring and BEFORE the pool cut, so ranks are unchanged and a compound's score never
    # depends on which filter is active — only whether it can be picked.
    if entry_route is not None:
        scored["route"] = entry_route.to_numpy()
    gates = [(n, m) for n, m in (("STEP 1", step1), (f"novelty '{novelty_preset}'", novelty),
                                 ("track entry gate", entry)) if m is not None]
    for name, gate in gates:
        eligible = int(gate.sum())
        print(
            f"  {name}: {len(scored) - eligible:,} of {len(scored):,} compounds excluded, "
            f"{eligible:,} eligible ({eligible / len(scored):.1%})"
        )
    if gates:
        combined = gates[0][1]
        for _, gate in gates[1:]:
            combined = combined & gate
        if len(gates) > 1:
            print(f"  combined eligibility: {int(combined.sum()):,} compounds")
        scored = scored[combined.to_numpy()]
        if "route" in scored.columns:
            counts = scored["route"].value_counts().to_dict()
            print(
                "  entry routes: "
                + ", ".join(f"{k} {v:,}" for k, v in sorted(counts.items()))
            )
        if len(scored) < pool_size:
            print(
                f"  WARNING: only {len(scored):,} compounds survive the filters, "
                f"fewer than the requested pool of {pool_size:,}."
            )

    pool = scored.nlargest(pool_size, "recipe_score").copy()
    # Position in the RAW library, which is what the catalogue is ordered by. Valid only for chunks
    # standardization left intact; elsewhere it is left NA so no wrong ID can be written.
    pool["catalogue_row"] = [
        c * MOLPORT_CHUNK_SIZE + r if c in clean else pd.NA
        for c, r in zip(pool["chunk"], pool["row"])
    ]

    # SMILES and the carried annotation columns are read only for the pool, not the whole library.
    # Every antibiotic-resemblance column rides along so the novelty filter stays auditable in the
    # deliverable, whatever the recipe scored.
    carried = cfg[cfg["role"].isin(CARRIED_ROLES)]
    carried_keys = [k for k in carried["column_key"].unique() if k not in scored.columns]
    pool_rows = read_rows_for_pool(parts, ["input"] + carried_keys, pool)
    pool = pool.join(pool_rows, on=["chunk", "row"])

    pool["murcko_scaffold"] = murcko_scaffolds(pool["input"])
    # Counted the way scaffold_pick consumes them: each acyclic compound is its own group, so this
    # is the number of slots the pick actually has available.
    n_acyclic = int((pool["murcko_scaffold"] == "").sum())
    n_scaffolds = pool.loc[pool["murcko_scaffold"] != "", "murcko_scaffold"].nunique() + n_acyclic
    print(
        f"  pool: {len(pool):,} compounds, {n_scaffolds:,} distinct Murcko scaffolds"
        + (f" ({n_acyclic} acyclic, each its own)" if n_acyclic else "")
    )

    # n_select <= 0 means "no pick": write the whole eligible pool, ranked. Used while compounds
    # are still being accumulated across tracks and the final slate has not been chosen.
    if n_select <= 0:
        selection = pool.sort_values("recipe_score", ascending=False).copy()
        print(f"  no diversity pick (--n-select 0): writing all {len(selection):,} eligible")
    else:
        selection = scaffold_pick(pool, n_select).copy()
    if 0 < n_select and len(selection) < n_select:
        print(
            f"  NOTE: only {len(selection)} of the requested {n_select} compounds — the pool ran "
            f"out of distinct scaffolds. Raise --pool-size."
        )
    selection.insert(0, "rank", range(1, len(selection) + 1))
    n_no_id = 0
    if catalogue is not None:
        ids = [
            catalogue["collection_id"].iloc[int(pos)] if pd.notna(pos) else ""
            for pos in selection["catalogue_row"]
        ]
        selection.insert(1, "molport_id", ids)
        n_no_id = int((selection["molport_id"] == "").sum())
        if n_no_id:
            plural = "compound sits" if n_no_id == 1 else "compounds sit"
            print(
                f"  NOTE: {n_no_id} selected {plural} in a chunk where standardization dropped "
                f"molecules, so the MolPort ID is left blank rather than guessed."
            )
    internal = internal_similarity(selection["input"])
    print(
        f"  selected: {len(selection)} compounds"
        + (f", median pairwise Tanimoto {internal:.3f}" if internal is not None else "")
    )
    if internal is not None and internal >= ONE_SERIES_TANIMOTO:
        print(
            f"  WARNING: median pairwise Tanimoto {internal:.3f} — this selection is likely ONE "
            f"chemical series despite having distinct Murcko scaffolds."
        )

    front = ["rank", "molport_id", "input", "murcko_scaffold", "route", "recipe_score",
             "catalogue_row"]
    front = [c for c in front if c in selection.columns]
    selection = selection[front + [c for c in selection.columns if c not in front]]

    summary = {
        "recipe": recipe,
        "label": label,
        "scoring": mode,
        "n_scored_columns": len(spec),
        "n_scored_models": int(spec["model_id"].nunique()),
        "n_organisms": len(organisms),
        "organisms": ";".join(organisms),
        "spectrum_breadth_selected_median": float(selection["spectrum_breadth"].median()),
        "n_carried_columns": len(carried),
        "library_size": len(scored),
        "pool_size": len(pool),
        "pool_scaffolds": n_scaffolds,
        "n_selected": len(selection),
        "n_without_molport_id": n_no_id,
        "step1_applied": step1 is not None,
        "step1_survivors": None if step1 is None else int(step1.sum()),
        "step1_excluded_library": None if step1 is None else int((~step1).sum()),
        "entry_gate_applied": entry is not None,
        "entry_gate_eligible_library": None if entry is None else int(entry.sum()),
        # Every route present, e.g. "chembl:19471;collins:556;gneprop:318;chembl+collins:6".
        "route_counts_selected": (
            None if "route" not in selection.columns
            else ";".join(f"{k}:{v}" for k, v in selection["route"].value_counts().items())
        ),
        "novelty_preset": novelty_preset,
        "novelty_excluded_library": novelty_removed.get("_total", 0),
        "selection_median_tanimoto": None if internal is None else round(internal, 4),
        "score_median_library": round(float(scored["recipe_score"].median()), 6),
        "score_min_selected": round(float(selection["recipe_score"].min()), 6),
        "score_max_selected": round(float(selection["recipe_score"].max()), 6),
    }

    for name, column in ABX_DIAGNOSTICS.items():
        if column in selection.columns:
            summary[f"{name}_selected_median"] = round(float(selection[column].median()), 4)
        if name in abx_library:
            summary[f"{name}_library_median"] = abx_library[name]
    return selection, summary


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--recipes",
        default="tree",
        help="'tree' (default): the 2026-12-08 selection tree, steps a to f, and its three "
             "leaves. Otherwise comma-separated older recipes, or 'all' for every recipe in the "
             "blocks config.",
    )
    parser.add_argument("--pool-size", type=int, default=DEFAULT_POOL_SIZE)
    parser.add_argument("--n-select", type=int, default=DEFAULT_N_SELECT)

    # STEP 1, the pre-filter shared by the older recipes. ON by default. Not used by the tree.
    parser.add_argument(
        "--no-step1",
        action="store_true",
        help="Older recipes only: disable the shared STEP 1 pre-filter (step a plus the four "
             "antibiotic rows of step d). ON by default.",
    )

    # Antibiotic-novelty filter. This PRE-DATES STEP 1, whose antibiotic axis supersedes it, so
    # it now defaults to none: leaving "strong" on would double-filter and change the pool the
    # user signed off. Its one remaining use is the four structural motifs STEP 1 omits — pass
    # --novelty strong to also exclude the 1,318 beta-lactam-motif compounds STEP 1 lets through.
    parser.add_argument(
        "--novelty",
        choices=list(NOVELTY_PRESETS) + ["none"],
        default="none",
        help="Antibiotic-novelty filter strength. Every preset excludes is_sim_known_ab, any "
             "AntibioticDB neighbour within Tanimoto 0.5, and beta-lactam/fluoroquinolone/"
             "nitrofuran/carbapenem motifs. moderate: abx_score<=0.50. strong (default): "
             "abx_score<=0.25 and no neighbour even at Tanimoto 0.3. maximum: abx_score<=0.121. "
             "none: no filtering, selections will be dominated by known antibiotics.",
    )
    args = parser.parse_args()

    blocks = load_recipe_blocks()
    known = list(dict.fromkeys(blocks["recipe"]))
    tree = args.recipes.strip() == "tree"
    if tree:
        recipes = []
    elif args.recipes.strip() == "all":
        recipes = known
    else:
        recipes = [r.strip() for r in args.recipes.split(",") if r.strip()]
        unknown = [r for r in recipes if r not in known]
        if unknown:
            sys.exit(f"Unknown recipes {unknown}. Known: {known}")

    cfg = load_config()
    parts = list_parts()
    counts, clean, covered = survey_parts(parts)
    print(f"Condensed table: {len(parts)} parts, {covered:,} compounds")

    dirty = sorted(set(counts) - clean)
    if dirty:
        lost = sum(expected_raw_rows(c) - counts[c] for c in dirty)
        print(
            f"  {len(dirty)} chunks lost rows to standardization ({lost} compounds): "
            f"{', '.join(str(c) for c in dirty[:10])}{' ...' if len(dirty) > 10 else ''}. "
            f"Compounds there get no MolPort ID."
        )

    if len(parts) < MOLPORT_N_CHUNKS:
        print(
            f"  WARNING: only {len(parts)}/{MOLPORT_N_CHUNKS} chunks are staged. Ranks are "
            f"computed over the staged subset, so this selection is PROVISIONAL."
        )

    catalogue = load_catalogue(covered)
    if catalogue is not None:
        verify_catalogue_alignment(parts, clean, catalogue, CATALOGUE_SAMPLE_PER_PART, RANDOM_SEED)

    abx_library = abx_library_medians(parts)
    if abx_library:
        print(f"  library antibiotic-likeness medians: {abx_library}")

    if tree:
        summaries = run_tree(cfg, blocks, parts, clean, catalogue, abx_library, args.pool_size)
        summary_path = os.path.join(output_dir, "25_tree_summary.csv")
        pd.DataFrame(summaries).to_csv(summary_path, index=False)
        print(f"  -> {summary_path}")
        return

    # STEP 1 first: the shared gate every older recipe draws from. Since 2026-12-08 it is step a
    # (which now includes the CO-ADD toxicity filters) plus the four antibiotic rows of step d.
    if args.no_step1:
        step1, step1_record = None, []
    else:
        step1, step1_record = cascade(library_criteria(parts), LEGACY_STEP1_AXES,
                                      label="STEP 1 survivors")
    if step1 is None:
        print("\n  STEP 1: DISABLED (--no-step1).")
    else:
        print(f"\n  STEP 1 — shared pre-filter, {len(step1):,} compounds in:")
        for r in step1_record:
            if r["criterion"] == "STEP 1 survivors":
                continue
            print(
                f"      {r['axis']:<11}{r['criterion']:<48}"
                f"alone -{r['removes_alone']:>9,}   here -{r['removes_here']:>9,}   "
                f"left {r['remaining']:>9,}"
            )
        kept = int(step1.sum())
        print(
            f"      {'':<11}{'SURVIVORS':<48}"
            f"{'':<12}   {'':<17}   left {kept:>9,} ({kept / len(step1):.2%})"
        )

    novelty, novelty_removed = novelty_mask(parts, args.novelty)
    if novelty is None:
        print("  novelty filter: none (STEP 1's antibiotic axis supersedes it).")
    else:
        rules = NOVELTY_PRESETS[args.novelty]
        print(
            f"  novelty filter '{args.novelty}': abx_score <= {rules['max_abx_score']}, "
            f"AntibioticDB neighbours at Tanimoto 0.5"
            + (" and 0.3" if rules["require_no_t03_neighbour"] else "")
            + " must be 0, no beta-lactam/fluoroquinolone/nitrofuran/carbapenem motif."
        )
        for name, n in novelty_removed.items():
            if name != "_total":
                print(f"      {name}: would remove {n:,} on its own")
        kept = len(novelty) - novelty_removed["_total"]
        print(
            f"      combined: {novelty_removed['_total']:,} excluded, "
            f"{kept:,} eligible ({kept / len(novelty):.1%} of the library)"
        )

    # Track entry gates, each computed once and only when a recipe that uses it was requested.
    gates = {}  # output stem -> (mask, route, record)
    for recipe in recipes:
        if recipe not in ENTRY_GATES:
            continue
        label, gate_fn, stem = ENTRY_GATES[recipe]
        if stem in gates:
            continue
        mask, route, record, uncovered = gate_fn(parts)
        if uncovered is not None and step1 is not None:
            # EU-OS / CO-ADD now cover the whole library; a gap means the model returned no
            # value for that compound. Reported, not silently dropped.
            gap = int((uncovered & step1).sum())
            if gap:
                print(f"  NOTE: {label}: {gap:,} compounds in the STEP 1 pool lack an EU-OS / "
                      f"CO-ADD prediction the narrowing needs.")
        gates[stem] = (mask, route, record)
        print(f"\n  {label} entry gate (union of doors):")
        for r in record:
            print(f"      {r['door']:<12}{r['criterion']:<62}admits {r['admits_library']:>9,}")
        if step1 is not None:
            print(
                f"      {'':<12}{'union AND STEP 1':<62}"
                f"admits {int((mask & step1).sum()):>9,}"
            )

    summaries = []
    for recipe in recipes:
        entry = entry_route = None
        if recipe in ENTRY_GATES:
            entry, entry_route, _ = gates[ENTRY_GATES[recipe][2]]
        selection, summary = run_recipe(
            cfg, blocks, parts, clean, recipe, args.pool_size, args.n_select, catalogue,
            abx_library, step1, step1_record, novelty, args.novelty, novelty_removed,
            entry=entry,
            entry_route=entry_route,
        )
        if selection is None:
            continue
        out_path = os.path.join(output_dir, f"25_{recipe}_selection.csv")
        selection.to_csv(out_path, index=False)
        print(f"  -> {out_path}")
        summaries.append(summary)

    for stem, (_, _, record) in gates.items():
        entry_path = os.path.join(output_dir, f"25_{stem}_entry.csv")
        pd.DataFrame(record).to_csv(entry_path, index=False)
        print(f"\n-> {entry_path}")

    if step1_record:
        step1_path = os.path.join(output_dir, "25_step1_cascade.csv")
        pd.DataFrame(step1_record).to_csv(step1_path, index=False)
        print(f"\n-> {step1_path}")

    if summaries:
        summary_path = os.path.join(output_dir, "25_recipe_summary.csv")
        pd.DataFrame(summaries).to_csv(summary_path, index=False)
        print(f"\n-> {summary_path}")
        table = pd.DataFrame(summaries)
        shown = ["recipe", "scoring", "n_organisms", "n_scored_models", "pool_scaffolds",
                 "n_selected", "spectrum_breadth_selected_median",
                 "selection_median_tanimoto", "abx_score_selected_median"]
        print(table[[c for c in shown if c in table.columns]].to_string(index=False))
        print(
            "\nAntibiotic-likeness: the novelty filter excludes rediscoveries before the pick; "
            "compare each *_selected_median with "
            "its *_library_median to see whether a recipe is rediscovering known antibiotics."
        )


if __name__ == "__main__":
    main()

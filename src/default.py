# Project-wide random seed for any stochastic step (sampling, jitter, splits).
RANDOM_SEED = 42
# Label shuffles behind permutation chance baselines (e.g. the step-05 exclusive-hit own-model rank).
CHANCE_PERMUTATIONS = 1000

AIRTABLE_SHARE_URL = (
    "https://airtable.com/appR6ZwgLgG8RTdoU/shr7scXQV3UYqnM6Q/tblAfOWRbA7bI1VTB"
)
AIRTABLE_BASE_ID = "appR6ZwgLgG8RTdoU"
AIRTABLE_VIEW_ID = "viwy0inGR1xv2Tpfe"

# The Airtable metadata is FROZEN at this snapshot. Every consumer loads the dated file named by
# AIRTABLE_METADATA_FILE (via airtable_utils.load_airtable_metadata), so the analysis cannot drift
# when the live base changes. The snapshot is committed to git in config/, so every clone has it.
# To refresh: set the date here BY HAND to TODAY and re-run 00_download_data.py, which downloads
# config/airtable_metadata_{YYYYMMDD}.csv. Script 00 refuses to download a snapshot for any other
# date, so a missing file can never be silently replaced by a later state of Airtable. Older
# snapshots are kept outside the repo.
#
# The shared view excludes models with Status "Archived", so an archived model disappears from the
# export entirely rather than showing up with a changed Status.
#
# History:
#   2026-08-12  re-snapshotted after fixing an NA-coercion bug that blanked the literal License
#               value `None`; earlier dated files carry that defect.
#   2026-08-15  hand-revised catalogue (descriptions, Task/Subtask, Biomedical Area, Target
#               Organism, License, Publication Type/Year). Formerly `airtable_metadata_manual.csv`,
#               renamed to `airtable_metadata_20260815.csv` on 2026-11-09. The revisions have
#               since been synced back to Airtable.
#   2026-10-01  fresh pull (237 models), kept as a reference copy.
#   2026-11-09  fresh pull; the manual file is retired and the filename is derived from the date again.
#   2026-11-30  fresh pull for the clean re-run from scratch (eosvc data/ and output/ emptied, Isaura
#               updated).
#   2026-12-06  fresh pull. Source of truth from here on; older snapshots are kept outside the repo.
AIRTABLE_SNAPSHOT_DATE = "2026-12-06"
AIRTABLE_METADATA_FILE = (
    f"airtable_metadata_{AIRTABLE_SNAPSHOT_DATE.replace('-', '')}.csv"
)

# Status values treated as another status when the snapshot is LOADED (the raw file keeps
# Airtable's value). "In maintenance" models are counted as Ready because they are being fixed as
# part of this work, so they belong in the catalogue analysed here.
AIRTABLE_STATUS_REMAP = {"In maintenance": "Ready"}

REFERENCE_LIBRARY_URL = (
    "https://raw.githubusercontent.com/ersilia-os/"
    "ersilia-model-hub-maintained-inputs/main/inputs/reference_library_smiles.csv"
)

DRUGBANK_URL = (
    "https://raw.githubusercontent.com/ersilia-os/"
    "sars-cov-2-chemspace/refs/heads/main/data/drugbank_smiles.csv"
)

# Each model's output-column table (name, type, direction, description of every endpoint), read
# from its GitHub repo at the exact release tag the Airtable snapshot lists.
RUN_COLUMNS_URL = (
    "https://raw.githubusercontent.com/ersilia-os/"
    "{model_id}/{tag}/model/framework/columns/run_columns.csv"
)
RUN_COLUMNS_HEADER = ["name", "type", "direction", "description"]

# Each ChEMBL/PubChem pathogen model (config/pathogens_of_interest.csv) publishes model/checkpoints/reports.csv:
# one row per sub-model, mapping its internal training name (original_name, e.g. SP_0002) to its public output
# column (model_name, e.g. chembl_single_point_3) with its training sizes and cross-validation AUROC. The public
# numbering is NOT the internal one (chembl-antimicrobial-models 18b_update_ersilia_model.assign_public_names),
# so any join between the two goes through this file. Staged by 00_download_data.py at the snapshot release.
HUB_REPORTS_URL = (
    "https://raw.githubusercontent.com/ersilia-os/"
    "{model_id}/{tag}/model/checkpoints/reports.csv"
)
HUB_REPORTS_SUBDIR = "hub_reports"  # under data/raw/chembl_model_reports/

# LazyQSAR release benchmarked in the x03 supplementary figure (panels b and c): the folder of
# ersilia-ml-benchmark's published results (output/lazyqsar/{version}/all_results.csv in eosvc-public)
# that 00_download_data.py stages. v3.9.0 (polaris data source) uploaded 2026-12-07.
LAZYQSAR_VERSION = "v3.9.0"

# Polaris leaderboard reference scores (best score and official metric per benchmark) for the LazyQSAR
# benchmark plot, taken from ersilia-ml-benchmark's src/common/defaults.py at a pinned commit (the last one
# that changed it, 2026-08-06). 00_download_data.py parses its `benchmarks` and `metrics` dictionaries as
# literals (nothing is executed) into data/raw/lazyqsar_benchmark/polaris_reference.csv.
MLB_DEFAULTS_URL = (
    "https://raw.githubusercontent.com/ersilia-os/ersilia-ml-benchmark/"
    "6ae8112c61095e72ca6d95dc8fb499d383ed2143/src/common/defaults.py"
)

# Public eosvc bucket, read over HTTPS by 00_download_data.py (Section 1). Each companion repo's
# published data lives under {EOSVC_PUBLIC_URL}/{repo}/{path-within-repo}.
EOSVC_PUBLIC_URL = "https://eosvc-public.s3.amazonaws.com"

COADD_MODEL_ID = "eos3dys"

# Maps each model Subtask to its parent Task, so subtasks can inherit the parent
# task's colour in the metadata figures.
SUBTASK_PARENT = {
    "Activity prediction": "Annotation",
    "Property calculation or prediction": "Annotation",
    "Featurization": "Representation",
    "Projection": "Representation",
    "Similarity search": "Sampling",
    "Generation": "Sampling",
}

# Airtable records each model's container runtime benchmark in five columns, one per input batch
# size. A value of -1 means the benchmark was never run for that model — NOT that it took no time —
# so those rows must be skipped, never treated as a measurement of zero.
RUNTIME_COLUMNS = {
    1: "Computational Performance 1",
    10: "Computational Performance 2",
    100: "Computational Performance 3",
    1_000: "Computational Performance 4",
    10_000: "Computational Performance 5",
}
#: Batch size reported in the paper figure. Changing this changes which models the runtime panel can
#: show at all, because coverage collapses as the batch grows: at 100 molecules it is 131/133
#: Annotation, 59/60 Representation and 13/25 Sampling; at 1,000 it is 125/133, 58/60 and **1/25**.
#: 100 is chosen so generative models appear, and that is the whole reason — at this batch size the
#: median CP3/CP1 ratio is 0.86, i.e. running 100 molecules takes no longer than running 1, so for
#: annotation and representation models the number is dominated by container startup rather than
#: per-molecule work. It is still the wall-clock a user waits for; it is NOT a throughput measure.
RUNTIME_BATCH = 100
RUNTIME_COLUMN = RUNTIME_COLUMNS[RUNTIME_BATCH]

# Automation accounts to exclude from every community count. GitHub's ``type`` field reports all of
# these as "User", so they cannot be filtered programmatically and have to be listed. Note the
# converse trap: matching on the substring "bot" also catches real people (e.g. MuoboTone).
GITHUB_BOT_ACCOUNTS = {
    "dependabot[bot]",
    "github-actions[bot]",
    "model-request-bot[bot]",
    "vercel[bot]",
    "bitnami-bot",
}

# Known duplicate GitHub handles in the Airtable ``Contributor`` field, mapped to the account the
# person actually uses. Applied before any contributor is counted, so the same person is never
# counted twice. This is a data correction, not a display relabelling: without it the distinct
# contributor count is 31 rather than 30.
#   Richioo -> Richiio : one model (2023-12-03) filed under a handle that differs from the same
#                        contributor's other five (2023-08 to 2024-02) by a single character.
# The Airtable record should be corrected upstream; this mapping is the interim fix.
# NOTE (2026-08-04): no current consumer. Script 01 stopped counting Airtable contributors when the
# contributors-over-time panel was dropped, and step 02 counts people from the GitHub API instead.
# Kept as the record of the upstream duplicate, which is still uncorrected; re-apply it in any script
# that counts the Airtable ``Contributor`` field.
CONTRIBUTOR_ALIASES = {
    "Richioo": "Richiio",
}

# Shorter display labels for crowded metadata figure axes.
SUBTASK_DISPLAY = {
    "Property calculation or prediction": "Property prediction",
}

# The Annotation subtask the grouped Biomedical Area donut is built from. Restricting to it is what
# keeps the "Other" bucket honest: `Any` (no disease area) is 26 of the 46 "Property calculation or
# prediction" models but only 6 of the 95 Activity prediction ones (2026-11-30 snapshot), because generic property
# predictors (logP, solubility) have no area to declare.
ACTIVITY_SUBTASK = "Activity prediction"

# Biomedical Area -> one of four groups, for the Figure 1 donut. Signed off 2026-08-02,
# revised 2026-08-07 when the fungal areas were split out of Antimicrobial, extended 2026-08-14 with
# `Leishmaniasis`, and cut to four groups on 2026-12-05 when Antifungal was folded into Other.
#
# Every raw Airtable value must appear here: the counting step raises on an unmapped value rather than
# dropping it, so a new area added upstream fails loudly instead of vanishing from the figure. That
# guard is what caught `Fungal infections` arriving with eos3f8h on the 2026-08-07 snapshot, and
# `Leishmaniasis` arriving on eos60mw in the 2026-08-14 manual revision.
#
# Membership was checked against each model's Target Organism, not inferred from the area name:
#   Peptic ulcer disease  -> eos9eyo, Helicobacter pylori (bacterial, not the NSAID aetiology)
#   Diarrheal diseases    -> all Campylobacter / E. coli, i.e. Gram-negative bacteria
#
# ANTIFUNGAL IS IN OTHER (user decision 2026-12-05). Candidiasis, Mycetoma and Fungal infections
# (Candida albicans: eos3f8h, eos8jx6; Madurella mycetomatis: eos4f95) were their own group from
# 2026-08-07, the smallest at 3 models. They now sit in Other so the donut has four groups. They are
# still NOT in Antimicrobial, so a caption saying "antimicrobial" does not cover antifungal activity.
#
# THREE DELIBERATE STRETCHES, kept because Ersilia's own naming already treats them this way (the
# S. mansoni model's slug is literally `antimicrobial-activity-smansoni`):
#   Malaria         -> Plasmodium falciparum is a PROTOZOAN, inside "antimicrobial" only on the broad
#                      clinical definition.
#   Leishmaniasis   -> Leishmania major is likewise a PROTOZOAN (added 2026-08-14 with the manual
#                      metadata revision, which gave eos60mw/cidalsdb a second area alongside
#                      COVID-19). Grouped with Malaria for exactly the same reason, so the two
#                      protozoal diseases are never split across groups.
#   Schistosomiasis -> Schistosoma mansoni is a multicellular HELMINTH, not a microorganism at all.
# So "antimicrobial" here covers antibacterial, antiprotozoal and antihelminthic activity. Rename the
# group to "Anti-infective" if that still overclaims for a given venue.
#
# KEPT OVER THE THREE-GROUP VERSION (user decision 2026-12-05). PR #8 replaced this with three groups
# (Antibacterial, ADMET, Other) and counted a model spanning groups only once; this definition, with
# a model counted in every group it spans, was restored instead.
#
# `Any` (no area declared) goes to Other rather than being dropped, so the four groups account for
# every Activity prediction model.
BIOAREA_GROUP = {
    "ADMET": "ADMET",
    "Antimicrobial resistance": "Antimicrobial",
    "Tuberculosis": "Antimicrobial",
    "Malaria": "Antimicrobial",
    "Leishmaniasis": "Antimicrobial",
    "Pneumonia": "Antimicrobial",
    "Diarrheal diseases": "Antimicrobial",
    "Gonorrhea": "Antimicrobial",
    "Schistosomiasis": "Antimicrobial",
    "Peptic ulcer disease": "Antimicrobial",
    "Candidiasis": "Other",
    "Mycetoma": "Other",
    "Fungal infections": "Other",
    "COVID-19": "Antiviral",
    "AIDS": "Antiviral",
    "Hepatitis B": "Antiviral",
    "Cancer": "Other",
    "Alzheimer": "Other",
    "Any": "Other",
}

#: Catch-all group, pinned last in the panel however large it gets.
BIOAREA_GROUP_OTHER = "Other"

# The second Biomedical Area donut breaks the Antimicrobial group down by disease (user request
# 2026-12-05): the ANTIMICROBIAL_TOP_N diseases with the most models, by name, and every other
# disease of the group in Other. Counted as the group donut is: distinct models per disease, and a
# model with two diseases is counted in both (17 of 53 models on the 2026-11-30 snapshot, 15 of them
# "Antimicrobial resistance" plus a named disease), so the slices add up to more than the centre.
BIOAREA_ANTIMICROBIAL = "Antimicrobial"
ANTIMICROBIAL_TOP_N = 3
# Legend label for the wedge: "Antimicrobial resistance 35" is wider than the ring the legend has to
# fit under (see DonutPlot in plots_metadata.py). The CSV keeps the full Airtable name.
ANTIMICROBIAL_DISEASE_DISPLAY = {"Antimicrobial resistance": "AMR"}

ERSILIA_MODEL_IDS = {
    "abaumannii": "eos21dr",
    "calbicans": "eos8jx6",
    "campylobacter": "eos7iak",
    "ecoli": "eos5eya",
    "efaecium": "eos81zy",
    "enterobacter": "eos9bpi",
    "hpylori": "eos9eyo",
    "kpneumoniae": "eos6wb7",
    "mtuberculosis": "eos43d6",
    "ngonorrhoeae": "eos5qya",
    "paeruginosa": "eos2e3s",
    "pfalciparum": "eos4an7",
    "saureus": "eos8lcw",
    "smansoni": "eos8v1a",
    "spneumoniae": "eos5q52",
}

# ---------------------------------------------------------------------------
# External-validation step (05): EU OpenScreen + CoAdd
# ---------------------------------------------------------------------------
# Headline prediction column shared by every ChEMBL model prediction CSV.
SCORE_COL = "consensus_score"

# "Shared" organisms = the intersection of our ChEMBL pathogen models with the
# external screening data (organisms that HAVE an EU OpenScreen primary assay and
# a CoAdd reference strain). The remaining ChEMBL-only pathogens are addressed by the
# cross-organism analyses, which read the full config table rather than a fixed list.
SHARED_ORGANISMS = [
    "abaumannii",
    "calbicans",
    "ecoli",
    "efaecium",
    "kpneumoniae",
    "paeruginosa",
    "saureus",
]

# EU OpenScreen organism codes that differ from ours, as {our code: EU OpenScreen code}. Assay
# EOS300080 tests Enterococcus FAECALIS ATCC 29212 (upstream relabelled it from `efaecium` on
# 2026-11-09), but our only Enterococcus model is the E. FAECIUM ChEMBL model eos81zy. The pairing is
# kept (user-directed, 2026-11-09): everything stays keyed by our code `efaecium`, and only the
# EU OpenScreen file names are translated (eval_euopenscreen.euos_file_code).
EUOS_ASSAY_CODE = {"efaecium": "efaecalis"}
# Row labels for step 05 (EU OpenScreen) only — the asterisk is explained by EUOS_LABEL_FOOTNOTE,
# which belongs in the caption of every step-05 figure with an Enterococcus row. CoAdd (step 06) and
# ChEMBL figures keep "Enterococcus faecium": there the organism really is E. faecium.
EUOS_PATHOGEN_LABEL = {"efaecium": "Enterococcus faecalis*"}
EUOS_LABEL_FOOTNOTE = (
    "* EU-OPENSCREEN assay on E. faecalis ATCC 29212 (EOS300080), scored with the "
    "E. faecium model eos81zy."
)

# Hit classes for an EU OpenScreen compound, from how many of the 7 primary assays it hits:
# inactive (0, in every assay where it has a conclusive result), exclusive (1),
# narrow-spectrum (2 to NARROW_MAX_PATHOGENS) and broad-spectrum (more than that).
# The 3-pathogen narrow/broad boundary is a user-set choice, not a fitted value.
NARROW_MAX_PATHOGENS = 3
HIT_CLASSES = ["inactive", "exclusive", "narrow", "broad"]
# The same compounds collapsed to plain activity: active = a hit in one or more of the 7 assays.
ACTIVITY_CLASSES = ["inactive", "active"]

# Step-05 output layout. Every model-based result is leakage-filtered: DEDUP removes every compound
# present in any of the 7 models' ChEMBL training sets. Outputs with no leakage dimension (label-only
# tables, the leakage audit) stay at the top level of the step's output dir.
DEDUP_SUBDIR = "deduplicated"

# CoAdd reference strain per organism that has both a ChEMBL model and CoAdd data — the CoAdd
# analogue of the EU OpenScreen "shared" set, and the organisms step 06 evaluates. This is the
# strain whose binarised file is used as ground truth. Ported from new-modelling/src/default.py
# (coadd config/manual/coadd_strains.csv), plus spneumoniae.
# NOTE: efaecium and spneumoniae have CoAdd data only for MIC (no single-point inhibition file),
# so their inhib_50 evaluation is skipped and logged.
COADD_REF_STRAINS = {
    "abaumannii": "ATCC19606",
    "calbicans": "ATCC90028",
    "ecoli": "ATCC25922",
    "efaecium": "ATCC51559",  # MIC only
    "kpneumoniae": "ATCC700603",
    "paeruginosa": "ATCC27853",
    "saureus": "ATCC43300",
    "spneumoniae": "ATCC700677",  # MIC only
}

# CoAdd ground-truth label columns (precomputed upstream; we only select which
# cutoff column to read, we do NOT re-binarise).
#   inhib_50 = active if >=50% single-point inhibition (matches ChEMBL SP=50%)
#   mic_10   = active if MIC <=10 uM  (matches ChEMBL DR=10 uM)
COADD_INHIB_COL = "inhib_50"
COADD_MIC_COL = "mic_10"
# Endpoint label -> (binarised subdir, label column). Both are evaluated.
COADD_ENDPOINTS = {
    "inhib_50": ("03_binarised_inhibition", COADD_INHIB_COL),
    "mic_10": ("05_binarised_mic", COADD_MIC_COL),
}

# Endpoint backing the cross-organism hit-set analyses of step 06 (overlap, promiscuity,
# exclusivity). inhib_50 is the CoAdd counterpart of the EU OpenScreen primary screen: ~81,600
# compounds tested per organism against ~4,500 for mic_10, so it is the only endpoint with enough
# actives to split by promiscuity. Only the 6 organisms with an inhibition file take part —
# efaecium and spneumoniae are MIC-only (see COADD_REF_STRAINS).
COADD_HITSET_ENDPOINT = "inhib_50"

# ---------------------------------------------------------------------------
# Score matrices and their analyses (steps 07-09)
# ---------------------------------------------------------------------------
# Isaura predictions on the shared reference library, staged by 00_download_data.py as
# data/processed/<subdir>/{model_id}_{vMajor}.csv: every Ready Annotation model plus
# EXTRA_ISAURA_MODELS. Every file shares the join columns `key` (compound hash) and `input`
# (SMILES); output columns are model-specific.
ISAURA_PREDS_SUBDIR = "isaura_preds_ref_library"

# Endpoint-correlation analysis. Each endpoint of the numeric Annotation and Projection models is
# cached as one .npy file (reference-library order) under data/processed/<subdir>/. Only
# endpoints whose run_columns `type` is one of ENDPOINT_NUMERIC_TYPES are used; text endpoints
# have no numerical correlation.
ISAURA_ENDPOINT_CACHE_SUBDIR = "isaura_endpoint_cache"
ENDPOINT_NUMERIC_TYPES = ("float", "integer")

# Model version reset (user decision 2026-12-19): the Model Hub relabelled the models listed in this
# config file to v1.0.0 by copying their stored Isaura outputs, not by recomputing them. The copies are
# newer than the local CSVs, so step 18 ignores Isaura changes made inside the window (UTC; start
# inclusive, end exclusive) for these models, and keeps a local CSV the reset removed from Isaura
# (eos8fth). A later change in Isaura still marks the CSV as stale.
VERSION_RESET_FILE = "model_version_reset_20261217.csv"
VERSION_RESET_WINDOW = ("2026-12-17", "2026-12-20")

# Rows read per chunk when filtering the large prediction files (one is 15.9 GB / 619 columns).
CORR_CHUNK_SIZE = 200_000

# Row-wise normalization (eval_correlations.row_normalize): a compound whose profile norm falls
# below this divides to inf/NaN. Not a data filter — such rows are counted and reported, never
# dropped or clipped; the value only sets what counts as "degenerate" for that warning.
ROW_NORM_EPS = 1e-12

# Endpoint-type classification used by tools/build_endpoint_selection_template.py when generating
# the reviewable template for config/endpoint_selection.csv, stratifying by whether an output
# column measures membrane PERMEABILITY/uptake/efflux/accumulation rather than direct
# antimicrobial/antiparasitic ACTIVITY (potency). The Airtable "Permeability" Tag alone under-counts
# this (only 5 of 11 permeability-type models carry that exact tag — e.g. "Efflux susceptibility in
# gram-negative bacteria" and "Entry-way rules (eNTRy) for gram-negative bacteria" are tagged only
# "Antimicrobial activity"), so this case-insensitive regex is matched over Title + Tag +
# Interpretation together: a hit means "permeability", otherwise "activity". Verified to reproduce
# the same 11 permeability / 25 activity split as a manual title-by-title read, with the matched
# evidence written out for review. Advisory only — the curated CSV is the source of truth.
ENDPOINT_TYPE_REGEX = r"permea|retain|accumulat|entry|efflux"

# ---------------------------------------------------------------------------
# Reference-library projection step (10)
# ---------------------------------------------------------------------------
# eos1klk (Task=Representation, Subtask=Projection) computes four 2D layouts of the SAME
# ~1.35M-compound reference library staged by 00_download_data.py — one output column pair
# ({method}_x, {method}_y) per method. Its Task is not "Annotation", so it is listed in
# EXTRA_ISAURA_MODELS below for 00_download_data.py to fetch.
PROJECTION_MODEL_ID = "eos1klk"
PROJECTION_METHODS = ["pca", "umap", "tsne", "tmap"]

# ---------------------------------------------------------------------------
# Basic physicochemical descriptors (step 08)
# ---------------------------------------------------------------------------
# eos4djh (datamol-basic-descriptors, Task=Representation, Subtask=Featurization) computes 22
# basic descriptors — molecular weight, cLogP, H-bond donors/acceptors, ring and atom counts —
# over the same reference library. These are deterministic RDKit-family calculations wrapped in
# the Datamol API, not predictions, so they carry no training set and no leakage dimension.
# Like PROJECTION_MODEL_ID above, its Task is not "Annotation", so it is listed in
# EXTRA_ISAURA_MODELS below.
PHYSCHEM_MODEL_ID = "eos4djh"

# The other six Ready Projection models of the 2026-11-30 snapshot (Task=Representation, so
# 00_download_data.py would otherwise skip them). Together with PROJECTION_MODEL_ID they are all
# seven Projection models; the endpoint-correlation analysis uses their output columns. Listed
# explicitly, not derived from the snapshot: re-check this list whenever AIRTABLE_SNAPSHOT_DATE
# is moved.
OTHER_PROJECTION_MODEL_IDS = [
    "eos19dk",
    "eos26a4",
    "eos2db3",
    "eos45di",
    "eos8ub5",
    "eos9gg2",
]

# Non-Annotation models whose Isaura predictions the pipeline also needs. 00_download_data.py
# fetches them together with the Ready Annotation models, version taken from the snapshot.
EXTRA_ISAURA_MODELS = [
    PHYSCHEM_MODEL_ID,
    PROJECTION_MODEL_ID,
    *OTHER_PROJECTION_MODEL_IDS,
]

# Reference-library predictions taken at another major version than the snapshot's, because Isaura has
# none at the snapshot version yet: model id -> major version. Used only for the reference library
# (00_download_data.py stage 5, 18_endpoint_cache.py); other libraries keep the snapshot version.
# Empty since 2026-12-08: eos7ye0 (ChemFH) was read at v2 until its v3 reached Isaura that day.
REFLIB_VERSION_OVERRIDES: dict[str, str] = {}

# Grid resolution (bins x bins) each projection is reduced to before plotting — a display
# resolution, not a data filter. 60 keeps a 15-pathogen small-multiples panel (~30x30 mm each)
# legible without over-resolving past what that panel size can show. Revisable.
PROJECTION_BINS = 60

# Number of highest-scoring compounds highlighted per pathogen, on top of the silver full-library
# density background. A user-directed value (not a fitted cutoff): the figure shows each
# pathogen's top PROJECTION_TOP_N compounds by consensus_score, ranked, rather than a score
# threshold — so it never needs a threshold sign-off, only a count.
PROJECTION_TOP_N = 1000

# ---------------------------------------------------------------------------
# Step 16 — toxicity endpoints projected onto the same reference-library layout.
# Only UMAP of the four PROJECTION_METHODS is drawn: 24 endpoint panels at four methods each
# would be 96 panels for no added insight, and UMAP is the layout the pathogen figures are read
# from. Revisable — the step-16 engine takes the method as an argument.
TOX_PROJECTION_METHOD = "umap"

# Column-name prefix for the step-16 cytotoxicity table, matching the
# {prefix}__{model_id}__{column_name} convention shared with the bioactivity matrix
# (build_named_library_matrix in eval_correlations) and antibiotic resemblance.
TOX_PREFIX = "cytotox"

# Every selected endpoint in config/cytotoxicity_models.csv is ranked HIGHEST-FIRST to define
# "most toxic". For the 23 classification endpoints this is the predicted probability of the
# toxic/active class, so it is direct. ld50_zhu is the one regression endpoint: eos7m30 emits it
# in log(1/(mol/kg)) units, where the reciprocal inverts the dose scale, so a HIGHER value is a
# LOWER LD50 and therefore MORE acutely toxic. The eos7m30 column metadata labels this endpoint
# `direction: low`, which describes the underlying LD50 dose rather than the transformed value it
# actually emits; user-confirmed to rank it highest-first like the rest. Corroborated by its
# positive Spearman correlation (+0.21 to +0.30) with all six independently-trained cytotoxicity
# models (eos42ez x3, eos3le9 x2, eos3dys) on a 150k-compound sample.
TOX_RANK_DESCENDING = True

# ---------------------------------------------------------------------------
# Step 11 — which physchem descriptors get a UMAP panel
# ---------------------------------------------------------------------------
# Three of the 22 descriptors are drawn on the shared library UMAP (user-directed, 2026-08-07). The
# other 19 are summarised by their distributions only.
#
# READ THESE PANELS DIFFERENTLY FROM THE ABX AND TOXICITY ONES. There, top-N marks a SELECTED set —
# "the 1000 most antibiotic-like compounds" is a meaningful group. Here the descriptors are
# continuous and unimodal over the library, so the top 1000 is simply the **extreme tail**: the 1000
# heaviest molecules, the 1000 most polar, the 1000 most lipophilic. The panel shows where that tail
# sits in chemical space, which is a weaker claim than "these compounds were picked out", and a
# caption must not present it as a hit set.
#
# "Top" means HIGHEST value for all three. config/physchem_models.csv deliberately has no
# `direction` column — no descriptor has a better end — so this is a ranking convention, not a
# judgement about which end is desirable.
PHYSCHEM_PROJECTION_ENDPOINTS = ("mw", "tpsa", "clogp")
PHYSCHEM_PREFIX = "physchem"

# ---------------------------------------------------------------------------
# Step 14 — pathogen top-1000 x eos19mt antibiotic-class Fisher enrichment.
#
# For each pathogen and each of eos19mt's antibiotic structural classes, tests whether being in
# the pathogen's top PROJECTION_TOP_N (by consensus_score, from step 13) is associated with
# belonging to that class (value > 0), via scipy.stats.fisher_exact over the full reference
# library. Scoped to eos19mt only (config/antibiotic_resemblance.csv's model_id == eos19mt rows,
# 38 classes) rather than the mixed multi-model set the earlier Jaccard-overlap version used.
ABX_ENRICHMENT_MODEL_ID = "eos19mt"

# One-sided: the question asked is "enriched", not "enriched or depleted". A cell where the top-N
# is significantly DEPLETED of a class reads as non-significant here rather than as its own
# finding — user-directed, since "enrichment" was the literal ask.
ABX_ENRICHMENT_ALTERNATIVE = "greater"

# The heatmap colours log2(odds ratio), diverging around 0 (odds ratio == 1, no association).
# Some cells are exactly 0 or infinite — e.g. a class with a single non-zero compound
# library-wide is either entirely inside or entirely outside a pathogen's top-N — which would
# otherwise blow out a linear colour scale. Clipped at this bound for COLOUR only; the printed
# cell text and the CSVs always carry the true (possibly 0/inf) odds ratio.
ABX_ENRICHMENT_LOG2OR_CAP = 10

# Conventional significance bands for the heatmap's asterisk annotation, evaluated on the RAW
# (unadjusted) per-cell p-value — a display convenience, not a claim that multiplicity is
# accounted for. The long-format CSV also carries a Benjamini-Hochberg-adjusted column for that.
ABX_ENRICHMENT_SIG_THRESHOLDS = (0.05, 0.01, 0.001)

# ---------------------------------------------------------------------------
# Step 11 — property/resemblance columns as predictors of pathogen activity.
#
# Each activity endpoint (the selected == "Yes" rows of config/endpoint_selection.csv, all of
# them direction == "higher") is binarized into a two-class target: its ACTIVITY_BINARIZE_TOP_N
# highest-scoring compounds are the positive class, every remaining compound is negative. A
# user-directed RANK cutoff on a fixed count, not a score threshold — so no score value is ever
# chosen or reviewed, and prevalence is a constant across all targets.
#
# Deliberately a SEPARATE constant from PROJECTION_TOP_N despite sharing the value 1000: that one
# picks how many points a projection figure draws, this one defines the positive class of a
# classification target. They answer to different reviews and should be free to diverge.
ACTIVITY_BINARIZE_TOP_N = 1000

# The three predictor blocks, in figure order. Each is one column-name prefix of the
# {family}__{model_id}__{column_name} convention, and each gets its own step-11 figure — 101
# predictors on a single shared x-axis would leave ~1.8 mm per category at the 180 mm print width.
PREDICTOR_FAMILIES = ["physchem", "cytotox", "abx"]

# Metric per predictor, selected from the predictor's own value type (resolved on the FULL column,
# never a subsample):
#   continuous -> AUROC             ranks the predictor against the binary target
#   binary     -> balanced accuracy AUROC of a two-valued score is a degenerate single-operating-
#                 point measure, so the standard imbalanced-data pairing is used instead
# Both share a 0.5 chance baseline, which is the only reason the two can sit on one y-axis.
PREDICTOR_METRICS = {"continuous": "auroc", "binary": "balanced_accuracy"}
PREDICTOR_CHANCE_LEVEL = 0.5

# ---------------------------------------------------------------------------
# Steps 09/12, pathogen-subset variant — the activity endpoints of the 15 pathogens of interest only,
# with each ChEMBL antimicrobial model reduced to its single consensus column.
#
# Those models contribute up to 52 highly correlated sub-endpoints each (one per source ChEMBL/
# PubChem assay), which dominate any pooled view by sheer count. Where the model publishes a
# CONSENSUS_COLUMN, that one column is its headline score and the sub-endpoints are collapsed into
# it; where it does not (a model with a single sub-model never had anything to take a consensus
# over — campylobacter/eos7iak, hpylori/eos9eyo, ngonorrhoeae/eos5qya), its endpoints are kept as
# they are. The rule is applied per (model_id, organism), not per model, because eos3dys spans six
# organisms. This cuts 214 endpoints to 59 across the 15 pathogens.
CONSENSUS_COLUMN = "consensus_score"

# NOTE (2026-08-07): PATHOGEN_ORGANISM_ALIASES removed. It existed because
# config/pathogens_of_interest.csv and config/endpoint_selection.csv spelled two organisms
# differently ("Campylobacter" vs "Campylobacter spp", likewise Enterobacter), which also made those
# two fall through _pathogen_code's fallback and be coded `cspp`/`espp` instead of
# `campylobacter`/`enterobacter`. The selection config was aligned to the pathogen config (7 rows),
# so the two now match exactly and every lookup is an exact match.
# Do NOT reintroduce genus-substring matching if they ever diverge again: "Candida albicans" would
# capture "Candida glabrata", and "Streptococcus pneumoniae" would capture S. parasanguinis and
# S. salivarius — all distinct organisms in the curation. Fix the spelling instead.

# The curated 12-predictor subset scored against the pathogen-subset targets (step 11's sixth
# figure): a hand-picked, user-directed shortlist of the 101 property columns, three families in one
# panel. All twelve are continuous, so the whole panel is AUROC on one scale — unlike the per-family
# figures, where the abx block mixes AUROC and balanced accuracy.
#   physchem : the three descriptors a medicinal chemist reads first
#   cytotox  : the six direct cell-viability readouts (the Tox21/ADMET panels are left out)
#   abx      : the learned antibiotic-likeness score plus the two 0.5-cutoff similarity counts
# Keyed by family so the figure can colour by it; values are the bare column_name, resolved against
# the {family}__{model_id}__{column_name} names at read time so a model version bump needs no edit.
CURATED_PREDICTORS = {
    "physchem": ["mw", "tpsa", "clogp"],
    "cytotox": [
        "cytotoxicity_hepg2",
        "cytotoxicity_hskmc",
        "cytotoxicity_imr90",
        "cytotoxicity_ic50",
        "ic50_hepg2_72h_5um_rank",
        "ic50_hepg2_72h_10um_rank",
    ],
    "abx": ["abx_score", "num_sim_0_5_all", "num_sim_0_5_subset"],
}

# Family -> hue for that panel. Three well-separated hues; the legend is only three entries, so
# colour is a genuine primary encoding here rather than the secondary cue it has to be at 15 groups.
CURATED_FAMILY_HUES = {"physchem": "turquoise", "cytotox": "crimson", "abx": "cobalt"}

# ---------------------------------------------------------------------------
# Step 10 — the AUROC matrix (predictors x pathogen activity endpoints).
#
# organism_class has no natural order, so the axis order is DECLARED here: the three bacterial
# classes together first, then the eukaryotic pathogens roughly by cell complexity. This is a
# display choice and not a claim about the organisms — change the list to reorder the figure.
# Every organism_class value present in the curation must appear, or the ordering step raises
# rather than silently dropping a block of endpoints off the end of the axis.
ORGANISM_CLASS_ORDER = [
    "Gram-negative bacteria",
    "Gram-positive bacteria",
    "Mycobacteria (acid-fast)",
    "Fungi",
    "Protozoa",
    "Helminths",
]

# Discrete AUROC bins, 0.1 wide, running 0.2 -> 1.0 and CENTRED ON 0.5.
#
# AUROC has a principled neutral: 0.5 is chance. 15 of the 255 cells (5.9%) fall below it, down to
# 0.405 — those predictors rank actives BELOW inactives, which is real signal with a direction, not
# absence of signal. An earlier version clipped everything under 0.5 into one grey bin, which erased
# that. The floor of 0.2 was set when the matrix minimum was 0.262; nothing is clipped.
AUROC_MATRIX_BINS = [0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9, 1.0]

# The value the diverging colour scale pivots on. Cells near it render near-white, so "no better than
# chance" reads as visually empty, and the two directions get opposite hues.
AUROC_MATRIX_CENTER = 0.5

# stylia's NPG DIVERGING colormap, reversed so it runs cool -> warm: cobalt (blue) below chance,
# near-white at chance, crimson (red) above. A diverging map is the right family here precisely
# BECAUSE 0.5 is a meaningful midpoint with data on both sides — it is the wrong choice for a
# quantity with no natural centre, where the pale middle would land on an arbitrary value.
#
# This replaced, in order: a SpectralColormap("npg") ramp (hues carry no rank — magenta vs blue vs
# red gives a reader no way to tell high from low) and a monotonic ContinuousColormap("plum") ramp
# (correctly ordered but visually poor). The arms are asymmetric (0.2-0.5 below chance, 0.5-1.0 above), so
# the bins are mapped through a two-slope normalisation that pins 0.5 to the colormap's centre —
# without it the white point would drift off chance and the figure would imply a neutral at 0.6.
AUROC_MATRIX_CMAP = "crimson_cobalt"

# The raw columns each merged predictor below is built from (2026-09-02, user-directed
# simplification). Not predictors in their own right any more — just the inputs to
# `eval_auroc_matrix.merged_predictor_scores`, which percentile-ranks each one (over the full
# library, or the row-masked subset for step 10's non-abx section) and sums them per compound.
# `physchem` (mw/clogp/tpsa) is not here — it was dropped from the matrix entirely, not merged.
MERGED_PREDICTOR_GROUPS = {
    "cytotox": [
        "cytotoxicity_ic50",  # eos3dys
        "ic50_hepg2_72h_5um_rank",
        "ic50_hepg2_72h_10um_rank",  # eos3le9
        "cytotoxicity_hepg2",
        "cytotoxicity_hskmc",
        "cytotoxicity_imr90",
    ],  # eos42ez
    "abx": ["abx_score", "num_sim_0_5_all", "num_sim_0_5_subset"],
}

# SUM, not mean: purely a display-magnitude choice, not a scientific one. Both are a monotone rescale
# of each other (mean = sum / n_columns for a fixed n), so ranking, AUROC and top-N selection on the
# merged column come out byte-identical either way — nothing downstream depends on which is used.
PREDICTOR_MERGE_AGG = "sum"

# Column blocks of the matrix, in x-axis order: (block label, family, [column_name, ...]).
# The bioactivity block is not listed — it is the 59 activity endpoints, ordered separately.
# Each property family is now the SINGLE rank-sum column merged_predictor_scores produces (see
# MERGED_PREDICTOR_GROUPS above) — 12 raw columns (6 cytotox + 3 abx + 3 physchem) collapsed to 2
# (2026-09-02, user-directed). physchem is dropped, not merged: mw/clogp/tpsa measure different
# things from each other and from "how cytotoxic/antibiotic-like", so summing their ranks together
# would not be a meaningful quantity the way a within-family sum is.
AUROC_MATRIX_BLOCKS = [
    ("cytotoxicity", "cytotox", ["rank_sum"]),
    ("abx resemblance", "abx", ["rank_sum"]),
]

# Step 10's per-organism merge: each organism's endpoints are collapsed into ONE score per compound
# before any AUROC is computed, so a pathogen's weight in the figure comes from the pathogen and not
# from how many assays it happens to have (P. falciparum has 13 endpoints, H. pylori has 1).
#
# rank_pct, not zscore: percentile ranks are bounded [0, 1] and robust to outliers and to endpoints
# on unrelated native scales, so no single endpoint dominates an organism's mean. Unbounded z-scores
# would let one long-tailed endpoint carry the 12-endpoint E. coli and 13-endpoint P. falciparum
# aggregates. This is also the scaling step 07's mean-rank section already averages over.
ORGANISM_MERGE_METHOD = "rank_pct"

# Mean, not max or median: a compound must rank well ACROSS an organism's assays rather than in any
# one of them. Max would let a single noisy endpoint set the organism's whole column.
#
# Two consequences that are recorded rather than corrected, both following directly from "merge the
# endpoints currently in the grid":
#   - 5 organisms (Campylobacter, Enterobacter, E. faecium, H. pylori, S. pneumoniae) have exactly
#     ONE endpoint, so nothing is merged and their score IS that endpoint's percentile rank. Their
#     row is not the same kind of quantity as E. coli's.
#   - A ChEMBL `consensus_score` is itself an aggregate over sub-models, so averaging it with
#     individual assay endpoints gives it equal weight to a single assay.
ORGANISM_MERGE_AGG = "mean"

# ---------------------------------------------------------------------------
# Step 10's second view: how many of the row's actives fall in the column's top N.
#
# Different question from the AUROC matrix. AUROC asks "does this predictor RANK the row organism's
# actives highly, across the whole library"; this asks "how many of the row's 1000 actives are among
# the column's own top 1000". A predictor can do the first well without doing the second.
#
# The raw intersection count (0-1000), not Jaccard. Both sets have exactly ACTIVITY_BINARIZE_TOP_N
# members, so Jaccard = i / (2N - i) is a monotone re-expression of the same number and orders the
# matrix identically — the count is simply the one a reader can act on ("724 of the 1000 shared").
# Note the measure is SYMMETRIC, so the bioactivity block is a symmetric matrix, unlike AUROC's.
#
# NON-UNIFORM bins tuned to the distribution: off-diagonal counts run 0-724 with a MEDIAN of 3, and
# two random 1000-compound sets out of 1,355,109 would share ~0.7 by chance. Uniform bins would put
# most of the matrix in one class. The boundary at 1 is the informative one — it separates the 33% of
# cells with NO shared compound at all from those with some. No bin holds more than a third.
OVERLAP_MATRIX_BINS = [0, 1, 10, 25, 50, 100, 200, 400, 750]

# The overlap view was compared at three cutoffs (100 / 1000 / 10000) while the analysis was being
# developed, since how many actives two organisms share depends heavily on where the line is drawn.
# The 100 and 10000 panels were dropped 2026-09-01 (see scripts/README.md's "Pipeline
# reorganization" notes) — the pipeline now draws only ACTIVITY_BINARIZE_TOP_N (1000). No constant
# is kept here for the retired cutoffs; `plots_auroc_matrix.OverlapMatrixPlot` still takes `top_n` as
# a parameter if a comparison figure is ever wanted again.

# SEQUENTIAL, not diverging: unlike AUROC, an overlap count has no meaningful midpoint — its neutral
# is 0, at the end of the scale.
#
# MULTI-HUE, not the plain single-hue cobalt ramp step 08 and the EU OpenScreen validation use
# (user-directed, 2026-08-31: a plain white->cobalt ramp left this scale's mid-to-high bins looking
# nearly identical). This is a deliberate departure from "every set-overlap figure in the paper reads
# on one hue" — step 10's overlap matrices no longer match step 08/05's plain cobalt sequential
# style. Ordered by DECREASING perceptual luminance (amber 0.77 -> turquoise 0.64 -> cobalt 0.45 ->
# periwinkle 0.41, see plotting_utils.spectrum_cmap), so the ramp still darkens monotonically and
# reads unambiguously as a magnitude scale even though hue changes at each stop — unlike a
# qualitative/rainbow map (stylia's SpectralColormap), whose hues carry no rank and were rejected for
# exactly that reason in step 10's AUROC colour history above.
OVERLAP_MATRIX_SPECTRUM = ("amber", "turquoise", "cobalt", "periwinkle")

# The self-overlap diagonal is 1000/1000 by construction while the largest real value is 724, so it is
# BLANKED in the figure (dashed cell) and excluded from the column means. Follows the convention in
# step 08. True values stay in the CSV — blanking is a display choice.
OVERLAP_BLANK_DIAGONAL = True

# ---------------------------------------------------------------------------
# Step 17 — eosquality TRAINING-data scores of the reference library
# ---------------------------------------------------------------------------
# Training sets of the annotation models, placed manually from the Ersilia Drive
# (`training_data_annotation`, generated 2026-10-05) under data/raw/. One folder per model, one
# `<endpoint>.csv` (columns `smiles`, `value`) per output column; `_coverage.csv` says which declared
# endpoints have no file and why.
TRAINING_DATA_SUBDIR = "training_data_annotation"

# Pre-trained eosquality artifacts (`<eos_id>_<vN>_domain.zip`) staged under data/raw/ by 00_download_data.py
# from the eosquality eosvc. Fitted with eosquality 0.3.2 on the Ersilia reference library v0.
EQ_ARTIFACTS_SUBDIR = "eosquality_artifacts"
EQ_ARTIFACTS_VERSION = "0.4.0"

# Models whose pathogen columns were all trained on ONE compound library (user-directed, 2026-12-01): EU OpenScreen
# (eos3f8h, ~100,000 compounds screened against every pathogen) and CO-ADD (eos3dys). Their per-pathogen groups
# have near-identical similarity to training (E. coli / K. pneumoniae / P. aeruginosa of eos3f8h share one
# identical training set), so the step-17 dumbbell shows ONE pooled row per model instead of one per pathogen.
EQ_POOLED_MODELS = ("eos3f8h", "eos3dys")

# Size of the seeded random sample of the reference library that is scored against each training set.
# A sample, not the full 1,355,109 molecules: `eosquality run` costs ~4 s per 1,000 molecules per
# model, i.e. ~1.5 h per model for the whole library. Same size the earlier eosquality run used. The
# sample is IDENTICAL for every model (drawn once with RANDOM_SEED) so groups are directly comparable.
EQ_TRAINING_QUERY_N = 10_000

# ---------------------------------------------------------------------------
# Step 12 — E. coli endpoint map (PCoA of the top-1000 overlap between endpoints)
# ---------------------------------------------------------------------------
# Grey lines join two endpoints that share more than this many of their top ACTIVITY_BINARIZE_TOP_N
# compounds. Two random sets of 1,000 out of 1,355,109 share about 0.7 by chance, so this is far above
# chance (user-directed, 2026-12-02; earlier thresholds were 10, 100 and 300).
ECOLI_MAP_EDGE_MIN = 250
# Two tiers (user-directed): a light grey line above ECOLI_MAP_EDGE_MIN and a darker, slightly heavier one
# above ECOLI_MAP_EDGE_STRONG_MIN. (A third, faint tier above 150 was drawn until 2026-12-02.)
ECOLI_MAP_EDGE_STRONG_MIN = 500
# The lines are gentle arcs, as if drawn by hand: each bows to a random side by a random fraction of its
# length in this range (drawn with RANDOM_SEED, so the figure is reproducible).
ECOLI_MAP_EDGE_BOW = (0.06, 0.22)

# Dot area (points**2) grows with log10(training set size)**ECOLI_MAP_AREA_POWER between
# 10**ECOLI_MAP_LOG_MIN and 10**ECOLI_MAP_LOG_MAX compounds (the data span 814 to 1,981,993). The
# power is above 1 so small training sets read clearly smaller; the size key shows the decades.
ECOLI_MAP_AREA_MIN = 38.0
ECOLI_MAP_AREA_MAX = 1000.0
ECOLI_MAP_LOG_MIN = 2.0
ECOLI_MAP_LOG_MAX = 6.3
ECOLI_MAP_AREA_POWER = 2.0
ECOLI_MAP_SIZE_KEY = (100, 1_000_000)
# The map panel is 45 x 45 mm. Dot diameters, ring widths and gaps are the ones drawn for a 96 mm map
# (the first version of this figure) times this factor, so the 25 dots keep their relative sizes but
# fit the smaller axes.
ECOLI_MAP_DOT_SCALE = 0.5

# ---------------------------------------------------------------------------
# Step 20 — endpoints atlas (layout of every endpoint on a square grid)
# ---------------------------------------------------------------------------
# Pairwise endpoint statistics over the reference library for 2,159 Model Hub endpoints, the slim file of
# step 16c (output/19_endpoint_pairs/). The earlier file, endpoints_correlations.csv (460 endpoints), is no
# longer read.
ATLAS_CORRELATIONS_FILE = "endpoint_pairs_slim.csv.gz"

# Endpoint affinities compared in step 20 (how strongly two endpoints agree across the reference
# library). "spearman" = |Spearman| (global rank agreement); "tail_k<K>" = symmetrised log enrichment
# of the top-K compounds of one endpoint inside the top-K of the other (see
# eval_atlas_layout.load_tail_affinity). K = 1,000 / 10,000 / 100,000 of 1,355,109 compounds.
ATLAS_AFFINITIES = ("spearman", "tail_k10000")  # the slim file holds only these two

# The affinity the atlas is built on (user sign-off 2026-11-30: top-tail enrichment, k = 10,000).
ATLAS_PRIMARY_AFFINITY = "tail_k10000"

# Arrangements: "free" = embedding snapped to the grid, categories ignored; "territories" =
# contiguous country / province blobs (capacity-constrained assignment). A layout is named
# "<affinity>_<arrangement>". Written: territories for every affinity, free for the primary one
# and for spearman (the reference).
ATLAS_FREE_AFFINITIES = ("spearman", "tail_k10000")

# Diagnostics: |rho| lift is reported at grid distances 1..ATLAS_DECAY_MAX_DIST.
ATLAS_DECAY_MAX_DIST = 8

# Curated endpoint -> country / province mapping (model-level rows, endpoint-level overrides).
ATLAS_CATEGORIES_FILE = "atlas_categories.csv"

# Provinces merged after the curated mapping (country, province -> merged_into, with the reason), decided on 2026-12-03 from the
# endpoint affinity between provinces (tools/audit_provinces.py, tools/propose_province_merges.py): a province is merged
# when it is too small to read (< 12 cells) or its tiles agree with a sibling more than with each other.
ATLAS_PROVINCE_MERGES_FILE = "atlas_province_merges.csv"

# Country whose endpoints are kept in the categories table but left off the atlas (currently the
# antivirals and chemical-space projections, user decisions 2026-11-30).
ATLAS_EXCLUDED_COUNTRY = "Excluded"

# Tiles (user decisions 2026-12-01). Every endpoint column on the atlas has a tier 1, 2 or 3 in
# config/atlas_tiers.csv (Ersilia consensus and derived columns are tier 3, individual Ersilia models
# and peer-reviewed pathogen models tier 1) and a weight per tier. Columns that agree across the library
# are clustered into one tile (average linkage, mean top-10,000 affinity inside a cluster at least
# ATLAS_REDUNDANCY_AFFINITY); a column's weight is its tier weight divided by its cluster size, and a tile's
# area on the map is proportional to the summed weight. See src/atlas_tiles.py.
ATLAS_TIERS_FILE = "atlas_tiers.csv"
# 2026-12-15 (user): tiers no longer set the size; every tier weighs 1. The weight is now (model's columns)^-0.5 x
# (1 + 0.25 x paper steps) x the two emphasis factors below, and summary columns are 3 x their model's largest
# column. The per-column endpoint factors (config/atlas_endpoint_factors.csv) are no longer used.
ATLAS_TIER_WEIGHTS = {1: 1, 2: 1, 3: 1}
# Models built by Ersilia (their columns are marked "Individual model built by Ersilia" in config/atlas_tiers.csv).
ATLAS_ERSILIA_REASON = "Individual model built by Ersilia"
ATLAS_ERSILIA_FACTOR = 2.0
# Substructure flags and chemical-class motifs, not predictions: columns with role "flag", plus these whole models.
ATLAS_FLAG_MODELS = ("eos19mt", "eos2xeq")
ATLAS_FLAG_FACTOR = 0.5
# Focus of the paper (user decision 2026-12-16): columns of the anti-infective countries weigh 2x. Replaces the paper-use
# factor (1 + ATLAS_FOOTPRINT_GAIN x analysis steps that name the model), which depended on the paper's own analyses
# and was hard to state in Methods; country areas stay within 2 points of the 2026-12-15 map.
ATLAS_FOCUS_COUNTRIES = ("Antibacterial", "Antifungal", "Antiparasitic")
ATLAS_FOCUS_FACTOR = 2.0
# Model-aware weights (2026-12-03, trial S6 in docs/2026-12-03_atlas_tile_size_and_chemical_space_trials.md): until then a
# model's area followed its number of columns (a 52-column model took 9% of the map, Helminths was a one-cell strip). A column's
# weight is also multiplied by (columns of its model) ** -ATLAS_MODEL_DAMPING (0 = as before, 1 = one share per model) and by
# 1 + ATLAS_FOOTPRINT_GAIN x steps of the paper that name the model (config/atlas_model_footprint.csv, built by
# tools/build_atlas_footprint.py); no tile may hold more than ATLAS_TILE_CAP of the summed weight. 0.25 damping with the same
# cap left the five biggest models at 31.7% of the map (aim: 30% or less; 25.8% at 0.5); values are proposals to review.
ATLAS_FOOTPRINT_FILE = "atlas_model_footprint.csv"
ATLAS_ENDPOINT_FACTORS_FILE = "atlas_endpoint_factors.csv"  # per-endpoint importance, built by tools/build_atlas_endpoint_factors.py (2026-12-03)
ATLAS_MODEL_DAMPING = 0.5
ATLAS_FOOTPRINT_GAIN = 0.25  # retired 2026-12-16 (see ATLAS_FOCUS_FACTOR); kept for the x09 audit of earlier layouts
# One tile per endpoint column (user decision 2026-12-15, docs/2026-12-15_atlas_layout_audit.md): columns are no
# longer merged, and pure copies of another column of their model are left off (ATLAS_DROPPED_COPIES_FILE). A
# model's summary columns (roles in ATLAS_SUMMARY_ROLES of config/atlas_tiers.csv: consensus_score, eos6m2k's
# apscore_*) are sized at ATLAS_SUMMARY_FACTOR times the model's largest other column (user, 2026-12-15: "consensus
# scores should have more weight than the individual ones"; k = 3 signed off). No tile cap: the largest tile, a
# consensus, holds about 1.2% of the map.
ATLAS_DROPPED_COPIES_FILE = "atlas_dropped_copies.csv"
ATLAS_SUMMARY_ROLES = ("consensus", "aggregate")
ATLAS_SUMMARY_FACTOR = 3.0
# A column with fewer than TAIL_K compounds above its minimum (rare chemical-class flags of eos19mt,
# eos2xeq motifs) has a top-k set made mostly of tied compounds drawn at random. Step 20 re-scores
# its affinities on its positive compounds only, adding this pseudocount to the observed and the
# expected overlap so that a handful of positives cannot reach full affinity (user, 2026-12-15:
# "keep them, just make sure that the tiles are not placed on noise").
ATLAS_SPARSE_PSEUDOCOUNT = 1.0
ATLAS_TILE_CAP = None  # was 0.005 while columns were merged
# Retired 2026-12-15 as a merge cut (tiles are no longer merged); kept for the audit (scripts/x09_atlas_layout_audit.py).
ATLAS_REDUNDANCY_AFFINITY = 0.7
# Scaffold grid: ATLAS_GRID x ATLAS_GRID cells, the unit of the drawn map (step 22 sizes, smoothing and hills are in
# these cells). Step 20 lays tiles out on a finer grid, each cell split into ATLAS_GRID_SUBDIV x ATLAS_GRID_SUBDIV, so
# the one-cell minimum of a tile is a quarter cell (user decision 2026-12-15: with about 700 tiles on 38 x 38 cells,
# 464 tiles would sit at the minimum). 20_atlas_layout.csv gives row and col in cells (fractions) and ``size``.
ATLAS_GRID = 38
# Orientation of the map (user, 2026-12-15, "rotate only"): step 20 rotates or mirrors its embedding to match the
# endpoints' positions on the 2026-12-08 map (config/atlas_orientation_reference.csv).
ATLAS_ORIENTATION_FILE = "atlas_orientation_reference.csv"
# Territory reference: the country and province of every cell of the map. Step 20 grows every province from its
# reference cells, so only borders move; replaces the country swap and the centred-province move. v2 (user decision
# 2026-12-16) is built by tools/build_atlas_territory_reference.py from province anchors placed as on the 2026-12-14 map
# (config/atlas_province_anchors.csv), at today's areas: grown from the 2026-12-14 map itself
# (atlas_territory_reference.csv, kept), Antifungal became a needle and Mycobacteria split in two.
ATLAS_TERRITORY_REFERENCE_FILE = "atlas_territory_reference_v2.csv"
# Provinces placed at the centre of their country (user, 2026-12-15: Broad-spectrum between Gram-negative,
# Gram-positive and Mycobacteria rather than in a corner).
# No effect since the territory reference (2026-12-15), and the Broad-spectrum province no longer exists (2026-12-16).
ATLAS_CENTRED_PROVINCES = (("Antibacterial", "Broad-spectrum"),)
ATLAS_GRID_SUBDIV = 2
# Scaffold of the territory layout: the grid side is the smallest square that holds the summed tile weight
# plus the Chemical space cells, and the tiles' cell counts are scaled up to fill it exactly (a tile is at
# least one cell), so the map covers the whole square with no sea (user decision 2026-12-01).

# ---------------------------------------------------------------------------
# Step 21 — example molecules drawn on the endpoints atlas
# ---------------------------------------------------------------------------
# Curated example molecules (ChEMBL approved drugs found in the reference library), built by
# tools/select_atlas_molecules.py; committed because it is small and has no automated source.
ATLAS_MOLECULES_FILE = "atlas_molecules.csv"

# Layout whose cell positions the molecule maps are drawn on.
ATLAS_MOLECULE_LAYOUT = "tail_k10000_territories"

# Endpoint kinds left off the atlas for now (PCA components have no per-molecule values yet; user
# decision 2026-11-30). They stay in the categories table, like the Excluded country.
ATLAS_EXCLUDED_KINDS = ("pca",)

# Smoothing scales (in grid cells) for the molecule-map distinguishability check; 0 = no smoothing
# (layout-independent reference).
ATLAS_CONTRAST_SIGMAS = (0.0, 1.0, 2.0)

# Step 22 — terrain: Gaussian smoothing scale (in grid cells) turning endpoint values into a landscape.
ATLAS_TERRAIN_SIGMA = 0.9  # only for ATLAS_TERRAIN_METHOD = "average"

# How endpoint values become a landscape. "average" = Gaussian-weighted mean, which flattens
# isolated extremes: only 60% of endpoints at or above the 90th percentile are drawn in strong
# colours (stretched value >= 0.85, tested on 80 molecules). "soft" = soft maximum of the hills and
# pits: 78% (a hard maximum gives 98% but leaves angular ridges), and stays smooth.
ATLAS_TERRAIN_METHOD = "average"

# How endpoint values become a landscape. "average" = Gaussian-weighted mean (flattens isolated
# extremes: only 60% of endpoints at or above the 90th percentile are drawn in strong colours);
# "soft" = soft maximum of the hills and pits (98% hard maximum, 71-78% soft; see
# eval of 2026-11-30), which keeps high percentiles strong while staying smooth.
ATLAS_TERRAIN_METHOD = "soft"
# Pixels per grid cell of the fine raster the map geography and the terrain are drawn on (step 22).
ATLAS_GEO_RES = 40
ATLAS_TERRAIN_SOFT_SIGMA = 1.4  # cells; 0.8 for the 15x15 cell atlas; 1.4 chosen on 2026-12-01 by eye (0.8 gave one spot per small tile, 2.0 blurred the detail)
ATLAS_TERRAIN_SOFT_P = 3
# Surface (user, 2026-12-05: broad plateaus of near-top tiles showed a grid of white blobs, because the p-norm adds
# overlapping hills and overshoots them; the surface should be smoother over agreeing neighbours, sharper over contrast).
ATLAS_TERRAIN_CAP = 0.25  # the field may not exceed the highest nearby tile (hill ** 0.25); None = plain p-norm
# Drawn tile value (steps 21 and 32; user, 2026-12-15: the one-tile maps read as noise): the library percentile of a
# Gaussian-weighted mean of the column percentiles of the tile's province neighbours, sigma in grid cells (the width of
# the terrain hills; 2.5 blurred the detail, 0 = each tile's own column). Measured on 11 drugs, the contrast between a
# drug's own region and the rest of the map rose from 0.18 (plain, and the 2026-12-14 merged tiles) to 0.27.
# Set to 0 (user decision 2026-12-16): one smoothing only, the step 22 terrain surface. With 1.5 the maps were smoothed
# twice, and small tiles (the three Leishmania columns) took their neighbours' values: drawn 75, shown 40.
# Back to 1.5 (user decision 2026-12-27): with sigma 0 and the averaging surface the maps lost the look of the
# manuscript figure; the consensus plus the soft-maximum surface (ATLAS_TERRAIN_SURFACE = "adaptive") restores it.
# On the 12 panel drugs, own region minus best other region 17 points (15 averaging, 11 soft maximum alone).
ATLAS_DRAW_SIGMA = 1.5
# Terrain surface (user decision 2026-12-16): the province-bounded Gaussian average of the tile values
# (terrain_field_average), width in grid cells; Chemical space keeps ATLAS_CHEM_SIGMA. Chosen from 1.0 / 1.5 / 2.0 on the
# 12 panel drugs: 11 of 12 highest on their own region at 1.5 (9 at 1.0, 8 with the soft maximum); map against tile
# value correlation 0.68 (0.77 at 1.0, 0.63 at 2.0, 0.64 for the soft maximum).
# Back to "adaptive" (user decision 2026-12-27), the surface of the manuscript figure; "average" stays available.
ATLAS_TERRAIN_SURFACE = "adaptive"
ATLAS_TERRAIN_AVG_SIGMA = 1.5
ATLAS_TERRAIN_SMOOTH = 0.3  # cells; rounds the crease where that limit takes over (0.12 left facets, 0.5 blurred detail)
# Terrain palette saturation (user decision 2026-12-05): kept at 1.0, the palette signed off on 2026-11-30. 70% saturation
# and three alternative palettes (muted hypsometric, even-lightness, cool-to-warm earth with lighter blues) were compared by
# eye and rejected. Lower values move each palette colour towards its own grey; white stays white.
ATLAS_TERRAIN_SATURATION = 1.0
ATLAS_TERRAIN_ADAPT = (
    0.6,
    0.7,
    2.0,
)  # hill width = 0.6 x tile diameter, clipped to 0.7-2.0 cells: sharp over small tiles

# Steps 20–22 — the "Chemical space" country: one more country of the square map, made of
# ATLAS_CHEM_AREA_CELLS grid cells anchored at ATLAS_CHEM_ANCHOR (a fraction of the grid, (0.5, 0.5) = the
# middle, so it borders many countries) and shaped by the same layout machinery as every other country.
# Its cells are the lattice of a self-organizing map trained on the 2D projections of several Hub
# projection models together (ATLAS_CHEM_MODELS below): every 2D projection is one block, centred and scaled
# to unit spread so each counts equally (user decision 2026-12-01: more than UMAP, equal weighting), and a
# compound is the blocks joined. A molecule's value in a cell is the closeness rank of the cell among the
# province's cells, 1 = nearest, 0 = farthest (src/atlas_som.py; until 2026-12-03 it was the share of the library
# farther from the cell's weight than the molecule, which is ~0 everywhere for a molecule far from a reference space). The cell count is a layout choice (about 10 x 10).
ATLAS_CHEM_COUNTRY = "Chemical space"
# The country takes ATLAS_CHEM_AREA_CELLS grid cells of the map (shared equally by the provinces below), and
# each province is a SOM lattice of ATLAS_CHEM_LATTICE x ATLAS_CHEM_LATTICE cells drawn inside its area, so
# Chemical space cells are smaller than endpoint cells (user decision 2026-12-01: 64 cells per province, "they can
# be smaller"; a 5 x 5 lattice, 25 cells per province, looked too simple and its molecules shared only 19 to 24
# cells; at 8 x 8 they use 38 to 49 of 64). Hills in Chemical space are narrower (ATLAS_CHEM_SIGMA, in grid cells).
ATLAS_CHEM_AREA_CELLS = 100
ATLAS_CHEM_LATTICE = 8
ATLAS_CHEM_SIGMA = 0.8
# Projection models whose reference-library outputs train the SOM: model id -> {"blocks": {block name:
# (x column, y column)}}. Their files are staged by 00_download_data.py (all four are in EXTRA_ISAURA_MODELS)
# as ISAURA_PREDS_SUBDIR/{model}_{vMajor}.csv, the major version taken from the Airtable snapshot (2026-12-05:
# eos1klk v3, eos26a4 v2, eos45di v3, eos19dk v1; the atlas was first built on v1 of all four, same column
# names). All are Task = Representation, Subtask = Projection in the Hub (Airtable snapshot 2026-11-09):
#   eos1klk  lazychemvis-reference-library  PCA/UMAP/t-SNE/TMAP against the Ersilia reference library (1.3M)
#   eos26a4  lazychemvis-coconut            the same four against COCONUT natural products (~715k)
#   eos45di  lazychemvis-enamine-hl         the same four against the Enamine Hit Locator (~416k)
#   eos19dk  molcompass                     MolCompass, a parametric t-SNE trained on ChEMBL (1.56M)
# Their UMAP/t-SNE are fitted surrogates and their TMAP is the nearest reference molecule's position
# (Hub descriptions), so coordinates mean something only relative to each model's own reference.
# PCA is left out (user decision 2026-12-03): at the scale of a SOM cell its ordering of cells tracks the chemistry
# worst of the four projections (Spearman 0.06 to 0.19 against the cells' mean fingerprint similarity to the molecule,
# t-SNE 0.47 to 0.61), and a SOM without it scores the same as with it (docs/2026-12-03_atlas_tile_size_and_chemical_space_trials.md).
_LAZYCHEMVIS_BLOCKS = {m: (f"{m}_x", f"{m}_y") for m in ("umap", "tsne", "tmap")}
ATLAS_CHEM_MODELS = {
    "eos1klk": {"blocks": _LAZYCHEMVIS_BLOCKS},
    "eos26a4": {"blocks": _LAZYCHEMVIS_BLOCKS},
    "eos45di": {"blocks": _LAZYCHEMVIS_BLOCKS},
    "eos19dk": {"blocks": {"molcompass": ("x", "y")}},
}
# Chemical space has one province per reference space (user decision 2026-12-01), each a SOM trained on the 2D
# projections of one model: (province, model id). Equal areas, ATLAS_CHEM_AREA_CELLS split between
# them; provinces sit in the quadrants around the anchor in this order (top-left, top-right, bottom-left,
# bottom-right). Training one SOM per model replaces the earlier joint SOM of eos1klk + eos19dk (a joint SOM
# of all four models clustered ATC classes worse and left molecules far from every cell, scripts/README.md).
ATLAS_CHEM_PROVINCES = (
    ("Natural products", "eos26a4"),
    ("Ersilia reference library", "eos1klk"),
    ("Enamine Hit Locator", "eos45di"),
    ("Medicinal chemistry (ChEMBL)", "eos19dk"),
)
ATLAS_CHEM_ANCHOR = (0.5, 0.5)
# Countries whose embedding positions are exchanged before the layout (user decision 2026-12-05: Antibiotic classes on top,
# Drug-likeness below it, on the right edge): each pair's tiles are translated so that the country centroids trade places.
ATLAS_SWAP_COUNTRIES = (("Antibiotic classes", "Drug-likeness and synthesis"),)
# Cell swaps ((row, col), (row, col)) applied to the finished layout (chosen by eye 2026-12-05): the two bottom cells of the
# Toxicity tip at (36, 22-23) trade places with two Absorption cells on Toxicity's east flank, so Toxicity no longer reaches
# the sheet edge as a wedge; the third swap then slants the boundary to remove a one-cell Absorption tongue under it. Each tile keeps its province; only two cells of each tile exchange places.
# Emptied 2026-12-15: the swaps were picked on the merged-tile layout and do not apply to one tile per column.
ATLAS_CELL_SWAPS = ()
# SOM settings (algorithm settings, not data cutoffs; review on the images): a batch SOM trained for
# ATLAS_SOM_EPOCHS passes on a seeded random sample of ATLAS_SOM_TRAIN_N library compounds, with a Gaussian
# neighbourhood that narrows from ATLAS_SOM_SIGMA[0] to ATLAS_SOM_SIGMA[1] cells.
# Tried on 2026-12-01 (8 numbers per compound, 49 cells): ending at 0.5 cells gave topographic error 17%,
# 1.0 gave 4%, 1.5 gave 2% but very uneven cells (3k to 84k compounds); 1.0 was taken as the balance.
ATLAS_SOM_TRAIN_N = 200_000
ATLAS_SOM_EPOCHS = 40
ATLAS_SOM_SIGMA = (3.0, 1.0)

#: Compactness of countries and provinces in the atlas grid (step 20). Each region's slots drift to the
#: centroid of its own cells for ``ATLAS_COMPACT_ITERS`` rounds; ``ATLAS_COMPACT_PULL`` is the weight kept
#: on the correlation embedding (1 = off, 0 = pure compactness).
ATLAS_COMPACT_PULL = 0.25
ATLAS_COMPACT_ITERS = 12

#: Noise seed of the atlas geography (step 22). Chosen by eye among seeds 1-6: it gives smooth borders
#: with no self-crossing loops or hooks at thin necks (seed 42 folds Chemical space's edge on itself).
#: 2026-12-08, new layout (ChemFH, BayeshERG, FASTSOLV added; 38 x 38 grid): seeds 1-8 compared by eye
#: (tmp/22_trials); seed 8 chosen by the user (seed 2 grows an Antifungal tongue, 4 a pinched neck, 3 and 5
#: crowd the Drug-likeness names). Was 6.
ATLAS_GEO_SEED = 8

#: Gaussian smoothing (cells) of every territory's cell mask in the atlas geography (step 22): rounds acute tips
#: and thin slivers of the grid layout (0.55 left a two-cell tip on Helminths and a sliver of Toxicity).
ATLAS_GEO_SMOOTH = 0.9

#: Opening radius (cells) of every territory in the atlas geography (step 22): spikes, slivers and peninsulas
#: narrower than twice this are cut and wedge tips are rounded. 0 = off (2026-12-05: spikes left by the border noise).
ATLAS_GEO_OPEN = 0.7

# ---------------------------------------------------------------------------
# Steps 25-26 — MolPort recipe-based compound selection (AI2050 precalculations)
# ---------------------------------------------------------------------------
# The MolPort Screening Compounds library (5.3M) was run against 70 Ersilia model snapshots on the
# AI2050 cluster. Those predictions live in a PRIVATE S3 bucket in a different AWS account
# (240359167062) from everything else this repo reads, so they need a named profile rather than the
# anonymous HTTPS used for eosvc-public in Section 1 of 00_download_data.py.
AI2050_PROFILE = "ai2050"
AI2050_BUCKET = "ai2050-ersilia-cluster"
AI2050_REGION = "eu-north-1"

MOLPORT_LIBRARY = "Molport_Screening_Compounds_5.3M"
MOLPORT_OUTPUT_PREFIX = f"output/{MOLPORT_LIBRARY}/"
MOLPORT_INPUT_PREFIX = f"input/{MOLPORT_LIBRARY}/"
MOLPORT_RAW_PREFIX = f"raw_data/{MOLPORT_LIBRARY}/"

# SMILES -> MolPort catalogue ID (`Molport-000-001-490`). In the SAME global row order as the chunk
# files, so catalogue IDs are recovered by row index without a join. Verified at chunks 0 and 250.
MOLPORT_SMILES_IDS_FILE = f"{MOLPORT_LIBRARY}_smiles_ids.csv"

# The library is chunked into 533 files of AT MOST 10,000 rows. Every model's chunk N row M is the
# SAME molecule, which is what lets step 25 concatenate columns positionally instead of joining on a
# key. Step 25 asserts this rather than trusting it.
MOLPORT_N_CHUNKS = 533
MOLPORT_CHUNK_SIZE = 10_000

# The RAW library (raw_data/, the order the catalogue file follows) is uniform: every chunk holds
# exactly MOLPORT_CHUNK_SIZE rows except the last. Verified 2026-12-05 by counting the catalogue:
# 532 * 10,000 + 2,863 = 5,322,863 rows exactly.
MOLPORT_LAST_CHUNK_SIZE = 2_863
MOLPORT_N_COMPOUNDS = (
    MOLPORT_N_CHUNKS - 1
) * MOLPORT_CHUNK_SIZE + MOLPORT_LAST_CHUNK_SIZE

# The STANDARDIZED library (input/, which every model actually consumed) is NOT uniform: 22 chunks are
# short (config/molport_chunk_sizes.csv; e.g. chunk 12 yields 9,998 rows and chunk 34 yields 9,997)
# because standardization dropped molecules the raw chunk contained. The models are indexed by standardized position; the catalogue by raw position.
#
# For a chunk where the two counts agree, standardized row i IS raw row i and the catalogue entry is
# at `chunk * MOLPORT_CHUNK_SIZE + i`. Where they disagree, every row after the first dropped
# molecule shifts by an unknown amount, and the molecules cannot be re-matched reliably because
# standardization also rewrites structures (salt stripping, tautomers), so a raw SMILES need not
# canonicalise to its standardized form. Step 26 therefore assigns MolPort IDs ONLY for chunks whose
# counts agree — 511 of 533 — and leaves the ID blank elsewhere rather than guessing.

# Historical record, read by no step since step 25 reads per-model files (2026-12-07): models whose
# AI2050 MolPort chunk files were incomplete. Counted from S3 on 2026-12-05: a full model has
# 533 result chunks. These are EXCLUDED from config/molport_endpoints.csv rather than used with
# gaps, because a missing chunk silently removes 10,000 compounds from a rank.
MOLPORT_INCOMPLETE = {
    "eos7ike_v1": 417,  # eNTRy rules — 78% coverage, the only badly incomplete model
    "eos3lyd_v1": 532,
    "eos43d6_v3": 532,
    "eos4an7_v3": 532,
    "eos4n4d_v1": 532,
    "eos4r1g_v1": 532,
    "eos5bsw_v1": 532,
    "eos7d58_v1": 532,
    "eos7l5m_v1": 532,
    "eos4ex3_v1": 529,
}

# Reviewable endpoint spec, generated by tools/build_molport_endpoint_config.py and then hand-edited.
MOLPORT_ENDPOINT_CONFIG = "molport_endpoints.csv"

# Per-model MolPort predictions read by step 25: one CSV per model, `{model_id}_{vMajor}.csv` with columns
# `key, input, <outputs>`, 5,322,799 rows in the standardized library order, the version taken from the
# Airtable snapshot. Searched in this order; both folders are in this repo's eosvc (data/raw).
MOLPORT_PREDICTION_DIRS = ("molport", "chembl_predictions/molport")  # under data/raw/

# Rows per standardized chunk (chunk, n_rows), 533 chunks. The per-model CSVs carry no chunk boundaries,
# but step 26 needs them to assign catalogue IDs. Taken on 2026-12-07 from the condensed table that the
# earlier step 25 built from the AI2050 chunk files with a per-chunk `input` alignment check. 22 chunks are
# short because standardization dropped molecules.
MOLPORT_CHUNK_SIZES_FILE = "molport_chunk_sizes.csv"

# Step 25 writes one parquet part per chunk under tmp/. NOT data/processed/: `data/` is eosvc-tracked
# against the PUBLIC bucket (access.json), and publishing a 5.3M-row MolPort prediction table is a
# data-release decision, not an implementation detail. zstd because most columns are near-constant
# binary flags, which compress by more than an order of magnitude.
MOLPORT_CONDENSED_SUBDIR = "molport_condensed"
MOLPORT_PARQUET_COMPRESSION = "zstd"

# Recipes, and the organism blocks that define them. A recipe scores the mean of its per-endpoint
# percentile ranks (ORGANISM_MERGE_METHOD / ORGANISM_MERGE_AGG above), so raw probability scales
# never have to be compared across models — which matters because eos5nqn's outputs are extremely
# skewed (median 0.0004, p99 0.07) and have no usable absolute threshold.
MOLPORT_RECIPES = ("gramneg", "mtb", "eskape", "malaria")
MOLPORT_RECIPE_LABELS = {
    "gramneg": "Gram-negative",
    "mtb": "Mycobacterium tuberculosis",
    "eskape": "Broad-spectrum ESKAPE",
    "malaria": "Malaria (P. falciparum)",
}

# ESKAPE is scored for BREADTH, not depth: how many organism activity blocks a compound ranks highly
# in, rather than how extreme it is in any one. The other three recipes score depth.
MOLPORT_BREADTH_RECIPES = ("eskape",)

# --- Steps x06-x07: neighbour overlap between Representation models -------------------------------
# x06 draws X06_N_QUERIES compounds from the reference library (RANDOM_SEED) and, for each numeric
# Representation model, keeps every query's X06_K_NEIGHBOURS nearest library compounds (self excluded).
# k = 10,000 chosen by the user (2026-12-10) so later steps can trim rather than recompute.
X06_N_QUERIES = 10000
X06_K_NEIGHBOURS = 10000
# Distance per model (tanimoto | cosine | euclidean_z) and representation family, one row per
# model, curated by hand.
REPRESENTATION_METRICS_FILE = "representation_metrics.csv"
# Neighbour-list depths at which x07 compares models.
X07_K_LEVELS = (10, 100, 1000, 10000)

# --- Step x08: t-SNE grid of the reference library -----------------------------------------------
# x08 draws X08_N_COMPOUNDS compounds from the reference library (RANDOM_SEED) and shows their
# precalculated t-SNE coordinates (X08_MODEL, Isaura version X08_VERSION) in an X08_GRID of
# identical panels (user decision, 2026-12-15).
X08_MODEL = "eos1klk"
X08_VERSION = "v3"
X08_N_COMPOUNDS = 25000
X08_GRID = (2, 4)
# Projection methods drawn by x08: t-SNE only (user decision 2026-12-15, to match Extended Data Fig.
# 3).
X08_METHODS = ("tsne",)
# Panels of the x08 grid: subsets of the FULL library drawn over the silver sample: (panel slot,
# model, Isaura version, column, rule, n, title, style). Titles: the model id, a line break, then
# what is shown (user decision 2026-12-15). Style "density": coloured by relative density as step 13
# draws its top compounds, with a small density key where the first two columns of both rows meet;
# "classes": one colour per X08_CLASS_GROUPS group, labelled in the panel (X08_CLASS_LABEL_XY).
# Slots count row by row from 0 (top left). Rule "top": the n highest-scoring library compounds;
# when the n-th score is shared by more compounds than places are left, the remaining places are
# filled at random (RANDOM_SEED) from the tie (eos7ye0: 2,705 compounds score promiscuous = 1.000;
# eos3b5e: 3 tie at the 1,000th MW). Rule "classes": the X08_CLASS_GROUPS. A 2 x 4 grid. Top row:
# top 1,000 by MW (eos3b5e, as in x05), LogP (eos7m30) and antibiotic-likeness (eos11sm abx_score),
# all highest values, and three antibiotic class groups (eos19mt). Bottom row: top 1,000 by HepG2
# cytotoxicity (eos42ez), frequent-hitter promiscuity (eos7ye0) and QED (eos7m30), and a plain map
# with example compounds (bottom right). Synthetic accessibility (eos7eos) and hERG (eos30f3) were
# dropped. User decisions 2026-12-15 (panel order revised the same day).
X08_HIGHLIGHTS = (
    (0, "eos3b5e", "v1", "mol_weight", "top", 1000, "eos3b5e\nMolecular Weight", "density"),
    (1, "eos7m30", "v1", "logp", "top", 1000, "eos7m30\nLipophilicity, LogP", "density"),
    (
        2,
        "eos11sm",
        "v1",
        "abx_score",
        "top",
        1000,
        "eos11sm\nAntibiotic-likeness",
        "density",
    ),
    (
        3,
        "eos19mt",
        "v3",
        None,
        "classes",
        None,
        "eos19mt\nAntibiotic Classes",
        "classes",
    ),
    (
        4,
        "eos42ez",
        "v1",
        "cytotoxicity_hepg2",
        "top",
        1000,
        "eos42ez\nHepG2 Cytotoxicity",
        "density",
    ),
    (
        5,
        "eos7ye0",
        "v3",
        "promiscuous",
        "top",
        1000,
        "eos7ye0\nFrequent Hitter",
        "density",
    ),
    (6, "eos7m30", "v1", "qed", "top", 1000, "eos7m30\nDrug-likeness, QED", "density"),
)
# Class groups of the x08 "classes" panel (eos19mt): (label, eos19mt column, n). Three of the groups
# that make up the dense areas of the eos11sm top 1,000 (user decisions 2026-12-15; quinolones were
# dropped the same day). Every library compound with the flag is drawn, except sulfonamides (76,518
# in the library), of which n are drawn at random (RANDOM_SEED). ansamycins_rifamycins_macrolides
# tags the same 582 compounds as polyketides_type_1. No compound is in two groups. Drawn in this
# order, so later groups sit on top. The ansamycins_rifamycins_macrolides group is labelled
# "Macrolactones" (user decision 2026-12-15): the library stops at 700 Da, so it holds no clinical
# macrolide antibiotic (erythromycin, azithromycin, clarithromycin, the rifamycins); 571 of its 582
# compounds have a macrocyclic lactone (ring of 12 or more atoms), 5 more a lactone and a lactam,
# and 74 carry a desosamine-like sugar.
X08_CLASS_GROUPS = (
    ("Sulfonamides", "sulfonamides", 1000),
    ("\u03b2-Lactams", "b_lactams_all", None),
    ("Macrolactones", "ansamycins_rifamycins_macrolides", None),
)
# Where each class label sits in the eos19mt panel: (x, y, horizontal alignment) in t-SNE
# coordinates, in the empty corners around the map; a curved line joins it to the group's densest
# point (user decision 2026-12-15).
X08_CLASS_LABEL_XY = {
    "Sulfonamides": (-1.08, 1.02, "left"),
    "\u03b2-Lactams": (1.08, 1.02, "right"),
    "Macrolactones": (1.08, -0.95, "right"),
}
# Example compounds marked on the bottom-right map of x08 (slot X08_EXAMPLE_SLOT): (name, library
# key, label x, label y, horizontal alignment), with the label in t-SNE coordinates. The key is the
# MD5 of the library SMILES; matched to DrugBank by InChIKey connectivity (Linezolid DB00601,
# Sulfamethoxazole DB01015). Linezolid: QED 0.89 (95.7th percentile), inside the dense QED top 1,000
# area. Sulfamethoxazole: in the eos11sm top 1,000, inside the sulfonamide area. Bosutinib
# (DB06616): HepG2 cytotoxicity 0.770 (99.96th percentile), in the eos42ez top 1,000, at the densest
# point of that panel (a kinase inhibitor cluster). Thiram (DB13245): eos7ye0 promiscuous 1.000, in
# the drawn top 1,000, a textbook reactive nuisance compound (also 1.000 for reactive, aggregator
# and FLuc inhibitor), though outside the densest frequent-hitter area (user choice over
# Sotrastaurin, 2026-12-15). Imipenem (DB01598): eos19mt b_lactams_all, at 92% of the group's
# highest density, 0.04 from its densest point (a penicillin and carbapenem cluster). Brefeldin A
# (DB07348): eos19mt macrolactone (ansamycins_rifamycins_macrolides), at 65% of the group's highest
# density, 0.05 from its densest point (user choice over 6-deoxyerythronolide B and Latrunculin B).
# Names from PubChem. A label may sit above the map, in the empty title band of this untitled panel.
# User decision 2026-12-15.
X08_EXAMPLE_SLOT = 7
# Outlines on the x08 example map: the region where a highlighted subset is densest, drawn as the
# contour at X08_OUTLINE_LEVEL of that subset's peak Gaussian KDE density (Scott's bandwidth) (user
# decision 2026-12-15, after previews at 10, 25 and 50%). Each entry: (source slot, class group or
# None for the whole subset, label, label x, label y, horizontal alignment, bandwidth factor:
# Scott's bandwidth times this; 1.5 for the beta-lactams joins their two dense spots into one
# region, user request 2026-12-15), label in t-SNE coordinates. Class groups are drawn in their
# eos19mt label shade, the rest in X08_OUTLINE_COLORS. Each region is also filled faintly in its
# colour.
X08_OUTLINE_LEVEL = 0.35
X08_OUTLINES = (
    (4, None, "Cyt.", -0.86, -0.07, "right", 1.0),
    (3, "Sulfonamides", "Sulf.", -0.7, 0.6, "right", 1.0),
    (3, "\u03b2-Lactams", "\u03b2-Lact.", 0.05, 0.97, "center", 1.5),
    (3, "Macrolactones", "Macrol.", 1.08, 0.62, "right", 1.0),
    (6, None, "QED", 0.56, -0.47, "center", 1.0),
)
X08_EXAMPLES = (
    ("Linezolid", "851c97d558de659a22e727e6c55a0512", 0.0, -0.62, "center"),
    ("Sulfamethoxazole", "22a67555d169fe0f4e8ab79ba3440be4", -1.08, 1.25, "left"),
    ("Imipenem", "0cd8ee7c5353cabf224dd45c0a9f4a98", 1.08, 1.25, "right"),
    ("Bosutinib", "066fde43b97ff2dff568f0fe5dd7ebb1", -1.08, -0.95, "left"),
    ("Thiram", "a0f3eef0d8958c98858f68642bed1aed", 1.08, -0.95, "right"),
    ("Brefeldin A", "530d481eaa1b056a635eadfff12c822d", 1.08, 0.12, "right"),
)

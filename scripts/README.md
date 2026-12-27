# Scripts

Numbered scripts run in order. Figure and plotting conventions (sizing, formats, per-figure
layouts) live in [`docs/figure_conventions.md`](../docs/figure_conventions.md).

**Order and figures (renumbered 2026-12-05 by figure; on 2026-12-06 step 14, the pathogen endpoint matrix, was retired and steps 15–25 became 14–24; on 2026-12-07 steps 05–06, the cluster predictions, were removed, their outputs moved to `data/raw/chembl_predictions/`, and steps 07–24 became 05–22):** 00 inputs · **Figure 1:** 01, 02 · **Figure 2:** 03–06
· **Figure 3:** 07–17 · **Figure 4:** 18–22 · **Supplementary:**
x01 (ChEMBL curation, Sup. Fig. 1), x02 (summary table), x03 (LazyQSAR benchmark), 36 (eosquality training similarity, Extended Data Fig. 5).

**Old → new numbers (2026-12-05):** 01b→02 · 02→x01 · 03b→04 · 04→05 · 04b→06 · 05→07 · 06→08 · 07→09 · 08→10 ·
09→11 · 10→12 · 14→13 · 15→14 · 15b→15 · 11→16 · 12→17 · 12b→18 · 13→19 · 16→20 · 16b→21 · 16c→22 · 17→23 ·
18→24 · 19→25 (00, 01, 03 unchanged; `xx_pathogen_model_summary_table` → x02, `xx_lazyqsar_benchmark` → x03).
Step mentions in this file were mapped to the new numbers. Dated history notes, and sentences about "former" or
"old" steps, may still use the numbering of their time (the pipeline was renumbered before, in 2026-08 and 2026-09).

## 00_download_data.py
Stages all input data: companion repos (published data in the public eosvc bucket), GitHub compound
lists (Ersilia reference library, DrugBank), the dated Airtable snapshot, run_columns, Isaura
reference-library predictions, a validation report and the eosquality artifacts. Every input is pinned (a
dated snapshot, a release tag, an eosvc file or a model version); the GitHub activity, which changes daily,
is collected by step 02 instead (since 2026-12-05). Skip-if-exists, so it is
safe to re-run. `--skip-isaura` stops before the Isaura predictions.
**Airtable snapshot (2026-12-06):** committed to git as `config/airtable_metadata_{YYYYMMDD}.csv`, so
every clone has the exact file the analysis used. Script 00 downloads a snapshot only when
`AIRTABLE_SNAPSHOT_DATE` is today. If the file is missing on any other day, it stops with an error
instead of saving a later state of Airtable under the pinned date. To take a new snapshot, set the
date to today and re-run.
**Isaura models:** every Ready Annotation model in the snapshot, plus `EXTRA_ISAURA_MODELS` in
`src/default.py` (`eos4djh` physicochemical descriptors and the seven Projection models,
`eos1klk` among them; all Representation models). All go to one folder, `data/processed/isaura_preds_ref_library/`, as
`{model_id}_{vMajor}.csv`. The major version always comes from the snapshot
(`airtable_utils.prediction_version`), never pinned by hand (2026-11-30).
**Model version reset (2026-12-19):** the Model Hub reset 87 models to `v1.0.0` by relabelling their stored
outputs, not by recomputing them (list: `config/model_version_reset_20261217.csv`). `tools/relabel_reset_v1.py`
did the same here. It set the snapshot's `Release` (and Apptainer URL) of those 87 rows to v1 without
taking a new snapshot, and renamed their isaura CSVs, endpoint-cache folders, run_columns and MolPort files.
It also relabelled the version cells in the endpoint cache, two MolPort configs and the outputs of steps 17, 21
and x07. The eosquality zips were fetched again as v1. No number changed. Exceptions, where the paper's data comes from older v1 code
than the new v1.0.0:
- `eos39dp`: data from v1.0.2. v1.0.0 gives the same values but no longer outputs `ob_05`, and its
  rc_01/rc_05/rc_1 descriptions now read "at or above" instead of "below". `ob_05` stays in the atlas (user
  decision). The local run_columns keeps the v1.0.2 list (18 columns), because step 18 needs it to match the
  data file.
- `eos2egp`: data from v1.0.2. v1.0.0 renamed 26 chelator columns, with the same SMARTS patterns and so the same
  values. The atlas uses only `n_hits` and `catechol_ether`, whose names did not change. The local run_columns
  keeps the v1.0.2 names to match the data file.
- `eos8fth`: data from v1.1.0. v1.0.0 only corrects descriptions; its run_columns here is the v1.0.0 file.
  Isaura no longer holds eos8fth, so a fresh step 00 cannot fetch `eos8fth_v1.csv` (eosvc does not hold
  the isaura CSVs).
The `_versions.tsv` logs of steps 27 and 30, and older dated notes in this README, keep the versions that
were actually run.
Step 18 trusts a local CSV only if it is newer than the model's last change in Isaura. The reset's copies
(2026-12-17 to 12-19) are newer than every local CSV, so step 18 ignores Isaura changes inside
`VERSION_RESET_WINDOW` for these models and keeps eos8fth, which the reset removed from Isaura (user
decision 2026-12-19). The status is `ok (version reset)`. Any later change in Isaura still marks the CSV as
stale.
**Pathogen models' reports.csv (stage 4, since 2026-12-05):** `model/checkpoints/reports.csv` of each model in
`config/pathogens_of_interest.csv`, at the snapshot release, as
`data/raw/chembl_model_reports/hub_reports/{model_id}_{release}_reports.csv`. It is the only link between a
sub-model's internal training name (`SP_0002`) and its public column (`chembl_single_point_3`): the public numbers
follow their own sort order upstream, so never match the two by number. Read by `x02_pathogen_model_summary_table.py`.
**Polaris reference scores (stage 2, since 2026-12-05):** `data/raw/lazyqsar_benchmark/polaris_reference.csv`
(best leaderboard score and official metric of 13 TDC benchmarks), parsed as literals from
`ersilia-ml-benchmark/src/common/defaults.py` at commit `6ae8112` (`MLB_DEFAULTS_URL`), for
`x03_lazyqsar_benchmark.py`, which no longer reads a sibling clone (its figure is byte-identical).
**run_columns:** the output-column table of each of those models (`name`, `type`, `direction`,
`description`), from the model's GitHub repo at the release tag the snapshot gives, saved as
`data/raw/run_columns/{model_id}_{release}_run_columns.csv`. A bad or missing file prints a warning
and does not stop the script.
**Chemical space projection models (steps 20–22):** `eos26a4` (lazychemvis-coconut, projections against COCONUT
natural products), `eos45di` (lazychemvis-enamine-hl, against the Enamine Hit Locator) and `eos19dk` (MolCompass, a
parametric t-SNE trained on ChEMBL) are among the seven Projection models in `EXTRA_ISAURA_MODELS`, so they are staged
with the rest; together with `eos1klk` they are `ATLAS_CHEM_MODELS` in `src/default.py`. The atlas was first built
(2026-12-01) on `v1` of all four; since the 2026-12-05 merge it reads the snapshot versions (`eos1klk` v3, `eos26a4` v3 since the 2026-12-06
snapshot, `eos45di` v3, `eos19dk` v1; same column names); the atlas was rebuilt on these on 2026-12-07. Their UMAP and t-SNE are fitted
surrogates and their TMAP is the nearest reference molecule's position (Hub descriptions), so coordinates mean something
only relative to each model's own reference library.
**Single models** (`--only MODEL [MODEL ...]` fetches just these from Isaura and exits): the same download as stage 5
(major version from the snapshot, skip-if-exists), to add models after the main fetch. Used on 2026-12-01 (as
`--annotation-only`) for `eos2b6f`, `eos531m`, `eos7eos`, `eos7s53` and `eos8bpb`, which the endpoints atlas needed.
**eosquality artifacts (stage 7, for step 17):** every pre-fitted eosquality model of the public store, as
`data/raw/eosquality_artifacts/<eos_id>_<vN>_domain.zip`, via `eosquality.catalog()` / `fetch()`. Needs eosquality ≥ 0.4.0
(0.4.1 is in the `paper` env since 2026-12-05); without it the stage prints a skip message. `--eosquality-only` runs just this stage.
**Endpoint-pair matrix for the endpoints atlas:** not staged here; it is the output of steps 18 and 19 (see
there), pulled with `eosvc download --path output/19_endpoint_pairs`.
**ChEMBL model predictions (not staged here):** the 15 ChEMBL antimicrobial models (v1) run on three libraries on the
AI2050 cluster, stored only in this repo's eosvc and pulled with `eosvc download --path data/raw/chembl_predictions`:
`{euopenscreen,coadd,molport}/{eosid}_v1.csv`, with the exact input SMILES in `inputs/{library}_smiles.csv`, in the same
order as the predictions. EU-OPENSCREEN = `data/raw/euopenscreen_data/02_merged/02_only_smiles.csv` (106,290 compounds);
CO-ADD = the `std_smiles` column of `data/raw/coadd_data/00_smiles_info.csv`, dropping 199 rows with empty `std_smiles`
(failed upstream standardization) and deduplicating (100,005); MolPort = the MolPort screening compounds (5,322,799).
The CO-ADD model eos3dys was not run (user decision 2026-11-30). Steps 05 and 06 read the EU-OPENSCREEN and CO-ADD files.
**Key decision:** ChEMBL model performance metrics are recomputed downstream from the per-fold
`09_reports`; the staged `10_reports/` CSVs are kept only for fields that cannot be reconstructed
(quality weights, decision cutoffs, discarded-model reasons).
**Duplicate SMILES:** the reference library and DrugBank are deduplicated on SMILES when they are
downloaded.

### Notes on the staged data
These notes were moved here from the code of `00_download_data.py` on 2026-11-30.

**EU OpenScreen per-assay files are measurement-level.** `02_binarised_assays/` has one row per
assay well, so a structure registered as two compounds appears twice with the same SMILES. Upstream
applies its "Active prevails" (max bin) rule only when building `02_merged`, so `load_euos_primary`
re-applies the same rule on read. If upstream ships a compound-level per-assay output, that step
becomes a no-op (its log line reports 0 collapses) and can be dropped. The `06_subset_data/` subsets
are compound-level, which is why the duplicate collapse is needed for the counts to agree.

**Two upstream metadata artefacts in EU OpenScreen**, neither of which affects our numbers. Upstream
`00_extract_assays.py` carries the ECBD `deprecated` field but never filters on it, so
`assays_annotated_manual.csv` is not a reliable count source:
1. EOS300078 (*S. aureus* primary) is listed twice, with 981 and 379 actives. The 981 record was
   superseded on 2025-02-10. 379 is the live figure and the one we use: both `activity == "active"`
   and `value >= 70` (the documented cutoff) give 379.
2. EOS300161 (*E. coli*, non-primary) was deprecated on 2014-11-20 and re-registered as EOS300159
   (same 3,866 compounds and labels). *E. coli* looks like 6 assays but has 5 live ones.

Labels come from `primary_assays_manual.csv` (saureus = 379), and EOS300161 only reaches `02_merged`
and the unused `secondary/` subset. Report upstream; do not work around it here.

**Unused EU OpenScreen subsets.** Only `06_subset_data/exclusivity/` (112 KB) is read, by
`_load_exclusivity_task` in `src/eval_euopenscreen.py`. `secondary/` (2.7 MB) and `abx_similarity/`
(50 MB) are staged but unused. They are kept on purpose, since dropping a staged input is a data
decision.

**Scaffold vs random AUROC (2026-11-30).** `09c_delta_auroc.csv` (read by step 03) was missing from
eosvc when the clean re-run started, because `chembl-antimicrobial-models` had not uploaded
`output/09c_scaffold_vs_random/`. It was published the same day and is now staged by stage 1. If it
goes missing again, that repo's `scripts/09c_plot_scaffold_vs_random.py` rebuilds it from published
inputs (`09_reports/`, `09b_reports/`, `07_datasets/07_datasets_metadata.csv`).

**Step 17 no longer needs the raw training data (2026-12-05).** It used to read
`data/raw/training_data_annotation/`, copied by hand from a shared Drive folder (route dropped
2026-12-01). It now scores against the pre-fitted eosquality artifacts of stage 7 instead.
**Licence warning:** those zips embed the training molecules, which include models with
NonCommercial / NoDerivatives terms and others with `NOASSERTION`, so `data/raw/eosquality_artifacts/`
must not be uploaded to this repo's public eosvc (`access.json` marks `data/` as public).

**The eosquality reference library is not fetched here.** It (~2.2 GB) lands in the `~/.eosquality/`
package cache, like Ersilia models under `~/eos`. Fetch it once with **`eosquality setup`** (in the `paper`
env); step 17 stops with "Reference library ... not found locally" until then. The index of eosquality
0.1.0 has another format that 0.4.1 does not accept, so an old cache must be refetched (`setup --force`, or
move it aside; done 2026-12-05, the old copy kept as `~/.eosquality/indices/ersilia_reference_library_v0__eosquality_0.1.0_20260915`).

## 01_ersilia_metadata.py
Analyses the Airtable model metadata (Ready models only, n = 244 on the 2026-11-30 snapshot) and
renders the Figure 1 metadata panels: the subtask waffle (b), Output (c) and Source Type (d) as bars
segmented by subtask, four donuts (e: biomedical area, antimicrobial diseases, licence, architecture) and
the technical row (f: runtime, image size, output dimension). The figure is assembled in Illustrator
with the timeline from step 02; panel sizes are in `docs/figure_conventions.md`. The pathogen circles (Figure 2) moved to step 04 on 2026-12-05.

**Shown vs counted:** value counts for every counted field are written to `*_counts.csv`, but not all
are plotted. **Counted only, no panel:** Target Organism, Tag and the ungrouped License field (the
licence composition reaches the figure as the reuse-class donut). Full counts remain in the CSVs.

**Stacked panels:** Source Type and Output are each drawn as one bar panel segmented by Subtask, so a
single panel carries the joint distribution. Segments use the subtask palette (shades of the parent
task's hue). They carry no legend: the waffle beside them is the subtask colour key. Cross-tabs are
written as `<field>_by_subtask_counts.csv`. Both panels have a 25 mm plot frame starting at the same
distance from the page edge, so they line up; Source Type's axis runs to 200, Output's to its longest
bar + 5%.

**Task hues:** Annotation = crimson, Representation = amber, Sampling = lime (`TASK_HUES`, the one
place to change them). `SUBTASK_COLORS` derives from the same mapping, so a task and its subtasks can
never drift onto different hues.

**Waffle:** one square per model, 18 columns × 14 rows (the script prints `blank`, the unfilled cells
of the last row: 8 at 244 models). It was 16 × 16 until 2026-12-05; the extra columns make room for
the 6 pt legend under the grid, with its own legend of abbreviated labels and counts.

**Biomedical Area is four groups** (`BIOAREA_GROUP` in `src/default.py`), over **Activity prediction
models only**: Antimicrobial 53, ADMET 27, Antiviral 7, Other 13 (95 models). PR #8
replaced these with three groups (Antibacterial, ADMET, Other), each model counted once; this
definition was **kept instead (user decision 2026-12-05)**, and on the same day the Antifungal group
(3 models) was folded into Other. Antimicrobial includes Malaria,
Leishmaniasis and Schistosomiasis (see the comment on `BIOAREA_GROUP` for why).
- Biomedical Area is **multi-value**. Counts are of distinct models per group, and a model whose areas
  fall in two groups is counted in **both**, so the segments sum to 100 while the donut's centre
  shows the 95 distinct models. On this snapshot that is five models (`eos2zmb`, `eos3f8h`, `eos60mw`,
  `eos7kpb`, `eos8jx6`); the script prints them on every run.
- An area with no `BIOAREA_GROUP` entry **raises** rather than vanishing from the figure. Distinct
  models per group and area go to `biomedical_area_groups.csv`.

**Antimicrobial diseases** (added 2026-12-05): the 53 Antimicrobial models by disease, as the three
diseases with the most models plus Other (`ANTIMICROBIAL_TOP_N = 3` in `src/default.py`): AMR 35,
Tuberculosis 10, Malaria 7, Other 18 (Pneumonia 6, Diarrheal diseases 5, Gonorrhea 3,
Schistosomiasis 2, Leishmaniasis 1, Peptic ulcer disease 1). Counted like the group donut: a model
with two diseases is counted in both (user decision 2026-12-05), so the segments sum to 70 while the
centre shows 53. 17 models carry two diseases, 15 of them "Antimicrobial resistance" plus a named
disease, which is why most of Other's 18 are also counted in AMR. The top three are chosen by count on
each run (ties broken by name, with a warning). "Antimicrobial resistance" shows as AMR in the legend
to fit under the ring; `antimicrobial_diseases.csv` keeps the full names. This donut replaced the
Publication Type donut, which was removed on 2026-12-05 together with its counts CSV (the field is
no longer counted).

**Technical row:** runtime and image size are box-and-dots per task (Airtable's `-1` sentinel means
not measured; skipped, never imputed, and the script prints coverage per task). Output dimension is
decade-binned, area-proportional circles (`output_dimension_bins.csv`), with ticks on the decade
edges (1, 10, 100, 1k, 10k). All three panels have the same 25 × 20 mm frame; task names are
shortened to Ann., Rep., Sampl.; the metric names are x-axis titles. The runtime title is
shortened to "Runtime (s)" to fit: **the caption must state that runtime is for a batch of 100
molecules.**

**Upstream mis-annotation — FIXED 2026-08-06.** `eos93h2` (`image-mol-gpcr`) was recorded in Airtable as
Representation / Featurization with Target Organism = *Homo sapiens*, when it is really a GPCR activity
predictor. It was the only thing breaking the "named organisms are Annotation-only" rule that the
Biomedical Area and Target Organism panel colours depend on. The correction has landed and it moved
**both** fields together, as required: `Task` Representation → Annotation and `Subtask` Featurization →
Activity prediction. Nothing else in the record changed. Script 01 already drew it as an Annotation row,
so **no panel needs changing**. Re-verified on the fresh metadata: 90 Ready models carry a named Target
Organism and 0 are non-Annotation; 103 carry a named Biomedical Area and 0 are non-Annotation — the rule
now holds with no exceptions. The Task/Subtask coupling warning in `docs/figure_conventions.md` still
applies to any future re-annotation, since a Task-only edit leaves the subtask-coloured panels
disagreeing with the task-coloured ones **without erroring**.

**`eos93h2` is now visible to `00_download_data.py`'s Section 4 loop**, which filters
`Task == "Annotation" & Status == "Ready"` — a test it previously failed. It is a **human GPCR** model
with no antimicrobial relevance and appears in no config file, so its 10 endpoints do not enter
`config/endpoint_selection.csv` without a deliberate decision.

**Metadata snapshot refreshed 2026-08-06: 219 → 225 models, Ready 208 → 214.** Superseded by the
08-07 freeze below; kept as the record of that move. Six models were added — `eos19dk` (molcompass,
Projection), `eos5g6m` (glacier-embeddings), `eos5mnx` (sand-shape-descriptor), `eos6pj2`
(nafm-embeddings), `eos8zvb` (pymolgen) and `eos84nf` (genmol-scaffold-decoration, *In progress*) —
**none of them an Annotation model**, so none adds bioactivity endpoints. Four models changed Status:
`eos8vud`, `eos69e6` and `eos4qda` became Ready, while `eos18ie` (antibiotics-ai-saureus) and
`eos1lb5` went to *In maintenance*. Ready-only Task counts: Annotation 131 → 130, Representation
58 → 61, Sampling 19 → 23.

### Endpoint selection updated for the 2026-11-30 snapshot (selection 306 → 315)
*History note: step numbers and script names below are as they were on its date; today's numbers are in the map at the top of this file.*

**33 column names renamed to the new model versions.** Fourteen models now output calibrated rank
scores (0.65 beats 99% of the Ersilia reference library) instead of probabilities, under new column
names, e.g. `ngonorrhoeae_inhibition_probability` → `ngonorrhoeae_inhibition_rank` and eos1soi
`antimicrobial_proba` → `nongrowing_antimicrobial_rank`. 31 renames are in
`config/06_endpoint_selection.csv` (18 of them selected) and 2 in `config/cytotoxicity_models.csv`
(eos3le9). Direction and selection are unchanged. Downstream steps rank compounds rather than apply
probability cut-offs, so the change of scale does not change the analysis.

**eos7s53 (mtbaim) and eos8bpb (ecoli-permeation-efflux) added** (user decision 2026-11-30), with
every output column listed and field values taken from each model's own column descriptions:
- eos7s53, *M. tuberculosis*: **8 selected** — `ds_prob_active` and `dr_prob_active` plus the six
  pMIC regressors (`ds_`/`dr_` × `pmic`, `pmic90`, `pmic99`). `ds_*` rows are `wild-type` (H37Rv),
  `dr_*` rows `resistant`. The 8 `*_sim` columns (similarity to the training set) are listed as
  `applicability_domain`, not selected.
- eos8bpb, *E. coli*: **1 selected** — `activity_score`. The permeation columns (OmpF, multi-porin,
  lipid route, efflux) are `permeability`, not selected, like the other permeability models;
  `lipid_score` and `efflux_score` are `direction = lower` because higher means held back or pumped
  out. `activity_percentile` ranks like `activity_score`, and the 0/1 calls cannot rank, so neither is
  selected.

**eos5jv3 (MycoPermeNet) stays unselected** (user decision 2026-11-30), like the other permeability
models. Its column, direction (`lower` = more permeable) and training size are correct.

**Still not in the selection:** the non-organism-specific models `eos531m`, `eos7eos`, `eos2srx`,
`eos3wzy`, `eos3xhm`, `eos48ue`, and `eos9bll` (pkasso, added 2026-11-25).

### Isaura predictions refreshed 2026-11-09 — 17 models still on an old version
*History note: step numbers and script names below are as they were on its date; today's numbers are in the map at the top of this file.*

Against the 2026-11-09 snapshot (140 Ready annotation models), 19 new-version prediction files were
fetched. All cover the full reference library (1,355,109 compounds). 18 old-version files with a
complete replacement were deleted (user-directed), including all 15 pathogen models and eos3dys.
**Not available in Isaura yet** (no stored predictions for the new version): 25 models. For 17 of
them the old-version file is KEPT and is what downstream steps will see until Isaura catches up:
eos19mt v2 (needs v3), eos1lb5 v2 (v3), eos1soi v1 (v2), eos21q7 v2 (v3), eos238c v2 (v3),
eos2zmb v1 (v2), eos3lyd v1 (v2), eos4cxk v1 (v2), eos4r1g v1 (v2), eos4xb1 v1 (v2), eos5bsw v1 (v2),
eos5cl7 v3 (v4), eos5jv3 v1 (v2), eos6tpo v3 (v4), eos7l5m v1 (v2), eos8a5g v1 (v2),
eos9f7c v1 (v2). The other 8 are new to the catalogue and have no file at all: eos8bpb, eos7s53,
eos531m, eos7eos, eos2srx, eos3xhm, eos48ue, eos3wzy. `eos2gth_v1` and `eos7d58_v1` were
also deleted: both models are archived, so they are no longer in the Airtable view.
The `eos2gth` row (`maip_score`, *P. falciparum*) was removed from `config/06_endpoint_selection.csv`;
P. falciparum is covered by the released MAIP model, eos4zfy (v2, already selected).

**Steps 05–12 are on hold until Isaura has these new versions (user decision, 2026-11-10).** The
code picks the highest version on disk without warning, so running now would use eos1soi v1 and
eos5cl7 v3 (both selected endpoints) and eos19mt v2 (step 10's enrichment model). Full list, grouped
by how each model is used: `docs/2026-11-08_isaura_missing_latest_versions.md`. Checked 2026-11-10:
every column in the four selection configs exists in the files on disk. When the new files arrive,
re-run that check, move the September `output/07_…`–`output/15_…` folders aside (every output is
skip-if-exists, including the 07 and 08 parquet caches), then run 07 → 15 in order.

### EU OpenScreen Enterococcus relabel 2026-11-09 — E. faecalis assay, E. faecium model
*History note: step numbers and script names below are as they were on its date; today's numbers are in the map at the top of this file.*

Upstream (`eu-openscreen-antimicrobial-tasks`) corrected assay EOS300080 from `efaecium` to
`efaecalis`: it tests *E. faecalis* ATCC 29212. Our only Enterococcus model is the *E. faecium* ChEMBL
model eos81zy. **Decision (user):** keep the pairing and label it honestly. Our code stays
`efaecium` everywhere (CoAdd strain ATCC 51559 and eos81zy really are *E. faecium*). Only the
EU OpenScreen file names are translated (`EUOS_ASSAY_CODE`), and step-05 outputs label the row
**"E. faecalis\*"** (`EUOS_PATHOGEN_LABEL`). The figure captions must carry `EUOS_LABEL_FOOTNOTE`.
The data are unchanged: the renamed upstream files are identical to the old `efaecium` ones.

### Airtable snapshot 2026-11-09 — manual file retired, In maintenance counted as Ready
*History note: step numbers and script names below are as they were on its date; today's numbers are in the map at the top of this file.*
*Update 2026-12-05: superseded by the 2026-11-30 snapshot in `config/`; the 2026-11-09 file was removed from eosvc.*

`AIRTABLE_SNAPSHOT_DATE` bumped by hand to `2026-11-09`, and `AIRTABLE_METADATA_FILE` is derived
from the date again: every script now reads `data/raw/airtable_metadata_20261109.csv` (247 models)
through `src/airtable_utils.load_airtable_metadata()`. The hand-revised `airtable_metadata_manual.csv`
was renamed `airtable_metadata_20260815.csv` and kept as history; its revisions have been synced to
Airtable (confirmed by the user). **Status remap:** models whose Status is *In maintenance* are
counted as *Ready* on load (`AIRTABLE_STATUS_REMAP` in `src/default.py`), because they are being
fixed as part of this work. The raw file keeps Airtable's value. On this snapshot that is 5 models
(eos2401, eos43d6, eos4rta, eos4se9, eos5nqn), giving 243 Ready.

### Fresh Airtable pull 2026-10-01 — 237 models; manual file still in use
*History note: step numbers and script names below are as they were on its date; today's numbers are in the map at the top of this file.*

`data/raw/airtable_metadata_20261001.csv` was pulled as the current reference copy of live Airtable,
and `AIRTABLE_SNAPSHOT_DATE` bumped to `2026-10-01`. **`AIRTABLE_METADATA_FILE` stays pinned to
`airtable_metadata_manual.csv`** — no analysis input changed. A sync check against the live base
showed the structured corrections (License, Publication*, Task/Subtask, Biomedical Area, Target
Organism, Title, Source Code) **are** in Airtable, but the rewritten Description (208 models) and
Interpretation (209) and 3 Output Consistency changes (`eos1d7r`, `eos3kcw`, `eos9ueu` → `Fixed`)
**are not**. The older dated files (`20260806`, `20260807`, `20260812`) were deleted (user-directed),
so the 2026-08-12 baseline the manual file was edited from no longer exists on disk.

### Metadata HAND-REVISED 2026-08-14 — 218 models, 218 Ready
*History note: step numbers and script names below are as they were on its date; today's numbers are in the map at the top of this file.*

**The catalogue was revised by hand offline and the revisions are NOT yet in Airtable.** The corrected
export is `data/raw/airtable_metadata_manual.csv`, and `src/default.py` now pins
`AIRTABLE_METADATA_FILE` to that literal filename instead of deriving it from
`AIRTABLE_SNAPSHOT_DATE`. **Re-downloading would undo the revisions**, which is why the derived name
is commented out rather than the date bumped. `AIRTABLE_SNAPSHOT_DATE` stays at `2026-08-12` as the
record of the last genuine Airtable pull. **To revert once the sync lands:** bump the date, restore
the f-string, re-run `00_download_data.py`. Both `00` and `01` now print the *filename* alongside the
date, so no run can be mistaken for a dated snapshot.

Schema is identical (same 44 columns). The four `In progress` models (`eos1tt2`, `eos48ue`, `eos6ru5` and
one other) are gone, so the total falls 222 → 218 while **Ready is unchanged at 218** — no panel loses
a model. Every model's Description and Interpretation was rewritten; `Image Size` and the five
`Computational Performance` columns differ on most rows but only in the second decimal (rounding, not
re-measurement).

**Substantive field changes:**
- **Task/Subtask, 4 models.** `eos1vms` (chembl-multitask-descriptor) Representation/Featurization →
  **Annotation/Activity prediction**; `eos526j` (aizynthfinder) → **Annotation/Property calculation**;
  `eos4k4f` (standardization) Annotation → Representation/Featurization; `eos935d` (meta-trans)
  Annotation/Activity prediction → **Sampling/Generation**. Ready Task counts: Annotation 133 → 133,
  Representation 61 → **60**, Sampling 24 → **25**; Featurization 54 → 53, Generation 13 → 14.
- **Biomedical Area, 9 models.** Six pathogen models gained `Antimicrobial resistance` (28 → **35**,
  the largest single move in that figure); `eos1amr` gained `Alzheimer`; `eos60mw` (cidalsdb) gained
  **`Leishmaniasis`, a new vocabulary value** that had no `BIOAREA_GROUP` entry and therefore *raised*.
  **Decision (2026-08-14): `Leishmaniasis` → `Antimicrobial`**, on the same reasoning already recorded
  for Malaria — *Leishmania major* is a protozoan, inside "antimicrobial" only on the broad clinical
  definition. Grouped counts move Antimicrobial 49 → **51**, ADMET 28 → 27, Other 9 → **10**, and the
  models spanning two groups go 3 → **5** (adding `eos60mw` and `eos8jx6`).
- **License, 22 models**, including **three vocabulary values with no `LICENSE_CLASS` entry** —
  `Non-commercial` (×2), `CC-BY-NC-SA-4.0`, `NCSA` — which the donut was **silently dropping**, since
  it groups by class and drops NaN. **Decision (2026-08-14):** `Non-commercial` and `CC-BY-NC-SA-4.0`
  → **Non-commercial**; `NCSA` (the University of Illinois/NCSA licence, MIT/BSD-style with no
  share-alike duty) → **Permissive**. A **raise-on-unmapped guard** was added to `01` so this cannot
  recur silently. Classes move Permissive 111 → **116**, Copyleft 79 → **67**, Non-commercial 1 → **4**,
  Not recorded 27 → **31**. `LGPL-3.0-only` leaves the vocabulary.
- **Target Organism, 5 models.** `eos3ev6`, `eos5jz9`, `eos7nno`, `eos935d`: `Any` → `Homo sapiens`
  (`Any` 125 → 121, `Homo sapiens` 37 → **41**). `eos74km` reordered only.
- Publication Type 9 models, Publication Year 28, Output Consistency 4 (`Variable` → `Fixed`).

**⚠️ OPEN: the "named organisms are Annotation-only" colour rule now has one exception.** `eos935d`
(meta-trans) moved to **Sampling/Generation** while keeping `Target Organism = Homo sapiens` and
`Biomedical Area = ADMET`. The `target_organism` panel colours named bars with the **Annotation hue**
on the strength of that rule, so its `Homo sapiens` bar (41 models) now contains 1 Sampling model. The
Biomedical Area panels are unaffected — they are restricted to Activity prediction, which excludes it.
Nothing raises; the rule is prose, not an assertion. **Needs a decision:** accept it as a 1-in-41
approximation and say so in the caption, correct the model's Airtable record, or drop the rule and
colour those panels differently.

**Endpoint selection unaffected — verified.** No model in `config/06_endpoint_selection.csv` changed
`Task`, and the only `Target Organism` change inside it (`eos74km`) is a reordering of the same set.
All four reclassified models have **zero rows** in the config, as do all four `Any → Homo sapiens`
models. The two models newly visible to `00`'s Section 4 loop get **no endpoint rows**: `eos526j` is
retrosynthesis planning, not a bioactivity endpoint, and `eos1vms` declares `Target Organism = Any` —
so neither enters without a deliberate decision, the same rule already applied to `eos93h2` and
`eos3f8h`. **Steps 05–12 need no re-run.**

### Metadata snapshot RE-FROZEN 2026-08-12 — 222 models, 218 Ready
*History note: step numbers and script names below are as they were on its date; today's numbers are in the map at the top of this file.*

**Taken to repair a data-destroying bug in this script, not to refresh the catalogue.** The download
round-tripped the Airtable export through pandas without `keep_default_na=False`. `None` is a
legitimate value of the License vocabulary *and* a member of pandas' default NA set, so every model
that correctly declares "this upstream repo has no LICENSE file" arrived in the snapshot
indistinguishable from a model that declares nothing. 28 models were affected, and the loss
manufactured 28 spurious repo-vs-Airtable drift findings in `tools/audit_model_metadata.py`. Both
reads now pass `keep_default_na=False`; the 2026-08-07 and earlier files still carry the defect and
**must not be used to judge whether a model declares a licence**.

Two models left the shared view between the two snapshots (`eos2gth`, `eos7d58`), so Ready goes
220 → 218. Anything downstream that quotes a model count needs re-running.

### Metadata snapshot FROZEN 2026-08-07 — 224 models, 220 Ready, 0 in maintenance
*History note: step numbers and script names below are as they were on its date; today's numbers are in the map at the top of this file.*

**The Airtable metadata is no longer refreshed implicitly.** The snapshot date is a constant in
`src/default.py`:

```python
AIRTABLE_SNAPSHOT_DATE = "2026-08-07"
AIRTABLE_METADATA_FILE = f"airtable_metadata_{AIRTABLE_SNAPSHOT_DATE.replace('-', '')}.csv"
```

Every consumer — `00_download_data.py`, `01_ersilia_metadata.py` and
`tools/build_endpoint_selection_template.py` — reads the **dated** file, at that point
`data/raw/airtable_metadata_20260807.csv`. There is deliberately **no generic
`airtable_metadata.csv`** any more, so a script that misses the constant fails loudly instead of
silently reading a stale file. The previous snapshot stays on disk as
`data/raw/airtable_metadata_20260806.csv`. **To take a new snapshot, bump the date in
`src/default.py` and re-run `00_download_data.py`** — it downloads the new dated file and leaves the
old ones untouched. Both `00` and `01` print the snapshot date on every run.

> **Superseded 2026-08-14** (see the section at the top of this log): `AIRTABLE_METADATA_FILE` is now
> pinned to the literal `airtable_metadata_manual.csv` rather than derived from the date, and the two
> scripts print the filename alongside the date. The date-derived mechanism above is what to restore
> once the hand revisions reach Airtable.

**Every "n = 208" and "n = 214" above this line predates the freeze.** Ready-only Task counts:
Annotation 130 → **135**, Representation 61 → **61**, Sampling 23 → **24**. By subtask: Activity
prediction 91 → 95, Property calculation 39 → 40, Generation 12 → 13; Featurization (54), Projection
(7) and Similarity search (11) unchanged.

**Five models were repaired and returned to Ready** — this snapshot was taken specifically to capture
that: `eos18ie` (antibiotics-ai-saureus), `eos1lb5` (mycobacterium-permeability), `eos9ivc`
(anti-mtb-seattle) and `eos9tyg` (ncats-pampa74) all moved *In maintenance* → **Ready**, and `eos84nf`
(genmol-scaffold-decoration) moved *In progress* → **Ready**. Four of the five were also repackaged
(`Last Packaging Date` = 2026-08-07) and three gained an ARM64 build, so their container metrics moved
too — `eos1lb5` and `eos9ivc` roughly tripled in image size (~2.0 → ~5.8 GB) on the rebuild, and
`eos18ie` gained its first `Computational Performance 3` measurement (was the `-1` sentinel, now
1492.7). **The technical box row therefore shifts for reasons unrelated to model count.**

**`eos18ie`'s maintenance inconsistency is RESOLVED.** It was row 1 of
`config/06_endpoint_selection.csv` (`saureus_inhibition_probability`, `Yes`) and in the step-05 cache
while dropping out of every `Status == "Ready"` panel. Now that it is Ready again the score matrices
and the metadata panels agree, and no decision is outstanding.

**Two models left the dataset entirely — `eos3nn9` (mpro-covid19) and `eos7asg` (padel).** They were
*In maintenance* on 08-06 and are now **`Archived`**. This is the one snapshot-diff trap worth
knowing: **the shared view filters `Archived` out**, so an archived model does not appear with a
changed Status — it vanishes from the CSV export, and a naive row-count diff reads it as a deletion.
Verified against the base directly (both records still exist, Status `Archived`). Neither is
referenced by any config file or any script, so **they are dropped from all figures**, per decision on
2026-08-07. This is why the total falls 225 → 224 while Ready rises 214 → 220.

**One model was added: `eos3f8h` (eu-openscreen-hts)**, Ready, Annotation / Activity prediction — the
only new record. It is the first *added* Annotation model in either recent snapshot, so unlike the
08-06 refresh **this one does add candidate bioactivity endpoints**. Its endpoints are **not** in
`config/06_endpoint_selection.csv`; adding them is a scientific selection decision and has not been
made. Note its direct relevance to step 05 (EU OpenScreen validation).

**New Biomedical Area → Antifungal is now its own group (decided 2026-08-07).** `eos3f8h` carries
`Fungal infections`, an area no previous snapshot had, and `01`'s unmapped-area guard raised on it
exactly as designed. Rather than folding it into Antimicrobial, the fungal areas were **split out**:
`Candidiasis`, `Mycetoma` and `Fungal infections` now map to a fifth group, **Antifungal** (3 models —
`eos3f8h`, `eos8jx6`, `eos4f95`). Consequences to know:
- **A caption saying "antimicrobial" no longer covers antifungal activity** — it is reported
  separately. The protozoal/helminth stretches (Malaria, Schistosomiasis) are unchanged.
- *(Superseded 2026-12-01: the donut no longer uses textures.)* The donut's hatch scheme gained a fifth pattern. `Antifungal` takes the **backslash, mirroring
  ADMET's forward slash**, so the two read as a pair; this is a **deliberate exception to the
  ink-ordering rule** (its ink matches ADMET's despite being the smallest group), documented in
  `src/plotting_colors.py`. Every pattern lighter than the dots aliased on a wedge that thin.
- **At n = 3 the Antifungal wedge is a sliver whose hatch is not legible in the ring** — it reads only
  in the legend swatch. The bar strip shows it cleanly; prefer that panel if the group matters.
- The strip's bar pitch drops 4.55 → 3.64 mm and the bar 3.2 → 2.55 mm. Still seats the 5 pt label,
  but `_STRIP_BAR_FRACTION` is the knob to revisit if a sixth group ever appears.

**Isaura re-run (Section 4) on the new snapshot: 3 fetched, 3 still missing.** Downloaded on 08-07 —
`eos9tyg` (ncats-pampa74, 116 MB) and `eos93h2` (image-mol-gpcr, 352 MB, first fetch since the 08-06
Task correction made it visible to the loop). **`eos3f8h` (eu-openscreen-hts) was not yet precalculated
on 08-07 and was fetched on 2026-08-11** once it landed in Isaura: 288 MB, 1,355,109 rows covering the
full reference library, **7 continuous per-pathogen columns** (`abaumannii`, `calbicans`, `ecoli`,
`efaecalis`, `kpneumoniae`, `paeruginosa`, `saureus`), all in (0, 1) with **no nulls**. Its endpoints
are therefore now available to the score matrices, though they are still **not** in
`config/06_endpoint_selection.csv` — that selection decision is open.

Still absent from Isaura: `eos3wzy`, `eos935d`, `eos2b6f` — **pre-existing gaps**, already reported
missing by the 07-30 run and unrelated to this snapshot. All other prediction files cover the full
1,355,109-compound reference library.

### eos3f8h endpoints added to the selection — 2026-08-11 (selection 300 → 307)
*History note: step numbers and script names below are as they were on its date; today's numbers are in the map at the top of this file.*

**All 7 of `eos3f8h`'s columns were added to `config/06_endpoint_selection.csv` as `selected = Yes`**
(user-directed), taking the file 395 → 402 rows and the selection **300 → 307 endpoints**. Field values
are taken from the model's own Airtable record, not inferred: `direction = higher` (Interpretation:
*"higher values indicate greater predicted probability of growth inhibition"*), `assay_type =
bioactivity` (single-point growth inhibition, 50–70 % cut-offs at 41.7–50 µM), `sensitivity =
wild-type` (no resistant or sensitized strains in this assay set).

**Steps 05, 06, 07, 11 and 12 were rebuilt at 307 endpoints on 2026-08-11** (table at the end of this
file). Steps 08, 09 and 10 were deliberately **not** re-run: none reads the endpoint selection, and
step 09's parquet is its own separate cache, so their outputs are unaffected and step 12 reads them
as-is. Note that step 05 **skips on file existence, not content**, so it does not notice a changed
selection on its own — the previous outputs had to be moved aside to force the rebuild. That
300-endpoint backup was **deleted with `tmp/` on 2026-08-12** (user-directed), so the only record of
those numbers is the tables in this file; the build itself is reproducible only by reverting the
selection and re-running.

**Six of the seven organisms already have endpoints in the selection**, so these are largely
*additional* endpoints for existing pathogens rather than new coverage: *S. aureus* 22 → 23,
*E. coli* 23 → 24, *C. albicans* 20 → 21, *P. aeruginosa* 19 → 20, *A. baumannii* 13 → 14,
*K. pneumoniae* 13 → 14. Expect them to be **correlated** with the endpoints already there, which
matters for any statistic that treats endpoints as independent.

**`Enterococcus faecalis` is the exception and needs a decision.** It had **zero** endpoints before, so
`eos3f8h` is its only one — and it is **not in `config/pathogens_of_interest.csv`** (that file lists
*E. faecium*, a different species). Consequences: it does not become a row in the pathogen matrices
without being added there, and as a single-endpoint organism its aggregate score would simply *be* that
endpoint's percentile rank, not a merge — the same caveat step 12 already records for Campylobacter,
Enterobacter, *E. faecium*, *H. pylori* and *S. pneumoniae*.

**Circularity warning for any EU OpenScreen evaluation.** `eos3f8h` was trained by Ersilia on the EU
OpenScreen HTS data (source: `ersilia-os/eu-openscreen-antimicrobial-tasks`), which is the **same
companion repo that supplies step 05's validation tasks**. Step 05 does not read this config, so
nothing is currently circular. But **evaluating `eos3f8h` against EU OpenScreen ground truth would be
scoring it on its own training data** — its reported mean AUROC of 0.94 is 5-fold cross-validation on
that set, not external validation. Keep it out of any EU-OpenScreen-based benchmark.

**Box style (repo-wide).** Distribution boxes are **unfilled**, outlined in the category colour at
0.5 pt — the house line weight — with the median in the same colour drawn heavier. matplotlib's
boxplot default is 1.0 pt, twice stylia's `lines.linewidth`, which made every box the heaviest mark in
its panel and buried the swarm underneath. Pass `face=` only where the box has marks drawn inside it
or no swarm at all; on a filled box the median reverts to `INK` so it survives an opaque body.
**Scripts 02, 03 and 05 need a re-run to pick this up.**

**Runtime batch size: 100 molecules** (`RUNTIME_BATCH` in `src/default.py`; the five
`Computational Performance` columns are 1/10/100/1,000/10,000 molecules). A `-1` in those columns means
the benchmark was **never run**, not zero — those models are skipped, never imputed. 100 is chosen
because it is the largest batch where generative models still have data: coverage is **131/133, 59/60,
13/25** at 100 molecules but **125/133, 58/60, 1/25** at 1,000. The cost of that choice: at 100
molecules the median runtime is no higher than at 1 molecule (CP3/CP1 ratio 0.86), so for annotation
and representation models the number is container startup, **not throughput — do not divide it by
100**. What it buys is the Sampling box: median **481 s** against 34 s (Annotation) and 29 s
(Representation), i.e. generative models are ~14× slower. That box rests on 10 of 19 models, so it is
indicative only; the script prints coverage on each run.

The architecture donut is a **snapshot, not a trend** (45% dual-arch among 2021 models vs 77% among
2026 — the 81% is accumulated stock, not current practice), so a caption needs the metadata snapshot
date.

**Cutoff:** equal bar thickness costs a raised *layout* dpi (600, not matplotlib's 100). The layout
grid is one canvas pixel, so at the default dpi the nearest achievable split of the height leaves the
bars 1.8% apart — a floor no constant can beat. It affects sizing precision only, not output
resolution, and is set on that one plot class so the figure's other calibrated panels are untouched.
Re-measure the three sizing constants with `tools/probe_stack_geometry.py` if the fonts or labels
change. Full derivation, plus a ~0.35 mm axis-registration residual between the two panels, in
`docs/figure_conventions.md`.

**`pathogen_activity_ratios`.** One dot per modelled dataset: active fraction on the y axis where it
can be resolved, dataset size as **dot area** (affine in √size, keyed at 100/1,000/10,000/100,000 —
not area-proportional, since the range is 3,500×), one colour per pathogen. Colour is redundant with
the x axis on purpose: only 9 substantive hues exist, so `distinct_colors` reuses them as tints beyond
that, and the labelled axis is the real key. The pattern to read: the largest datasets sit at
near-zero active fraction while small ones are balanced or active-heavy.
**Added negatives are excluded from both the size and the ratio** — size is
`n_compounds − n_added_negatives − n_added_decoys`, which reproduces the curation pipeline's own
`n_mol_after`/`ar_after` exactly. Only 54 of 193 models had negatives added, so the medians barely
move, but for those 54 it matters a lot (`mtuberculosis/DR_0012`: 2450 compounds at 0.50 active →
1411 at 0.87). Decoys are zero for every model. 54 of 193 datasets are majority-active once added
negatives come out. Derived table: `dataset_sizes.csv`.
A short bar per column marks the pathogen's **unweighted mean** active
fraction (size-weighted would be much lower, since the huge datasets are near 0% active). Size key is
nested circles with leader-lined labels. **120 × 60 mm** with column widths proportional to
`n_datasets ** 0.25`: the three single-dataset pathogens need no spread, so *P. falciparum* still gets
10.9 mm in a panel with **44% of the original area**. Tick labels are single-line; counts are in the
CSV. Dot sizes scale with the footprint (`SIZE_REF_AREA`) — rescale both together.

**`config/model_training_sizes.csv`** — the hand-curated model-to-pathogen mapping with training-set
sizes (one row per model). It fed the pathogen circle-treemap, which is no longer part of Figure 1, so
it currently has no consumer; three models whose organism annotation was too generic to be meaningful (eos2gth,
eos2xeq, eos74km) were removed from it by hand. Training sizes for the 15 shipped
ChEMBL/PubChem pathogen models are unique-compound counts over each model's retained endpoints;
eos3dys is counted per organism over its CoAdd strain files; the rest were curated by hand from
their publications. Two rows were added on 2026-11-30 (user decision) from the models' own
documentation: **eos7s53** (mtbaim) = 25,645, its drug-susceptible classifier set (ChEMBL 37); its
resistant set of 3,749 is left out because the overlap between the two is not published, so this is a
lower bound. **eos8bpb** (ecoli-permeation-efflux) = 16,237 since 2026-12-03 (user decision): the training set of its activity model, from the MechGate preprint (arXiv 2610.33809, Section 2.7). It was 73,154 from 2026-11-30, taken as the CO-ADD set its percentiles are built on; the preprint gives no such size and trains its other four measures on 45 to 933 molecules, so the number was dropped.

### Cumulative models over time (`models_over_time_by_task.csv`)

No panel — this is a **summary CSV only**, kept because `scripts/02_community_stats.py` reads it for
the Models track of the hub timeline. It is the only consumer of Airtable's `Incorporation Date` column;
every panel in this script is a snapshot. (Four time-axis panels — cumulative models by Task and by
Source Type, cumulative contributors, and the publication→incorporation gap — were dropped from the
figure on 2026-08-04 along with `src/plots_growth.py`.)

**Denominator: the same 218 as every panel, since 2026-08-14.** The series runs on the **unfiltered**
metadata while every panel here uses `Status == "Ready"`, and the two used to differ — a model in
maintenance was still incorporated on its date and still counts towards how the hub grew. The
hand-revised export contains **only Ready models**, so unfiltered and Ready are both 218 and the
caveat is currently moot. **It returns the moment a non-Ready model reappears**, so keep reading the
denominator off the run log rather than assuming the two agree.

**Excluded: models with no `Incorporation Date`.** The date is the x axis, so there is nowhere to
put them. They are excluded, never imputed, and the script prints the count each run — **currently
0**, since the four undated models were the `In progress` rows the 2026-08-14 revision removed.

## 02_community_stats.py
Draws the whole history of the hub as **four thin tracks on one shared year axis**: models
(cumulative), people (cumulative), commits and issues (per month). This is the repo's only
time-series figure. Outputs to `output/02_community_stats/`, plus `02_timeline_series.csv`
carrying every series on one month index so the figure is reproducible from a single file, and
`02_snapshot.txt` with the GitHub collection date.

**GitHub activity is collected here, not in step 00 (since 2026-12-05).** It is the pipeline's one moving input, so
step 00 stays fully pinned. `python 02_community_stats.py` draws from the snapshot in `data/raw/github_stats/` and
stops, pointing to `--refresh`, if there is none. `--refresh` collects a new snapshot first (`src/github_stats.py`,
public repositories only, needs `gh` logged in, about 15 minutes); the previous one is kept, renamed
`data/raw/github_stats_<its date>/`, never overwritten. `snapshot.json` records the collection date.
**Public repositories only** (2026-12-01): `data/` is public, and an authenticated `gh` also sees private ones.

**Numbered 02, right after 01, because it reads step 01's output.** The Models track is
`output/01_models_metadata/models_over_time_by_task.csv`; the other three tracks are aggregated
here from `data/raw/github_stats/`. It fails with a message naming the script to run if 01 has not
been run. This script is the merge of two former scripts (community aggregation and the
timeline figure), reduced to only what the timeline needs — the eight community panels, the
contributor region map and the workflow-runs series were dropped on 2026-08-04.

**Every issue counts (2026-12-01).** Several issues opened by one person in one repo on one day were
previously merged into one; each is now counted.

**Hub-scoped, not org-wide: 7 core repos plus every public model repo (276 = 7 + 269 on the 2026-12-05 snapshot).** Core is `ersilia`, `ersilia-pack`,
`ersilia-pack-utils`, `ersilia-maintenance`, `ersilia-model-workflows`, `eos-template`,
`ersilia-apptainer`. Models are matched by `^eos[0-9a-z]{4}$` — **an `eos` prefix is not enough**,
since it also catches `eosvc`, `eosbench`, `eosframes`, `eosquality`, `eosdev` and `eos-demo`,
which are not models. `eos-template` counts as core. The `ersilia-os` org has 419 public repos in total
including websites, grant repos and capstones; **none of those are in these three tracks**, so a
caption must not describe them as organisation-wide.

**Only the repo *list* is used, not the core/model split.** `repo_set.csv` records a group per
repo, but every track here is a total, so the group is never read. (The former community-aggregation script stacked its
commit and issue panels by group; those panels are gone, along with `REPO_GROUP_COLORS`.)

**Stocks and flows share one figure, and the caption must say so.** Models and People are
cumulative — the height *is* the size of the hub. Commits and Issues are per-month counts — the
height is a rate. **Comparing heights across tracks is meaningless.** What the figure is for is
comparing *positions*: the Outreachy cohorts, the model-incorporation bursts and the commit spikes
all line up vertically, which is the entire point of the shared axis.

**Headline numbers** (2026-12-05 GitHub snapshot of 276 public hub repositories, Airtable snapshot
2026-11-30, as plotted through 2026-11): models reach **244**, commit authors **109**, **22,270 commits**
and **1,935 issues** in total. The partial month 2026-12 is excluded from the plotted series (it stays in
the CSV). November 2026 has 3,633 commits, the highest month of the series.
The previous snapshot (2026-11-09) predated the public-only rule and included a now-private model
repository (eos6wdw); it was deleted on 2026-12-05.

**Denominator: the same 244 as step 01 on the 2026-11-30 snapshot.** The Models series runs on the
**unfiltered** metadata while every panel in step 01 uses `Status == "Ready"`. Every model of this
snapshot is Ready after the In-maintenance remap, so the two coincide at 244; the distinction returns as
soon as a non-Ready model does.

**"People" means distinct commit authors (109), not all participants (344).** The issue/PR-author
series was dropped from the figure at the author's request; it is still in
`02_timeline_series.csv` and in `02_snapshot.txt`. **Captions should not say "contributors"
without qualifying it** — three times as many people take part as write code.

**Issues only, PRs excluded.** `org_participation.csv` carries both; a PR is a different act and
the track is labelled Issues. Bots are excluded via `default.GITHUB_BOT_ACCOUNTS` — an explicit
list, because GitHub types them all as "User" and a substring match on `bot` catches real people.

**Commit months come from week starts.** `stats/contributors` reports whole weeks, so a week is
assigned to the month its Monday falls in and commits near a boundary can land one month early.
Immaterial monthly; splitting a week across two months would invent precision the endpoint does
not have. Weekly rows carry a commit *count* and are expanded to one row per commit before
binning, or the monthly figure would count weeks.

**One file, not four, because of alignment.** All four axes render at identical left and right
positions on one `xlim`. Separately saved panels would each be cropped to their own tick labels and
drift out of register.

**Size: 89.4 × 32.0 mm as saved** (Figure 1 g): a 79 mm wide plot frame (`TIMELINE_FRAME_WIDTH_MM`),
and the four tracks span exactly the 20 mm height of the technical row's frames in step 01, with fixed
1.0 mm gaps. Four shades of blue from light to dark. The thin
tracks are what force hand-placed axes, a measured inter-track gap, one y tick per track (the top
value, on the left), track names written inside each frame at its left end, x ticks on the bottom
track only with "Year" under them, and
summing away any category breakdown. The figure sits near the height at which matplotlib's `tight_layout`
refuses to run; the script warns if a future change crosses that line.

**Vertical gridlines only.** The year rules are what the shared axis is for. Horizontal rules
cross them every couple of mm at this track height and read as texture rather than as a scale.

**No workflow-runs track.** GitHub deletes run records after ~13-14 months, so that series would
start only in 2025-06 and be empty across three quarters of a six-year axis. Verified: `eos4e40`
was created 2020-11 but its oldest surviving run was 2025-07-08 — the floor tracked retention, not
repo age. The collector no longer fetches them.

**Partial month trimmed from the plot, kept in the data.** The collection date falls inside a
month (2026-12-05: 5 days into 2026-12); drawn as a full month it is a drop to near-zero at the right edge of three tracks, which
reads as the project stopping. The figure stops at the last complete month. **Nothing is dropped**
— `02_timeline_series.csv` keeps the partial month and the script prints what was held back
(0 commits, 4 issues on 2026-12-05). `02_snapshot.txt` gives all-time *and* as-plotted totals, because
they can differ (1,939 vs 1,935 issues on 2026-12-05).

**NaN handling.** The cumulative source series start in different months, so the joined frame has
leading NaNs in the people columns. Those are filled with 0 and made monotonic with `cummax()`,
never interpolated: they are integer counts of people, and a straight line between two months
would invent arrivals. A **trailing** NaN is left as NaN and means something else — that series
ends before the snapshot month. `models_cumulative` is blank for the partial month because step
01's series stops at the last month carrying an Incorporation Date, which is not the same claim as
"no models were added".

**Input.** The GitHub data is collected by this step with `--refresh` (public repositories only).

**Snapshot-dependent.** Unlike every other step, re-running this on a different day gives
different numbers. The collection date is in `data/raw/github_stats/snapshot.json` and copied to
`output/02_community_stats/02_snapshot.txt`. **Captions must carry it.**

## 03_chembl_models_performance.py
For each pathogen in `data/raw/chembl_model_reports/`, loads the 5-fold cross-validation reports,
computes mean ± std AUROC per model, and renders a per-model ROC-curve grid and paired rank
boxplots (plot classes in `src/plots_chembl_performance.py`). Outputs one summary CSV per pathogen
to `output/03_chembl_models_performance/`, plus PNG + vector PDF panels and a `figure_cells.json`
footprint manifest to its `individual_plots/` subfolder.
**`individual_plots/` are intermediate results.** 30 per-pathogen panels, far too many for the
paper; they exist to inspect every model. The condensed cross-pathogen figures that go in the paper
land at the top level of the output dir.
**Cross-pathogen consensus figure** (`pathogen_consensus_auroc`, top level): one row per pathogen —
a small **periwinkle** dot per retained model's mean CV AUROC, a grey min–max guide line at the house
0.5 pt, and a translucent red dot at the **mean** (the representative per-pathogen value), best on top.
The mean dot's
**area encodes the number of unique molecules** in the pathogen's ChEMBL dataset (`n_cleaned_inchikeys`
from the staged step-x01 `chembl_curation/general/27_chembl_coverage.csv`), area-scaled between a min
and max marker so small datasets stay visible. **No size key fits at this footprint** — the range
(currently 170 → 500,199 molecules) is printed on every run and belongs in the caption, or the size
encoding is decorative. The two-entry colour key sits inside the axes, upper left: rows run
worst-to-best upward so the top rows' marks are pushed right, leaving that corner the one region the
data does not reach. Dashed line = the step-12 retention floor (mean AUROC 0.7).
**Scaffold-split twin** (`pathogen_consensus_auroc_scaffold`, added 2026-11-09): the same figure for the
same 193 retained models, using each model's **scaffold-grouped** 5-fold CV AUROC from the companion
repo's step 09c (`09c_scaffold_vs_random/09c_delta_auroc.csv`, staged with the reports). It keeps the
random panel's row order so the two read side by side. Only per-model means are published for the
scaffold split, so there are no scaffold ROC curves or rank boxplots. Per-pathogen mean drop from random to
scaffold: 0.010 (*S. mansoni*) to 0.171 (*Campylobacter*, one model). Under the scaffold split 5 retained
models fall below the 0.7 floor (retention was decided on the random split, so they stay). The
per-pathogen summary CSVs carry the value as `scaffold_mean_auroc`.
**Both panels' x axis now runs 0.5–1.0** (was 0.68–1.0): 3 retained models score below 0.68 under the
scaffold split (lowest *M. tuberculosis* SP_0005, 0.515), and a shared axis keeps the shift readable.
The x-axis labels now name the split (`random-split CV AUROC`, `scaffold-split CV AUROC`).
**This is a summary of per-model CV AUROCs, not a per-compound consensus prediction** — the CV pools
share no held-out set, so a true ensemble AUROC is not computable here.
**Scope: upstream step 09, not step 10** (of `chembl-antimicrobial-models`). The staged per-pathogen folders are the pipeline's `09_reports`
(**196 trained models**), a superset of the **193** retained by upstream step 10. Three models were trained
and reported and *then* discarded for mean AUROC < 0.7 — `calbicans/588506` (0.578),
`hpylori/SP_catchall` (0.656), `pfalciparum/743093_merged2` (0.533). **All 196 are plotted, with no
visual distinction**; the verdict is instead recorded per model in the summary CSVs as `retained`
(bool) + `discard_reason`, joined from `10_reports/`. The other three step-12 discards are
`untrainable: min class 0 < 5 folds` and never produced a step-11 report, so they cannot appear.
Note *H. pylori* has only 2 step-11 models, one of which is discarded. The script prints a
196 = 193 + 3 reconciliation and warns if the staged `10_reports/` drifts out of sync with
`09_reports/`.
**Join key:** the report **file stem**, forced to `str` on both sides — 26 models are named with
digits only (e.g. `1242`), so joining on the in-file `model_name` column would type them as `int64`
and silently miss them.
**ROC grid: 6 columns.** Full 180 mm page width, so each ROC panel is a true 3 cm square cell and
the model-rich pathogens stay within a supplementary-page height (*P. falciparum* 52 models → 9
rows / 27 cm; *M. tuberculosis* 34 → 6 rows). No models are dropped from any figure.
**Rank boxplots: 4 models per 3 cm cell** (minimum 2 cells tall), which keeps ~7.5 mm of vertical
space per model — enough for the actives/inactives box pair to stay legible at every model count.
**AUROC colour scale fitted to [0.35, 1.0].** Curves are shaded by mean AUROC on a cobalt fading
colormap; the low anchor sits below the 0.5 chance level because fitting at exactly 0.5 renders a
chance-level curve white and invisible.

## 04_pathogen_circles.py
Draws the pathogen circles, a **Figure 2** panel: one grey circle per priority pathogen
(`config/pathogens_of_interest.csv`), holding one dot per model (packed with `circlify`) of
`config/model_training_sizes.csv`. Dot **area** is training-set size as `n ** 0.5` (`AREA_EXPONENT`),
on one scale across circles; dot colour is Source Type (Ready models of the Airtable snapshot). The grey
enclosure's area encodes nothing. Drawing code in `src/plots_pathogen_circles.py`; writes to
`output/04_pathogen_circles/`. History: drawn by step 01 until PR #8 removed it, restored in step 01
on 2026-12-05 from the code just before that PR, then moved the same day to this step of its own, next to
the ChEMBL model performance (output byte-identical throughout).
**Format (2026-12-05):** the page is exactly 75 × 75 mm (`cells=(2.5, 2.5)`; the axes fill the figure
and the save does not crop to content). All text is 6 pt; organism names are not italic in figures
(italics only in the manuscript text). The size key is one row of three circles (100, 10,000, 1,000,000
training compounds), smallest on the left, standing on one baseline with each value centred below,
under the title "Training compounds" (2026-12-06). Labels keep a
gap of 0.3 label heights between them, and are measured at 600 dpi, the save resolution.
**Layout rules (2026-12-05):** the pathogen circles are placed one by one, largest first, each touching
one already placed, at the spot nearest the cluster centre where it overlaps nothing, its outward
view is open and it closes no earlier circle's view (`_exposed_pack`). Distance counts sideways
1.6 times more than up and down (`_PACK_ASPECT`), and the second-largest circle goes under the largest,
so the cluster is taller than wide. So no circle is buried inside
the cluster, which `circlify`'s packing did to Campylobacter, Enterobacter, H. pylori and
M. tuberculosis. Every name sits outside its circle and is joined to it by a line, even when right
next to it; names avoid every other name and circle, and their lines avoid other circles where
possible. Names of circles on the left side of the cluster go above or below the circle, not to
its side (2026-12-06). Inside each pathogen circle of three or more models, the dots are turned so
the small ones sit at the top (2026-12-06; E. coli's small dots sat along its bottom). The Source
Type legend sits lower left and the size key lower right (2026-12-06), each flush with the
outermost name on its side, so neither sticks out past the names; the bottom limit lets the bubbles
drop between them. No label overlaps a dot or another label.

## 05_euopenscreen_validation.py
Evaluates how well the ChEMBL pathogen models predict the **EU OpenScreen** screening library from
the ChEMBL model predictions, and renders the figures. Analyses, all joined on SMILES:
(1) own-assay AUROC for the 7 organisms with an EU OpenScreen primary assay; (3) exclusive vs
shared-hit AUROC; (4) a model × EU OpenScreen assay AUROC matrix (off-diagonal = a model predicting
a *different* organism's data) plus a per-model specificity index; (4c) the label-only hit-promiscuity
distribution (how many actives are hits in 1, 2, … 7 pathogens); (4d) the summed consensus score
across the 7 models by hit class (inactive / exclusive / narrow / broad), the maximum
percentile-normalised score by plain activity, and (4e) the rank each exclusive hit's own model gives
it among the 7. Every model-based result has training-set compounds removed. Writes the summary CSVs
(including per-organism ROC-curve points and a leakage/overlap report) + `BasePlot` figures (png + pdf +
`figure_cells.json`) to `output/05_euopenscreen_validation/`. Analysis and figures are split, with
shared IO/metric primitives factored out: `src/eval_common.py` (load predictions, training keys,
merge + metrics), `src/eval_euopenscreen.py` (the EU OpenScreen analyses), `src/plots_euopenscreen.py`
(reads only the summaries).
**CoAdd is a separate step.** This script is EU OpenScreen only. The CoAdd validation (each model on
its CoAdd reference strain, both endpoints) lives in `src/eval_coadd.py` + `src/plots_coadd.py` and is
run by `06_coadd_validation.py` (documented below).
**Metrics:** AUROC, AUPRC, BEDROC(α=20), enrichment factor EF@1%/EF@5% — the ranking metrics matter
because external hit rates are very low (~0.01–0.4% active). Defined in `src/metrics.py` (ported from
the `new-modelling` repo).
**"Shared" organisms (7):** those with an EU OpenScreen primary assay — abaumannii, calbicans, ecoli,
efaecium, kpneumoniae, paeruginosa, saureus (`SHARED_ORGANISMS` in `src/default.py`, from
`primary_assays_manual.csv`). The other 8 models are ChEMBL-only and appear only as extra rows in the
cross-organism matrix (evaluated against the 7 assays, no own-assay diagonal).
**Labels — the primary assay only, one row per compound** (`load_euos_primary`). Read from
`02_binarised_assays/{primary_assay_id}.csv`, conclusive rows only (`bin ∈ {0,1}`), then collapsed to
one row per SMILES keeping the **highest bin ("Active prevails")**.
- **Not `02_merged/02_{code}.csv`.** That file is the union of *all* 5–6 live EU OpenScreen assays for the
  pathogen. The non-primary ones are small (~5,300 compounds vs ~101,000) but hit-**enriched 12×–60×**
  — they include academic compound batches and dose-response confirmation sets that run >50% active.
  Using it would multiply actives by 1.4×–3.5× (e.g. *A. baumannii* 57 → 199) and destroy the ~1e-4
  prevalence these ranking metrics are read against. The primary screen is the only uniformly
  screened, unbiased set. `02_merged` is used *only* for the InChIKey lookup here, and as
  `02_only_smiles.csv` for the prediction input.
- **Why the collapse.** The per-assay file is *measurement*-level (one row per assay well) and the
  library registers a few structures more than once as separate compounds, so those recur as repeated
  SMILES. Uncollapsed they were counted twice in `n_eval`/`n_active` and carried double weight in
  every metric, which put this loader ≤1 active out of step with the *compound*-level exclusivity
  subsets. Collapses are logged per assay: 2, 2, 0, 2, 7, 0, 2 rows for abaumannii, calbicans, ecoli,
  efaecium, kpneumoniae, paeruginosa, saureus.
- **The rule matches upstream deliberately** —
  `eu-openscreen-antimicrobial-tasks/scripts/02_binarise_and_merge.py::merge_pathogen_rows` uses the
  same max-bin rule when building `02_merged`; it just never applies it per assay. It decides one real
  case: *A. baumannii* has a **discordant** pair, two separately registered library compounds
  (EOS101879 @ 93.05 → active, EOS17004 @ 11.03 → inactive) sharing one structure and InChIKey. A
  replicate disagreement, now resolved to active by rule rather than by row order.
**Exclusivity (analysis 3):** uses the precomputed EU OpenScreen subsets in
`06_subset_data/exclusivity/` — "exclusive" = active in only 1 of the 7 primary assays (i.e.
organism-specific), "shared" (non-exclusive) = active in ≥2 (i.e. pan-active) — each scored against
the same primary inactives, with `n=` labels. This *is* the pan-active-vs-specific specificity test
(a drop toward 0.5 on the exclusive/specific bars = the model captures generic, not organism-specific,
activity); an on-the-fly recompute was checked to match these upstream subsets to ≤0.0002 AUROC, so
only this one is kept.
**Paper-figure panels (two rows of three).** `hit_promiscuity` (40 × 39.3 mm) and `euos_overlap`
(47 × 39.8 mm — wider so its library axis keeps a middle tick, plus a later +2 mm) have their own footprints
(`WIDE_PROMISCUITY` / `WIDE_OVERLAP`) and, more importantly, **fixed plot frames** (2026-12-06): all
six paper panels have a 26.0 mm tall frame, and widths match in pairs: `euos_overlap` and
`submodel_auroc_summary` 24.3 mm, `hit_promiscuity` and the model-rank panel 26.8 mm,
`hit_exclusivity_events` and `consensus_sum_by_hit_class_dedup` 24.1 mm (`FRAME_*` in
`src/plots_euopenscreen.py`). The page is built around the frame, so the files differ in size. 40 × 30 mm was tried and only works for
`hit_promiscuity`: `euos_overlap` has two x axes, whose ticks and labels eat its height twice, leaving
a 9.5 mm plotting area in which the 7 genus labels collided. Its axis names were then moved **inline**,
to the left end of each tick row (`Actives`, `Full library`), which cost nothing and took the plotting
area from ~19 to 25.8 mm. `hit_exclusivity_auroc` is at `EXCLUSIVITY_BARS` = `SMALL_SQUARE` + 4 mm of
width (~50 × 46 mm measured); the remaining three panels are at
`SMALL_SQUARE = (1.5, 1.5)` = 45 × 45 mm, below the step-03 row:
row A `hit_promiscuity`, `euos_overlap`, `exclusive_hit_model_rank_percentile_dedup`;
row B `consensus_max_percentile_by_activity_dedup`, `hit_exclusivity_auroc`, `submodel_auroc_summary`.
Three per row, not six — six at 45 mm is 270 mm against a 183 mm row. Measured crop widths: row A
127.1 mm, row B 128.3 mm, both clear of the 183 mm row. Stacked under the step-03 row (182.8 × 62.4 mm)
the three rows come to **148.4 mm of the 170 mm** page height (tallest panel per row: 62.4 + 39.8 + 46.2).
Everything else in this script keeps its larger footprint (inspection figures, not paper panels).

**Their legends are separate `*_key` panels** to place once in Illustrator: `euos_overlap_key`,
`exclusive_hit_model_rank_key`, `hit_exclusivity_auroc_key`, `submodel_auroc_summary_key`. Keys and
panels share their definitions so they cannot drift apart.

**Axis labels on those six are deliberately terse** — at 45 mm a sentence-length y label made
`consensus_max_percentile_by_activity_dedup` 77 mm tall. Model counts, dedup status and full phrasing
now live **in the caption**, so the caption is load-bearing for these panels.

**Active-set overlap (analysis 4b, `05_active_overlap.csv`):** label-only pairwise overlap between
the 7 assays' active sets. The hit-sets overlap substantially (most actives are pan-active), which is
*why* the cross-organism AUROCs (analysis 4) are high — high off-diagonal AUROC reflects shared
promiscuous hits, not necessarily cross-organism prediction. Read the two together.
**Two measures, table only** (the `active_overlap_jaccard` and `active_overlap_containment`
figures were removed on 2026-12-01; not used in the paper), because the active sets are very unequal
(14 for *P. aeruginosa* up to 378 for *S. aureus*): `jaccard` = |A ∩ B| / |A ∪ B| is symmetric, but
the union denominator lets the larger set dominate (*P. aeruginosa* shares 13 of its 14 actives with
*A. baumannii* and still scores only 0.22); `containment` = |A ∩ B| / |A| is directional
(paeruginosa→abaumannii = 93%, abaumannii→paeruginosa = 23%).
Compounds are matched on the **raw SMILES string** (consistent with analysis 4c; the leakage report
matches on InChIKey instead).
**Hit promiscuity (analysis 4c, `05_hit_promiscuity.csv` + `05_promiscuous_hits.csv` +
`hit_promiscuity`):** label-only, per-compound counterpart of the Jaccard view — for every distinct
EU OpenScreen active, in how many of the 7 primary assays it is a hit. **Decisions:** hits are
counted from the **primary** assays only (one assay per pathogen, so the axis runs 1–7); compounds
are matched on **SMILES**, consistent with the overlap analysis; and **all 588 distinct actives are
counted** (the union across assays), with no testing-coverage filter. 52 of them have a conclusive
result in fewer than 7 assays, so their count is a lower bound — nothing is dropped, but those
compounds are tallied per bin in `n_incomplete_coverage` and each compound carries its own
`n_assays_tested`. Result: 390 / 108 / 45 / 20 / 11 / 12 / 2 molecules hit 1…7 pathogens, i.e. two
thirds of hits are organism-specific singletons and only 2 compounds hit the whole panel. The
figure uses a log y axis (the distribution spans two orders of magnitude) with counts annotated.
**All multi-model analyses are leakage-filtered (2026-12-01, user-directed cleanup).** Analyses
4d–4e compare the 7 models against each other, so every compound present in **any of the 7 models'
ChEMBL training sets** is removed before they run (`shared_training_inchikeys` + `euos_inchikeys`;
all classified compounds carry an InChIKey, and a compound without one would be kept and logged
rather than dropped on missing information). **Any-model, not own-model,** filtering: leakage in a
*non-own* model inflates that model's score and pushes the own model *down* the ranking. Both classes
are filtered alike so comparisons stay like-for-like (inactives 100,436 → 97,162, actives 588 → 428
on the 2026-12-06 snapshot). The former `full/` variants, which kept training-set compounds, were removed;
`05_leakage_report.csv` still records how many compounds and actives overlap with training.
**Summed consensus score by hit class (analysis 4d, `05_consensus_sum_dedup_{boxstats,actives}.csv`
+ `consensus_sum_by_hit_class_dedup`):** for every library compound the 7 shared-organism models'
`consensus_score` values are summed (range 0–7; only compounds scored by all 7 models are kept, so
the sums are comparable), then compared across classes taken from the **primary** assays only:
`inactive` = `bin == 0` in every assay where it has a conclusive result and active in none,
`exclusive` = hit in exactly 1, `narrow` = hit in 2–3, and `broad` = hit in more than 3 (i.e. the
shared/non-exclusive hits of analysis 3 split by breadth). **Cutoff:** the narrow/broad boundary is
`NARROW_MAX_PATHOGENS = 3` in `src/default.py` — a requested classification, not a fitted value.
Compounds with no conclusive primary result cannot be classified and are reported as
`n_unlabelled_excluded`. Leakage rises steeply with promiscuity (17% of exclusive hits are in a
training set, 40% of narrow, 69% of broad), so the broad class is the one that thins out most — the
caption must carry the class counts. Boxes are drawn from precomputed statistics (the inactive class
is never shipped per-molecule) with the actives overlaid as jittered points, seeded with
`RANDOM_SEED`.
**Maximum within-model percentile, active vs inactive
(`05_consensus_max_percentile_dedup_{boxstats,actives,roc}.csv` +
`consensus_max_percentile_by_activity_dedup`, `consensus_max_percentile_roc_dedup`):** the same
compounds, aggregating each compound's 7 scores with `max` and collapsing to two classes — `inactive`
as above vs `active` = a hit in ≥1 pathogen. Each model's score is first replaced by its percentile
within that model's own library distribution, because the raw scores are not calibrated to a
common scale across models (raw library medians range 0.074 to 0.208 on the 2026-12-06 snapshot).
That maximum is then
**re-ranked over the library**, because the maximum of 7 values is high by construction (for 7
independent uniforms E[max] = 7/8); re-ranking is monotone, so it changes no ranking metric and only
makes the axis readable. Shares the analysis core (`_consensus_scores_with_hit_counts`) and the
panel base (`ScoreByHitClassPlot`) with the summed variant.
**Aggregate choice** (decided on the non-deduplicated data; values below recomputed on the
2026-12-06 snapshot, deduplicated in brackets). `max` was compared against mean, median,
2nd-highest, top-2/top-3 mean and max−mean on active-vs-inactive separation (descriptive AUROC):
max-percentile 0.833 (0.794) and top-2 mean 0.835 (0.795) lead, plain `max` on raw scores gets 0.795
(0.749) (so normalisation is worth ~0.04 AUROC), and averaging over more models loses separation
(mean-percentile 0.780 (0.742)) because an organism-specific hit has one high score and six mediocre
ones. Not aggregating at all — one observation per (compound, pathogen) pair scored by that
pathogen's own model, as a within-model percentile — separates best (0.854 (0.814)) but changes the
unit of observation, so it is recorded here as an option rather than plotted.
**Own-model rank for exclusive hits (analysis 4e, `05_exclusive_hit_model_rank_dedup.csv` +
`05_exclusive_hit_model_rank_dedup_compounds.csv` + `exclusive_hit_model_rank_percentile_dedup`):**
for each exclusive hit (active in exactly 1 primary assay, so exactly one of the 7 models is the
"right" one), the 7 models' scores are ranked best-first and the position of the hit pathogen's own
model is recorded — rank 1 means its own pathogen scores it highest, and so on to 7 (chance =
n / 7, in the CSV's `n_chance` column and the caption). Ranked on **within-model percentiles**,
because the raw `consensus_score` values are not calibrated to a common scale across models. On raw
scores, the model ranked first for an exclusive hit is spread across all 7 (of 322 hits:
*K. pneumoniae* 65, *C. albicans* 52, *E. coli* 48, *P. aeruginosa* 46, *S. aureus* 45,
*E. faecium* 44, *A. baumannii* 22). The CSV also carries the `raw` ranking for reference; only the percentile one is
drawn. Ties are resolved with `method="min"` (best case for the true pathogen) and counted in
`n_tied_scores`.
**Bars are stacked by the hit's own pathogen** (`n_<code>` columns in the summary CSV, colours from
the step-03 `pathogen_activity_ratios` hues, so one pathogen has one colour across steps). **Read
segments with care:** they scale with how many exclusive hits each pathogen has (totals in the
`exclusive_hit_model_rank_key` legend), so a big segment is not a per-pathogen effect. Per-compound
ranks are in `05_exclusive_hit_model_rank_dedup_compounds.csv`.
**Output layout.** The top level holds only what has no leakage dimension — the label-only tables
(`05_active_overlap`, `05_hit_promiscuity`, `05_promiscuous_hits`) and the leakage audit
(`05_leakage_report`). Every model-based result sits under `deduplicated/` (`DEDUP_SUBDIR` in
`src/default.py`). Each dir has its own `png/`, `pdf/` and `figure_cells.json`. The five long-form
metric tables (`05_euopenscreen_auroc`, `_roc`, `05_hit_exclusivity`, `_percentiles`,
`05_cross_organism_euos`) are computed with a `set` column (`raw` / `dedup`) and only the `dedup`
rows are written. `individual_performance/` is a separate analysis family and keeps its own layout,
with both variants in its `set` column.
**Leakage:** single-model metrics remove the compounds in that model's own ChEMBL training set, read
from `data/raw/chembl_model_datasets/{code}/*.csv` (the `output/07_datasets/` folder of
`chembl-antimicrobial-models`, staged by `00_download_data.py`). If that folder is absent, the dedup
tables are written empty and the multi-model analyses are skipped (logged).
**Headline score:** `consensus_score` where present; single-dataset pathogen models (campylobacter,
hpylori, ngonorrhoeae) have no consensus and expose one output column, which is used as the headline
(logged). Multiple outputs with no consensus would be skipped, never silently averaged.
**Partial data:** missing prediction files are skipped with a logged message. The EU OpenScreen
predictions are complete (15/15 models); the script re-runs cleanly if any are re-generated.
**Individual sub-model performance** (`individual_performance/` subfolder): per shared pathogen, looks
at every sub-model output column (not just `consensus_score`). One panel per pathogen: each
sub-model's AUROC on the pathogen's own assay (dedup, dot plot, consensus starred) — a wide spread
means members differ in quality. (The per-pathogen Spearman correlation heatmaps between sub-model
scores were removed on 2026-12-01; not used in the paper.)
A **cross-pathogen summary** (`submodel_auroc_summary`, top-level figure) overlays, per organism,
every sub-model's own-assay AUROC (small dots) with the `consensus_score` as a larger bubble —
the whole-hub view of where the consensus sits within its ensemble's spread.
**No eos3dys analysis (removed 2026-11-30):** the CoAdd model was not part of the
cluster run, so its EU OpenScreen validation was removed from this step.

### Score-distribution boxes

**No fills, and `inactive` is silver** — a background class of 97,162 against 428 should not
carry the visual weight of a finding. The activity panel is 40 x 31.5 mm; 1.05 cols is the floor
while the tick labels keep their `(n = ...)` counts, which are kept deliberately.

**Boxes with points are unfilled.** Only `inactive` keeps a fill — it has ~10^5 compounds and is
never shipped per-molecule, so there is nothing to reveal behind it. Every class that ships points
shows its swarm through an unfilled box, matching the step-01 technical boxes. Previously all
classes were filled, hiding the 428 active points behind their own box.

**The `consensus_max_*` box stats carry an `auroc` column** and the panel prints it (0.7937 on the
2026-12-06 snapshot). **It cannot be derived from the shipped actives.** The "AUROC = mean percentile of
the positives" identity needs the percentile ranked over the evaluated set, but this score is ranked
over the whole library and then filtered — and the filtering is not random, since dedup drops high
scorers preferentially. The shortcut gives 0.7795 against a true 0.7937.

**A ROC curve accompanies the box panel** (`05_consensus_max_percentile_dedup_roc.csv`, 800 thinned
vertices). Same data as the boxes, read as a retrieval trade-off rather than a pair of
distributions — the curve reaches TPR 0.5 at roughly FPR 0.07, i.e. half the hits are recovered in
the top ~7% of the library.

### Hit-exclusivity event plot (`hit_exclusivity_events`)

The same analysis as the `hit_exclusivity_auroc` bars, shown as a distribution instead of a
summary: one vertical line per hit at its percentile in that organism's model ranking, periwinkle
lane for shared hits and amber for exclusive, with the pair of AUROCs printed to the right as
`shared / exclusive`, each value in its lane's colour. 40 × 40 mm (`EVENT_SQUARE`), smaller than
the ~49 mm AUROC panel because the value column sits outside the axes. Reading: mass pushed to the right = hits upranked. A respectable-looking bar
can be a handful of hits at the very top over an otherwise flat spread, and only this panel
distinguishes the two.

**The right axis is not a second variable.** AUROC is the mean rank percentile of the positives,
so the printed number is where the lane's centre of mass sits. The export asserts that identity
(`_check_percentiles_match_auroc`) rather than trusting it.

**Lines, not a density — deliberately.** *P. aeruginosa* exclusive has n=1 and *E. faecium* n=4.
A smoothed curve over one point invents a shape; one tick per compound cannot. It also avoids
picking a bandwidth or a bin width.

**No genus labels — it is placed against `euos_overlap`'s.** Both panels take their row order from
one `overlap_row_order` helper (`n_active` ascending), and this panel's axes height and y limits
are matched to that panel's so the rows line up. Label suppression and row order are a single
decision in the code, so unlabelled rows in the wrong order cannot happen.

**`*` = AUROC over 10 hits or fewer** (P. aeruginosa shared n=3 and exclusive n=1, E. faecium
exclusive n=4, A. baumannii exclusive n=8). Flagged, not filtered — **the caption must define the
mark.**

**Layout is measured, not hand-tuned.** The AUROC column's distance from the plot is derived from
the rendered width of the widest value, leaving a 3 pt clearance. The hand-set offset it replaced
wasted ~4 mm, which on a 40 mm panel cost 45% of the plotting area.

**New summary CSV:** `05_hit_exclusivity_percentiles.csv`, one row per active
(`pathogen, code, eosid, subset, set, inchikey, smiles, percentile`), 732 rows for dedup. Written
next to the AUROC record it unpacks.

**Tolerance note:** the AUROC-identity check runs at `tol=1e-4` and cannot be tightened —
`metrics.compute_metrics` stores `round(auroc, 4)`, so the comparison is against a value already
quantised to 1e-4 and the measured worst deviation is 4.98e-05, which is the rounding rather than
a defect.


## 06_coadd_validation.py
The mirror of step 05 on **CoAdd**: the public ChEMBL pathogen models scored against CoAdd
growth-inhibition / MIC labels, from the same ChEMBL model predictions. Writes to
`output/06_coadd_validation/`; analysis in `src/eval_coadd.py`, figure in `src/plots_coadd.py`.
CoAdd is richer (many strains/cutoffs per organism), so this first version is deliberately narrow —
**shared organisms on their reference strain only**.
**Organisms (8 in `COADD_REF_STRAINS`, 7 with an AUROC):** every organism with both a ChEMBL model
and a CoAdd reference strain — the 7 EU OpenScreen-shared ones **plus S. pneumoniae** (`ATCC700677`).
efaecium and spneumoniae are **MIC-only** (no single-point file, so `inhib_50` is skipped and logged).
efaecium gets no AUROC: its only endpoint, `mic_10`, has 0 actives among 72 compounds
(`06_coadd_leakage_report.csv`).
**Endpoints:** the reference strain at two headline cutoffs — `inhib_50` (≈ ChEMBL single-point 50%)
and `mic_10` (≈ ChEMBL dose-response 10 µM) → own-strain AUROC bars per organism, grouped by endpoint
(`06_coadd_auroc.csv` + the `coadd_shared_auroc` figure).
**Leakage** (`06_coadd_leakage_report.csv`): overlap between each model's ChEMBL training InChIKeys
and its CoAdd reference-strain data; metrics reported `raw` + `dedup` as in step 05.
**Not evaluated here:** the CoAdd model `eos3dys` (scoring it on CoAdd labels would be in-sample).
**Partial data:** missing CoAdd prediction files are skipped
with a logged message; re-runs cleanly once they are added.
**Cross-organism outputs** (the 6 reference strains with an `inhib_50` file, `COADD_HITSET_ENDPOINT`;
step-05 plot classes reused): hit promiscuity (`06_coadd_hit_promiscuity.csv` +
`06_coadd_promiscuous_hits.csv` + `coadd_hit_promiscuity`, actives by number of strains hit),
exclusive vs shared hit AUROC, dedup only (`06_coadd_hit_exclusivity.csv` +
`coadd_hit_exclusivity_auroc` + key), and training-set overlap over library and actives
(`coadd_overlap` + key, the analogue of `euos_overlap`). Not built: the full multi-strain /
multi-cutoff CoAdd matrix, model × strain AUROC matrix / specificity index, ROC grid and
per-submodel breakdown.

## 07_score_matrices.py
Builds the foundation of the correlation analysis: the full-library prediction matrix cache. All
annotation models were run by `00_download_data.py` on the same ~1.35M-compound reference library
(`data/processed/isaura_preds_ref_library/`), aligned on the `key` hash — a clean rectangular
matrix. **Defines the named matrix**, one row per compound and one column per `selected == Yes`
endpoint (**315** as the config stands), and caches it as `07_score_matrix_full.parquet` (418
columns: every endpoint the selection references, Yes and No). Every downstream step re-derives whatever
scaled/row-normalized variant it needs from that cache in memory (column z-score or rank-percentile,
then row L2 or L1 normalization — `src/eval_correlations.py`'s `scale_matrix`/`row_normalize`); none
is written to disk as a CSV. Writes to `output/07_score_matrices/`.

```
python 07_score_matrices.py   # parquet cache + mean-rank figure  (~5 min)
```

**A `--write-matrix-csvs` flag used to export five scaled/normalized matrices as CSVs (~23.5 GB,
~1 h 54 m) — removed 2026-09-01** (see "Pipeline reorganization" below), after confirming it had
gone unused since being added: only 3 of the 5 variants were ever consumed by anything, even
in-memory, and none was ever read back from disk by any script. Kept for the record, since the
reasoning still applies to any future "materialise a variant" request: `named`, `zscore_l2rownorm`
and `rankpct_l1rownorm` fed step 09's Jaccard matrices; plain `zscore` and plain `rankpct` (no row
normalization) never had a consumer at all, because top-N Jaccard depends only on each column's own
internal ranking, and both column scalings are strictly increasing *per column* — neither can change
a column's top-1000 set, so their Jaccard matrices are provably identical to the unscaled baseline's
(step 09 asserts this at runtime rather than assuming it). Deriving the 3 real variants from the
parquet in memory measured at **55 s** total (2026-08-07, this hardware) against **~84 s** to read
the equivalent CSVs back — cheaper every run, with no risk of the materialised copy drifting out of
sync with the config (which happened once: the CSVs sat at 260 columns while the selection said 300).

**Key decisions, for review:**
- **Which endpoints:** only `selected == Yes` rows of the manually curated
  `config/endpoint_selection.csv`. That file, not any automatic organism/model filter, is the single
  source of truth. Template generator: `tools/build_endpoint_selection_template.py`.
- **Pathogen codes** come from `config/pathogens_of_interest.csv` where available (15 of 58 organisms);
  the remaining 43 (mostly single-model gut-microbiome species) get a mechanical fallback — first letter
  of genus + species epithet, lowercased (`Bacteroides caccae` -> `bcaccae`). Every fallback is printed
  for audit, and a code collision raises rather than silently merging two organisms.
- **Column scaling vs. row normalization are independent transforms**, composed in that order. The two
  row norms are deliberately *different*: L1 suits the non-negative percentile matrix (giving a
  compositional vector — each endpoint's relative share of that compound's activity), L2 suits the
  signed, mean-centred z-score matrix (the norm cosine similarity is built on). L1 on signed data has
  no equally clean reading.
- **Caveat, not a cutoff:** row normalization amplifies a compound whose profile is near-flat/near-zero
  everywhere (small vector / small norm). Expected for the technique, but such a profile must not be
  read as strong endpoint preference. Rows with a degenerate norm (< `ROW_NORM_EPS` = 1e-12) divide to
  inf/NaN and are counted and reported — never dropped or clipped. None occur in the current selection.
- **Pre-existing missing values are kept, not imputed.** 12,208 of 1,355,109 compounds lack one
  endpoint: 12,193 lack `ecoli__eos8bpb__activity_score` and 15 lack `pfalciparum__eos4zfy__maip_score`
  (no compound lacks both). Each is normalized over its 314 available endpoints and the missing cell
  stays NaN. Counted and printed; nothing filled or dropped.
- The raw prediction CSVs (~15 GB) are read at most **once**, into `07_score_matrix_full.parquet`.
- **The `260`-based numbers throughout the step 07–11 and 13–16 sections below were measured under the earlier
  260-endpoint selection.** Steps 07–11 and 13–16 were rebuilt from scratch at 300 endpoints on 2026-08-06; where
  a re-measured value is known it is given alongside, but treat any bare `260`/`67,600`/`26,260` as
  historical. Steps 07–12 were rerun at 315 endpoints on 2026-12-06; their current values are from
  that run.

### Mean percentile rank per compound (merged in from a former standalone script, 2026-08-06)

Collapses the rank-percentile matrix along its columns to one number per compound — its **mean
percentile rank** across all selected endpoints — and shows the distribution over the full library as a
histogram. Answers "how highly does this molecule rank, on average, across everything we predict".
Writes `07_mean_rank_per_compound.csv`, `07_mean_rank_quantiles.csv` and the
`07_mean_rank_distribution` panel (PNG + PDF + `figure_cells.json`) into `output/07_score_matrices/`.
Figure class in `src/plots_matrix_analyses.py`.

**Why it lives here now:** it needs the named matrix and the `rank_pct` scaling, which this script
already builds from the parquet cache, and it consumed nothing else. As a separate step it rebuilt
the same matrix from the same parquet a second time. The mean-rank block is **skip-if-exists** on
`07_mean_rank_per_compound.csv`. The former `scripts/07_mean_rank_distribution.py` was removed from
the tree (recoverable via `git show <rev>:scripts/07_mean_rank_distribution.py`), and its stale
260-endpoint `output/07_mean_rank_distribution/` was deleted.

**Key decisions, for review:**
- **Mean, not sum.** The request was phrased as a column-wise sum; the reported quantity is the mean,
  which is what "average rank" means and keeps the value on the interpretable [0, 1] percentile scale.
  They differ only by a constant factor — multiply by `n_endpoints` for the sum.
- **The centre of this distribution is fixed by construction, not a finding.** Each percentile-rank
  column has mean ~= 0.5, so the grand mean of the row means is ~= 0.5 necessarily (observed **0.5000**
  at 315 endpoints). Only the **spread and shape** carry information: observed **SD 0.1322** against the
  ~0.0163 that 315 mutually independent endpoints would give — a ~8.1x inflation — over a range of
  **0.1415–0.8730**, i.e. no compound ranks in the top decile of everything nor the bottom decile of
  everything. (Earlier selections: 307 endpoints, SD 0.1305, range 0.1495–0.8645; 300 endpoints,
  SD 0.1289, range 0.1518–0.8616.) What that inflation means substantively (shared chemistry, correlated training data,
  genuine broad-spectrum compounds) is **not** something these numbers settle.
- **Quantiles** at 315 endpoints: 0.1922 / 0.2340 / 0.2853 / 0.3977 / 0.5014 / 0.6010 / 0.7142 / 0.7702
  / 0.8158 for the 0.1st, 1st, 5th, 25th, 50th, 75th, 95th, 99th and 99.9th percentiles.
  (At 300: 0.1973 / 0.2379 / 0.2887 / 0.4004 / 0.5023 / 0.5997 / 0.7059 / 0.7580 / 0.8017.)
- **No rows dropped for missing values** — the 12,208 partially-scored compounds (see above) are
  averaged over the 314 endpoints they have, with
  `n_endpoints` per row in the CSV so they stay visible. NaN-skipping mean, never zero-filled.
- Follows the standard publication figure convention (`BasePlot`, PNG + PDF + `figure_cells.json`).
  **This is the only figure step 07 produces**, so `figure_cells.json` in that folder holds exactly one
  entry.
- Previous 260-endpoint values, for comparison: mean 0.5000, SD 0.133, range 0.140–0.869.

### Pipeline reorganization — 2026-09-01
*History note: step numbers and script names below are as they were on its date; today's numbers are in the map at the top of this file.*

Steps 05-12 were renumbered and one script split off, to fix a real circular dependency and match
the numbering to the order the scripts actually need to run in (previously: 08 pathogen Jaccard, 09
projection, 10 physchem matrix, 11 abx matrix, 12 cytotox matrix, 13 curated predictions, 14 AUROC
matrix, 15 the per-endpoint audit — now: 08 property matrices *(new)*, 09 pathogen Jaccard, 10
projection, 11 abx figures, 12 cytotox figures, 13 curated predictions (now including physchem's
stats/figures), 14 AUROC matrix, 15 the per-endpoint audit unchanged).

**The cycle, found and verified two ways** (reading `08_reference_library_projection.py`'s old guard
directly, and cross-checking output file timestamps, which showed live staleness — step 09 had been
rerun after step 12 last consumed an older version of its output): the old step 09 (projection) hard-
exited unless the old step 14's output already existed, checked *before* it computed anything — but
step 12 needed the old steps 11/12's matrices, and those steps' own scripts needed step 07's
chemical-space background to draw their figures, in the same script that built their matrix. So
`09 → 14 → {11, 12} → 9`, a genuine cycle: no valid run order existed for a from-scratch build.

**The fix has two parts:**
1. **`06_property_matrices.py` is new** — it pulls the matrix-building (and only the matrix-building)
   out of the old steps 10/11/12 into one foundational step, the same "build once, cache, everyone
   re-slices it" pattern step 05 already applies to the bioactivity matrix. Steps 09-11 and 12 now
   read a cache here instead of rebuilding a matrix themselves, so 13 and 14 no longer need any
   figure-drawing script (10/11/12) to have run at all — only 07 and 08.
2. **Step 08's (was 09's) hard exit on step 12's output moved from the top of the script to just
   before the one panel that needs it** (the matrix-14-matched UMAP figure) — every other output of
   that script has no dependency on step 12 and is produced regardless; the one panel now falls back
   to the script's own ranking with a printed note if step 12 hasn't run, rather than blocking
   everything. See that step's section below.

**True run order now: 07 and 08 first (either order) → 09, 10 → 11, 12, 13 → 14 → [rerun 10 for its
bonus panel, optional] → 15.** Nothing is circular any more.

**Folded in at the same time, per explicit decision:** the former standalone `08_physchem_matrix.py`
is gone — its matrix moved into `06_property_matrices.py` and its stats/figures moved into
`11_curated_predictions.py`, since physchem's matrix now feeds only that one downstream analysis
(physchem was dropped from the AUROC matrix on 2026-09-02). `scripts/xx_group_jaccard.py` and
`scripts/xx_non_abx_matrix.py` — confirmed genuine members of this family, reading step 06/07's
outputs — keep their `xx_` prefix for now (not renumbered in this pass) but had their internal path
references updated so they still run.

**Also fixed, while in this code:** a real bug in `figure_cells.json` handling —
`plots_predictor_performance.py` (4 entry points, used by step 11) and `plots_auroc_matrix.
save_overlap_matrix_figure` (step 12) each opened `figure_cells.json` with `"w"` rather than merging
with what was already on disk, which can silently truncate a manifest that another figure in the
same output directory already wrote (this is what step 11's new physchem figures would otherwise
have clobbered, since they now land in the same folder). Both now route through the existing
`plotting_utils.merge_figure_cells` helper, already used correctly elsewhere (e.g.
`save_auroc_matrix_figure`). Also fixed: `plots_abx_projection.py` redefined `_pivot`/`_grid_extent`
instead of importing them from `plots_projection.py` (now imports); two stale docstring headers
mislabelling `eval_predictor_performance.py` and `plots_auroc_matrix.py` as "Step 12"/"Step 13" when
they back steps 11/12; and `plots_tox_projection.py`'s header, stale since cytotox absorbed the
toxicity-projection step on 2026-08-06 but still saying "Step 11" (it backs step 10).

**Step 05's `--write-matrix-csvs` flag removed, same day, on review.** The flag (and the `VARIANTS`
dict / CSV-writing loop behind it) was confirmed unused since being added — no code in the repo ever
read one of the five exported CSVs back, and only 3 of the 5 variants had ever been consumed even
in-memory. See step 05's section above for what was removed and why the reasoning still holds for
any future request to materialise a variant.

## 08_property_matrices.py

The physchem, abx and cytotox full-library score matrices, built once and cached — the same
"read raw prediction CSVs once, cache as a matrix, everyone downstream re-slices it" pattern step 07
already applies to the bioactivity matrix, extended to the other three model families
(`config/physchem_models.csv`, `config/antibiotic_resemblance.csv`, `config/cytotoxicity_models.csv`).
No figures, no chemical-space background — pure matrix-building, engine functions reused unchanged
from `src/eval_property_matrix.py` (physchem, cytotox) and `src/eval_abx_matrix.py` (abx). Writes
`08_physchem_matrix_named.csv` + `08_physchem_endpoint_stats.csv`, `08_abx_matrix_full.parquet` +
`08_abx_matrix_named.csv` + `08_abx_endpoint_stats.csv`, and `08_cytotox_matrix_named.csv` +
`08_cytotox_endpoint_stats.csv` to `output/08_property_matrices/`. Ran in **~13 s** on a warm abx
parquet cache (2026-09-01, this hardware): abx reuses its cache in 0.2 s, physchem and cytotox each
rebuild from their (much smaller than the pathogen library's) raw prediction files in a few seconds.

**Added 2026-09-01 to fix a real circular dependency.** *(History note: step numbers as they were on 2026-09-01; today's map at the top of this file.)* Before this step existed, steps 08, 09 and 10
each built their own matrix from raw predictions *and* drew a figure that needed step 7's chemical-space
background in the same script. That made steps 09/10 (and therefore step 12, which read their matrix
output) depend on step 7 having run — and step 7 itself depends on step 12's output for one panel
(the matrix-14-matched UMAP). The result was a genuine cycle (`9 → 14 → {11,12} → 9`), verified two
ways: reading `08_reference_library_projection.py`'s old guard directly, and cross-checking output
timestamps, which showed live staleness (step 09 had been rerun after step 12 last consumed an older
version of its output). Splitting matrix-building out of 10/11/12 into this one foundational step
breaks the cycle completely: steps 11 and 12 now read straight from here and no longer need any
figure-drawing script (10, 11, 12) to have run first. See the `08_reference_library_projection.py`
section below for the other half of the fix (the one remaining forward reference, now non-blocking).

**Column naming**: `{family}__{model_id}__{column_name}` — physchem, abx, cytotox — the same
three-part shape as the pathogen matrix (step 07, prefix = pathogen code), so all four families join
column-wise on `key`. **Un-normalized only** in all three: no scaling or row normalization, since
that is a decision for whoever joins the blocks downstream (step 16), not this step. Nothing is
dropped or imputed; missing values are counted in each family's `*_endpoint_stats.csv`.

**Physchem (`eos4djh`, 22 descriptors)**: these are *calculations, not predictions* — deterministic
RDKit-family arithmetic, so unlike the other two families there is no model error, no training set
and no leakage dimension; a caption must not describe them as "predicted". All 22 are kept even
though 5 are near-redundant (signed off, not an oversight): `n_rings`, `n_aliphatic_rings`,
`n_aromatic_rings` and `n_saturated_rings` are each exactly the sum of their two
carbocycle/heterocycle components on 100% of rows, and `n_radical_electrons` is 0 for all but ~1
compound in 5,000. Anything fitting a model or reading a correlation matrix off this block should
drop those five first. Upstream spelling kept: `n_aliphatic_heterocyles`/`n_aromatic_heterocyles`/
`n_saturated_heterocyles` are misspelled in Datamol itself; the config matches the real CSV header
rather than correcting it, or the lookup would miss.

**Abx (55 endpoints across 4 models)**: same layout and machinery as the pathogen matrix builder,
factored into its own module (`src/eval_abx_matrix.py`) because it has no organism dimension (a
constant `abx` group code fills the pathogen slot) and its endpoints are almost all discrete (54 of
55 are binary flags or small integer counts; only `abx_score` is continuous). Cached as its own
parquet (`08_abx_matrix_full.parquet`) via `build_full_library_matrix`, same mechanism as step 07's
cache.

**Per-endpoint stats: one shared function for all three families, since 2026-09-01.**
`eval_abx_matrix.endpoint_stats` and `eval_property_matrix.property_endpoint_stats` were near-
duplicate implementations of the same full-library summary (n_unique/min/max/mean/n_nonzero/
pct_nonzero/n_nan), differing only in how they were called (a `sel` DataFrame vs. a bare endpoint-
name list) and that the abx version was missing `median`/`std`. Unified onto
`property_endpoint_stats` — the abx callers (this step and step 13) now pass
`list(matrix.columns)` + `config_csv=<selection path>` instead of a `sel` frame, and
`eval_abx_matrix.endpoint_stats` was deleted. **`08_abx_endpoint_stats.csv` and
`09_abx_endpoint_stats.csv` gained `median` and `std` columns** as a result — additive, verified by
rerunning both steps and confirming every other value unchanged (same 19-endpoint cap count, same
Fisher enrichment numbers). Also fixed while in this code: `08_property_matrices.py` and
`10_cytotox_matrix.py` now import `default.TOX_PREFIX` (`"cytotox"`) instead of hardcoding the
literal string a constant already existed for.

**Cytotox (24 endpoints across 4 models: `eos42ez`, `eos7m30`, `eos3le9`, `eos3dys`)**: every column
here *is* a prediction, unlike physchem — the two must not be treated interchangeably. `eos7m30`'s
own 8 physicochemical columns stay `No` in the config so `eos4djh` remains the single physchem
source and no two blocks can disagree about molecular weight or logP. Carrying the model ID matters:
two models score HepG2 (`cytotox__eos42ez__cytotoxicity_hepg2` vs.
`cytotox__eos3le9__ic50_hepg2_72h_5um_rank`) and the column name is what keeps them distinguishable.


### Pipeline reorganization — 2026-09-02
*History note: step numbers and script names below are as they were on its date; today's numbers are in the map at the top of this file.*

A second renumbering, on top of the 2026-09-01 split above: **09 becomes bioactivity-only, and the
AUROC matrix moves from slot 14 to slot 10** (previously: 09 pathogen Jaccard, 10 projection, 11 abx
figures, 12 cytotox figures, 13 curated predictions, 14 AUROC matrix, 15 the per-endpoint audit — now:
09 pathogen Jaccard *and* the per-endpoint audit (merged), 10 AUROC matrix, 11 projection, 12 abx
figures, 13 cytotox figures, 14 curated predictions *and* the endpoint confounder check (merged)).
**07, 08, 09, 10, 11, 12, 13, 14 — 8 scripts, down from 9** (the former standalone
`15_bioactivity_endpoints.py` no longer exists as its own file).

**The insight, found by reading the actual code rather than assumed:** the former step 15's headline
metric — each activity endpoint's AUROC against its own pathogen's peer endpoints, i.e. "can this
endpoint uprank the compounds its siblings call active" — is computed by
`eval_predictor_performance.activity_self_performance`, which reads **only the step-05 bioactivity
matrix**. It never touches step 06's physchem/abx/cytotox data at all. It only used to live inside the
(property-predictor) step 11 because it shared target-binarization code with that analysis, not
because of a real data dependency. Splitting it out means step 07 now answers "do a pathogen's
endpoints agree with each other" **twice, at two granularities** (per-pathogen Jaccard, unchanged from
before; per-endpoint Jaccard *and* AUROC, absorbed from the former step 15) using **nothing but step
07** — no property data enters step 07 at all.

**The AUROC matrix (old step 14), by contrast, is *not* bioactivity-only** — it deliberately merges in
2 confounder columns (`cytotox_rank_sum`, `abx_rank_sum`) from step 06 by design, so it doesn't belong
inside a bioactivity-only step either. But it only ever needed steps 05 and 06, so it can move much
earlier than its old slot 14 with no new dependency. Moving it to slot 10 — right after 09, right
before the projection step — means the projection step's one AUROC-matched UMAP panel (see that
step's section) now has its dependency satisfied on the very first pass through the pipeline; no more
optional rerun.

**The confounder check (also former step 15)** — which endpoints' "hits" are really tracking a
physchem/abx/cytotox property rather than genuine pathogen-specific bioactivity — genuinely does need
property-predictor data, so it moved to step 12 instead, run after that step's own predictor-
performance analysis has produced `12_predictor_performance.csv`. It is **not** re-merged into step
09's per-endpoint ranking table this pass ("for the moment", per the same review that decided this
split) — it is written as its own `12_endpoint_confounders.csv` and printed alongside step 07's
ranking for the weakest endpoints, joined at read time rather than at write time.

**True run order now: 07 and 08 first (either order) → 09, 10 → 11 → 12, 13, 14.** Every step needs at
most 07 and 08, plus, for step 09's one bonus panel, step 08 (which now always runs immediately
before it). Nothing is optional or circular.

**Verified at every step, by re-running and diffing against the pre-reorg output before deleting it:**
step 07's per-pathogen Jaccard numbers unchanged; its newly-absorbed per-endpoint Jaccard/AUROC
specificity table (`07_endpoint_quality.csv`, 255 rows) numerically identical on every shared column
to the old `12_endpoint_quality.csv`, including the MTB known-answer check; step 07's directed pairs
CSV (64,770 rows) and per-pathogen summary (12 rows) identical; step 08's `08_auroc_matrix_phylo.csv`
byte-identical to the old `12_auroc_matrix_phylo.csv`; step 09's AUROC-matched UMAP panel confirmed to
complete on the first pass (no "step 08 missing" fallback message); step 12's
`12_predictor_performance.csv` (31,007 rows) and `12_curated_predictor_performance.csv` (840 rows)
byte-identical to the old step 13's; step 12's new `12_endpoint_confounders.csv` numerically identical
on all 255 endpoints (predictor, value and deviation) to the `confounder_*` columns the old
`12_endpoint_quality.csv` carried. `xx_group_jaccard.py` and `xx_non_abx_matrix.py` both re-run clean
against the new paths (the latter's dependency on the AUROC matrix, `output/08_auroc_matrix/
08_auroc_matrix_phylo.csv`, updated accordingly).

**A real, pre-existing bug found and fixed while renumbering:** `src/plots_property_matrix.py`'s
physchem-UMAP figure name was hardcoded `f"11_{method}_top{top_n}_physchem"` — a stale prefix from
before either reorg — so it silently wrote `11_umap_top1000_physchem.png` into step 12's own output
directory instead of `12_umap_top1000_physchem.png`, undetected because nothing checked the figure
name against its own step number. Fixed to `f"12_{method}_top{top_n}_physchem"` and re-verified.

## 09_bioactivity_endpoints.py

**Ties at the top-1,000 cutoff (2026-12-17, user-directed).** Steps 09–12 take each endpoint's top
1,000 compounds with one rule, `eval_correlations.topn_indices`: every compound above the 1,000th value
enters, and the places left are filled from the compounds tied at that value in a random order seeded by
`RANDOM_SEED` and the endpoint name (as step 19 does). Before, the choice among ties was whatever
`np.argpartition` returned, and it differed between machines (step 12's E. coli overlaps moved by 1–5
compounds between two computers). Of the 315 selected endpoints, 124 need a choice among ties, but only 6
take 10 or more of their 1,000 from ties: `eos7s53:ds_prob_active` takes all 1,000 (3,703 compounds share
its top value), `eos60mw:leishmania_mlp` 223 and `eos60mw:leishmania_rf` 120, then `eos4an7`
(`chembl_dose_response_chembl3137666`, 29), `eos9eyo` (`chembl_dose_response_0`, 13) and `eos5eya`
(`consensus_score`, 10). The switch moved step 09's overlaps by up to 17 compounds and BEDROC by up
to 0.04, step 11's predictor metrics by up to 0.023 and step 10's AUROC cells by up to 0.0014. Steps
13–16 use pandas `nlargest`, which keeps the first tied compound in library order and was already the same on every machine.

### Part 1 — per-pathogen top-1000 Jaccard

Asks whether endpoints of the SAME pathogen pick out the same compounds more than endpoints of
DIFFERENT pathogens do. For every pair of the 268 endpoint columns, the Jaccard overlap of their
top-1000 highest-scoring compounds, aggregated per pathogen into a same-vs-different box pair.
Figure in `src/plots_matrix_analyses.py`; writes the 315x315 baseline Jaccard matrix (reused
downstream), a per-pathogen summary CSV, and PNG + PDF to `output/09_bioactivity_endpoints/`.
**Key decisions, for review:**
- **Cutoff: top 1000** of 1,355,109 compounds per column — user-directed.
- **Scope: the 15 curated pathogens of interest** (`config/pathogens_of_interest.csv`), replacing the
  former `min<K>`-endpoint thresholds on 2026-08-07 (user-directed). **268 of 315 columns, 15 of 58
  pathogens**; the other 43 pathogens / 47 columns are removed *entirely*, ceasing to be
  different-pathogen partners too, not merely losing their own box. The 58th pathogen is
  *E. faecalis*, new with `eos3f8h` on 2026-08-11 and **excluded by design** — it is absent from
  `config/pathogens_of_interest.csv`, so its one column is dropped here (user-confirmed).
  **This narrows the comparator and a caption must say so:** a pathogen's crimson box is now against
  the other 14 priority pathogens only, **not** against all 57, so "specific to this pathogen" here
  means "relative to the other priority pathogens". The old `min5` figure compared against every
  pathogen that cleared the bar, including the gut-microbiome organisms.
  **Two of the 15 have a single endpoint** (*Campylobacter*, *H. pylori*), so no same-pathogen pair
  exists and they carry a crimson box only, with `same_median = NaN`. They are **kept, not dropped**:
  for a pathogen on the priority list, having too little in the hub to assess is itself the result,
  and hiding the row would hide it. The run prints them by name every time.
  Superseded values, for reference: `min5` was 249 of 300 columns / 12 of 57 pathogens, `min2` 259 /
  16, and at `min2` `bfragilis` topped the ranking at 0.5026 on a *single pair*.
- **Pathogen codes: the two configs were aligned at source (2026-08-07).**
  `config/endpoint_selection.csv` spelled two organisms `Campylobacter spp` / `Enterobacter spp`
  while `config/pathogens_of_interest.csv` said `Campylobacter` / `Enterobacter`. The name lookup
  therefore missed and `_pathogen_code` fell through to its mechanical fallback, coding them **`cspp`**
  and **`espp`** — which both mislabelled two of the 15 in this figure and would have made a filter on
  the config's `code` column silently drop them. The selection config was edited to match (7 rows), so
  the codes are now `campylobacter` and `enterobacter` everywhere and every lookup is an **exact
  match**. `default.PATHOGEN_ORGANISM_ALIASES`, which existed only to paper over this, was removed
  along with its use in `src/eval_predictor_performance.py`.
  **Do not reintroduce substring matching** if they ever diverge again: `Candida albicans` would
  capture *C. glabrata*, and `Streptococcus pneumoniae` would capture *S. parasanguinis* and
  *S. salivarius*. Fix the spelling instead. `pathogens_of_interest_nodes` **raises** if any of the 15
  fails to resolve, so a future rename fails loudly rather than quietly shrinking the figure.
- **Only the baseline variant is computed and published — trimmed from 3 to 1 on 2026-09-01.**
  `zscore_l2rownorm` and `rankpct_l1rownorm` (row-normalized on top of z-score/rank-percentile
  columns) used to get their own full Jaccard computation, summary CSV and figure alongside
  `baseline`, but nothing downstream ever read either one — only `baseline` (this step's own
  per-organism-class aggregation, Part 2 below). They were a genuine robustness check (does row-normalizing change which
  pathogen looks "specific"?), not dead weight, but at ~2x the compute of baseline alone
  (**~2m07s → ~74s** on a from-scratch build, this hardware) for 2 figures nobody consumed, they were
  cut on review. Recoverable from `git log` if that question needs revisiting.
- **A cheaper, separate check is still run and kept: does *column* scaling alone ever change a top-N
  Jaccard set?** Unrelated to the row-normalized variants above — it never row-normalizes anything.
  Top-N Jaccard depends only on each column's own internal ranking, and both of step 07's column
  scalings (z-score, rank-percentile) are strictly increasing per column, so in exact arithmetic
  neither could change any column's top-1000 set. The script **asserts** this at runtime rather than
  assuming it, over the same cached matrix it already holds (no extra I/O), and the assertion earns
  its keep: baseline == rank-percentiled holds exactly, but baseline == z-scored comes back
  **False** — `(x - mean) / std` in float32 reorders near-tied values in exactly **one column of 300**
  (`lmajor__eos60mw__leishmania_mlp`, 155 of its top-1000 members shift), touching **156 of 90,000
  cells**, max absolute difference 0.001032 and mean 0.000599 over those cells. Re-verified on the
  300-endpoint rebuild: still that one column and no other, and baseline == rank-percentiled differs
  in **0 of 90,000** cells. (At 260 endpoints it was 138 of 67,600.) **On the 315-endpoint rebuild the
  two check verdicts are unchanged** (z-scored `False`, rank-percentiled `True`, now over
  315x315 = 99,225 cells), but the script prints only those verdicts, so the per-cell counts above
  were **not** re-quantified at 315 and still describe the 300 build. Note the difference floor is
  ~1/2000 = 5e-4, the granularity of a Jaccard over two ~1000-element sets, so any comparison
  reporting differences below that is reading float noise — e.g. from a CSV round-trip rather than
  the in-memory arrays the assertion uses.
- **Same-model pairs are included** (the literal "each column against all others"). This matters at
  pathogen level: **3 of the 15** (`enterobacter`, `spneumoniae`, `efaecium`) have
  `n_same_pairs_excl_same_model == 0` — every same-pathogen pair they have comes from one model's multiple
  output columns, so their box is that model agreeing with itself and says nothing about cross-model
  specificity. `enterobacter` tops the baseline ranking (0.4010) on exactly that basis, so **the top row
  of the figure is an artifact, not a finding** — the first row with genuine cross-model signal is
  `ecoli` at 0.0584 with 214 cross-model pairs. The summary CSV carries
  `same_median_excl_same_model` alongside `same_median`; read them together.
- **Linear x-axis** (user-directed). Values bunch near zero so the different-pathogen boxes render as thin
  slivers, but exact-zero pairs are shown rather than silently dropped by a log axis. Nothing is filtered.
- **Plain matplotlib, not the 3 cm-cell publication grid** — a deliberate, user-approved departure from
  `docs/figure_conventions.md`, since the per-pathogen endpoint and pair counts on the y-axis go illegible
  at page width. PNG *and* PDF are still written; the vector copy is the readable one.

### Part 2 — per-organism-class Jaccard (absorbed from the former standalone `xx_group_jaccard.py`, 2026-09-02)

Part 1 one level up: the same top-1000 Jaccard question asked of an **organism class** rather than a
pathogen. Do all the Gram-negative endpoints agree with each other more than with the Gram-positives,
the fungi and the rest? That is the level at which cross-organism transfer would show up. A pure
re-aggregation of Part 1's own in-memory Jaccard matrix and summary — nothing is recomputed, nothing
is re-read from disk, and it runs in seconds.

**Scope: the 15 pathogens of interest** (user-directed, matching Part 1), **268 endpoints in 6
classes**.

**Four of the six classes are a single organism, and that has to reach every caption.** Mycobacteria
is *M. tuberculosis* alone, Helminths *S. mansoni* alone, Fungi *C. albicans* alone (21 of 21
endpoints), Protozoa *P. falciparum* alone (63 of 63). For those four, "same class" and "same
pathogen" are the same set of pairs, so their `same_median` is a verbatim copy of Part 1's and their
same-class-different-pathogen box is empty. **Only Gram-negative (8 organisms) and Gram-positive (3)
carry information the per-pathogen figure does not already show.** Rather than caveat this in prose,
the script *asserts* the four copies against Part 1's own in-memory summary — if the class join were
wrong those medians would stop matching, so the degeneracy doubles as the correctness check.

**Three boxes per class, not two.** `same` is dominated by within-pathogen pairs that Part 1 already
published, so the box carrying the new information is **`same_excl_same_organism`** — same class,
different pathogen. `same_excl_same_model` is carried too, for continuity with Part 1 and because it
matters *more* here: a class pools several models, so its internal agreement can be one model
agreeing with itself across two organisms.

**Result:** Gram-negative same-class median 0.0272, falling to **0.0256** once within-pathogen
pairs are removed (3,486 -> 2,796 pairs), against a different-class median of 0.0005. Gram-positive:
0.0050 -> 0.0040 (820 -> 495 pairs) vs 0.0010.

**No threshold** — sorted by specificity, never filtered, as in Part 1. The figure is plain
matplotlib, matching `pathogen_jaccard_figure`, so the two read as one diagnostic family; a class with
one organism simply draws no middle box, which is the visual form of the degeneracy. Engine
`src/eval_group_jaccard.py`, figure `group_jaccard_figure` in `src/plots_matrix_analyses.py`. Writes
`09_group_jaccard_top1000_summary.csv` (6 rows), `09_group_jaccard_pairs.csv` (directed pairs), and
`09_group_jaccard_top1000` (png/pdf, diagnostic, no `figure_cells.json` entry).

**Shared-code change (from when this was `xx_group_jaccard.py`):** `eval_correlations.
pathogen_metric_boxes` / `pathogen_metric_summary` gained an optional `exclusions` mapping (default
`{"same_excl_same_model": "same_model"}` = Part 1's behaviour exactly), which `eval_group_jaccard`'s
class-level aggregators reuse rather than duplicate. Verified as a no-op on Part 1's own output.

### Part 3 — per-endpoint agreement audit (absorbed from the former standalone `15_bioactivity_endpoints.py`, 2026-09-02)

Per-**endpoint** agreement audit: can each endpoint uprank the compounds its own pathogen's other
endpoints call active? The per-pathogen Jaccard figure above (Part 1) and this step's own AUROC
self-performance figures (below) both report **one number per pathogen**, so an individual endpoint
that behaves badly is averaged into its pathogen's box. This section regroups the same pair
statistics **by endpoint** instead.

**AUROC self-performance is computed fresh here, bioactivity-only.** Each activity endpoint's
**raw, un-binarized** score is used as a predictor against every OTHER endpoint's top-1000
binarized version as the target — 315 x 315 AUROCs, via
`eval_predictor_performance.run_activity_self_performance`, which reads **nothing but the step-07
matrix**. This is the key architectural fact behind the 2026-09-02 reorg (see the "Pipeline
reorganization" note above): the self-performance engine never touches step 08's physchem/abx/cytotox
data, so it belongs here, in a bioactivity-only step, rather than beside the property-predictor
analysis in step 11. Writes `09_activity_self_performance.csv` (all 315 targets) and
`09_pathogen_subset_self_performance.csv` (the 15 pathogens of interest, consensus models collapsed
to one column per model — 268 endpoints -> 78, 12 consensus / 66 single). Self-pairs (an endpoint
against its own binarization) are 1.0 by construction — verified min 0.999002, max 1.000000 over all
315 — kept in the CSVs as a correctness check, excluded from both figures below.

**Two more figures, moved here from the former property-predictor script since their
data is bioactivity-only. Both now read the SAME 15-pathogen, consensus-collapsed subset (78
endpoints, 6,084 pairs, 6,006 after removing self-pairs) — 2026-09-02, user-directed, narrowed from
the original all-56-organism version so "cross-pathogen" means one of the other 14 priority
pathogens, not any of the other 43 organisms in the full selection, and so a pathogen's box can never
be dominated by one model's dozens of correlated sub-assays (the same reason the consensus collapse
exists at all — see `pathogen_subset_endpoints`):**
- **`09_performance_activity_by_organism`** — one box per pathogen (15) over its endpoints' AUROCs
  against every OTHER endpoint's binarized version, points coloured by whether the target belongs to
  the same pathogen (612 same-pathogen vs 5,394 cross-pathogen pairs). Points are subsampled at 400
  per colour per box (seeded with `RANDOM_SEED`); the box itself uses all values.
- **`09_performance_pathogen_subset`** — the same 78-endpoint pool, one box per **endpoint** rather
  than per pathogen, ordered by pathogen then by median within it, labelled `{pathogen} - {endpoint}`
  — the finer-grained view that lets a pathogen's consensus score and its individual assay endpoints
  sit side by side rather than being pooled into one box.

**Minimum endpoints: >5** (`MIN_ENDPOINTS = 6`). A pathogen with 5 or fewer endpoints cannot support
a per-endpoint peer distribution — with 3 endpoints each one is judged on 2 peers. Keeps **12 of the
15** pathogens of interest / **263 endpoints**; drops *N. gonorrhoeae* (3), *Campylobacter* (1) and
*H. pylori* (1). Per the contract of `pathogens_of_interest_nodes` and `multi_column_pathogen_nodes`,
this removes those three **entirely**, so they stop being cross-pathogen partners too: the
`diff_median` here is against the other **11** pathogens. That is narrower than Part 1's other-14,
which is itself narrower than the all-57 comparator the pre-2026-08-07 figures used. A caption must
say so — "specific to this pathogen" here means "relative to the other 11 priority pathogens".

**Consensus columns are kept, and are not fair comparators.** A `consensus_score` column aggregates
the very sub-endpoints it is scored against, so its agreement with them is inflated by construction.
It is kept (flagged `is_consensus`) as its pathogen's within-block ceiling rather than dropped or
collapsed. This differs deliberately from `pathogen_subset_endpoints` above, which collapses each
model to its consensus column for the two performance figures: that reduction is what this analysis
exists to look inside. The behaviour is as expected — **11 of the 12 consensus columns are the
single strongest endpoint of their pathogen** — which is also the check that the ranking is oriented
correctly. The exception is reported: `eos8v1a` (*S. mansoni*) ranks 3rd weakest of 11.

**Same-model peers are INCLUDED** in every headline statistic, matching Part 1's "each column
against all the others". Where one model supplies most of a pathogen's endpoints this measures a
model agreeing largely with itself, so every row carries `n_same_model_peers` and the pathogen
summary carries `n_single_model` (endpoints with no cross-model peer at all). Two blocks are
single-model outright — Enterobacter (6 endpoints, all `eos9bpi`) and *E. faecium* / *S. pneumoniae*
(9 each) — and Enterobacter topping the specificity ranking is the same artifact already flagged for
Part 1's figure, not a finding. The directed pairs CSV keeps its `same_model` flag, so the
same-model-excluded view can be recovered without recomputing either matrix.

**No threshold, no flag column, no filtering.** The outputs are rankings; deciding which endpoints
are genuinely off is a scientific judgement. The one count reported, `n_below_chance_peers`, is a
definition — AUROC < 0.5 means the peer's actives were ranked below its inactives — not a chosen
cutoff. `TAIL_N = 40` in `plots_endpoint_quality` is a **display** limit on the diagnostic figure
only: the axis label states "weakest 40 of 263" and the full ranking is in the CSV.

**Median, not mean**, throughout, following Part 1's `same_median` / `diff_median` convention. The
two differ enough to matter: MTB's `chembl_single_point_7` is 0.4755 as a mean and 0.4876 as a
median, and `eos43d6:consensus_score` is 0.8334 vs 0.8561. These values are not asserted in the
script; the known-answer check below guards the MTB medians as a whole.

**Checks, all of which would otherwise fail silently rather than raise:**
- **Endpoint counts** are asserted against `config/endpoint_selection.csv` joined to
  `config/pathogens_of_interest.csv`, not against a hardcoded list.
- **Known answer:** every one of MTB's 48 endpoints must match a direct `groupby` on this step's own
  `09_activity_self_performance.csv` using *its own* organism columns — an independent path from the
  config-organism → code → named column → endpoint-key mapping this step builds. Currently exact
  (max deviation 0.0).
- **Cross-metric:** Jaccard and AUROC specificity must be positively rank-correlated, since they
  measure the same thing by different means. Spearman ρ = **0.523** (p = 6.7e-20). A near-zero value
  would mean the join between the two naming conventions
  (`{pathogen}__{model}__{column}` for Part 1's Jaccard matrix, `{model}:{column}` for the
  self-performance frame) is wrong and every endpoint has someone else's Jaccard.

**What it currently shows:**

**6 of 263 endpoints rank their own pathogen's actives below chance** (median AUROC < 0.5). The
weakest is `eos21dr:chembl_dose_response_6` (*A. baumannii*) at 0.372. Three are MTB's
(`eos43d6:chembl_single_point_6` 0.466, `chembl_dose_response_09` 0.477, `chembl_single_point_7`
0.488); the others are `eos8lcw:chembl_dose_response_5` (*S. aureus*, 0.477) and
`eos8jx6:chembl_dose_response_3` (*C. albicans*, 0.492). Every one is a `chembl_*` sub-assay column,
none is a consensus column, and all six sit in blocks dominated by same-model peers (9 of 13 to 34 of
47 peers from the same model).

At pathogen level the ranking is *C. albicans* (0.620) < *S. aureus* (0.638) < **MTB (0.675)** <
*K. pneumoniae* (0.750) < ... < *S. mansoni* (0.956) < *Enterobacter* (0.964). MTB is third from
last on AUROC and last on Jaccard specificity. The two metrics can disagree because Jaccard is a hard
top-1000 set overlap and AUROC uses the whole ranking.

**51 endpoints have a negative AUROC specificity** and 22 a non-positive Jaccard specificity — they
agree with other pathogens' endpoints at least as much as with their own. That is reported, not
filtered; in the specificity panel the negative-AUROC ones sit above the diagonal.

**Outputs:** `09_endpoint_quality.csv` (263 rows, weakest first — the confounder columns the former
step 12 carried here are gone; step 11 now writes its own confounder table, see that step's section),
`09_endpoint_pairs.csv` (68,906 directed rows carrying both metrics and the `same_model` flag),
`09_pathogen_endpoint_summary.csv` (12 rows), and five figures in `png/` + `pdf/`
(`09_endpoint_upranking`, `09_endpoint_specificity`, `09_performance_activity_by_organism`,
`09_performance_pathogen_subset` — all four `BasePlot`s with a `figure_cells.json` footprint — plus
`09_endpoint_ranked_tail`, a plain-matplotlib **diagnostic** sized in inches by its row count, since
it carries one label per endpoint and cannot stay legible at page width).

**`09_endpoint_specificity` is the only specificity panel (2026-12-06, user-directed).** It plots
each endpoint's median AUROC against its own pathogen's endpoints (x) and against other pathogens'
endpoints (y). Individual endpoints are very small dots in the class colour, consensus columns are
larger dots with a dark edge, and the key uses short class names (Gram−, Gram+, Mycobacteria, Fungi,
Protozoa, Helminths). Only the identity diagonal is drawn, with no chance lines at 0.5. The plot frame is fixed at 33.35 × 33.35 mm (2026-12-06). `09_auroc_top1000_pair_distribution` has a fixed 76.6 × 8.65 mm frame and no legend; its key is the separate `09_auroc_top1000_pair_distribution_key`.
The alternative panels (`_overlap`, `_bedroc` from 2026-09-03; `_mean`, `_mean_perc` from
2026-12-02) and their plotting code were removed. Their columns (`overlap_*`, `bedroc_*`,
`auroc_out_*_mean`, `auroc_out_*_mean_top25`) are still computed and written to
`09_endpoint_quality.csv` and `09_endpoint_pairs.csv`.

## 10_auroc_matrix.py
Collapses each organism's activity endpoints into **one score per organism**, then draws the AUROC
matrix: **15 organism rows x 17 columns** (the same 15 organism aggregates, then the two merged
property rank-sums, cytotox and abx — see "Merged predictors, dropped physchem" below for how the
matrix got here from an earlier 27-column/405-cell version). Each cell carries its printed AUROC.
Assembly and computation in `src/eval_auroc_matrix.py`, figure in `src/plots_auroc_matrix.py`; writes
to `output/10_auroc_matrix/`. Replaces an earlier per-endpoint 61 x 73 version, which was too dense
to read: a pathogen contributed up to 13 correlated endpoints, so its band said more about how many
assays it has than about the pathogen.
**Depends on nothing but steps 07 and 06** (2026-09-01 — see the "Pipeline reorganization" note
after step 07): the abx and cytotox columns are read straight from `08_abx_matrix_named.csv` /
`08_cytotox_matrix_named.csv`, not from steps 14/11's own output, which now only draw figures. This
is what breaks a real circular dependency the pipeline used to have (step 13 needs this step's
output for one panel; before this change, this step needed the abx and cytotox figure steps, which
needed step 13's background — a cycle).
**The merge:** an organism's endpoint columns are scaled to **percentile rank** within the full library
(`ORGANISM_MERGE_METHOD = "rank_pct"`) and then **averaged** (`ORGANISM_MERGE_AGG = "mean"`). Scaling
*before* aggregating is the point — raw scores from different models sit on unrelated ranges, and
averaging them directly would weight whichever endpoint has the widest one. Endpoints are the
consensus-collapsed 15-pathogen set (78 endpoints; 1-14 per organism).
**Two properties of the merge, recorded rather than corrected** — both follow directly from merging the
endpoints as selected: (1) **five organisms have exactly one endpoint** (Campylobacter, Enterobacter,
*E. faecium*, *H. pylori*, *S. pneumoniae*), so nothing is merged and their score IS that endpoint's
percentile rank — their row is not the same kind of quantity as *E. coli*'s 13-endpoint mean; (2) a ChEMBL
`consensus_score` is itself an aggregate over sub-models, so averaging it with individual assay endpoints
gives it equal weight to a single assay.
**Source:** step 07's **parquet cache**, re-scaled here — not `07_score_matrix_named_rankpct.csv`, which
is stale (260 columns, predating two config changes) and lacks several of these endpoints.
Step 07's own mean-rank section rebuilds from the parquet for the same reason.
**Colour: discrete 0.1-wide bins from 0.2 to 1.0, on a DIVERGING scale pinned to chance**
(`DivergingColormap("crimson_cobalt")`, reversed to cool-low / warm-high). Cool = below 0.5, near-white
at 0.5, warm = above. A diverging map is the right family here **because 0.5 is a real neutral with data
on both sides**: 15 of the 255 cells (5.9%) fall below chance, down to 0.405, meaning those predictors
rank actives *below* inactives — signal with a direction, not absence of signal. It would be the wrong
choice for a quantity with no natural centre, where the pale middle would land on an arbitrary value.
**The arms are unequal** (0.2-0.5 below chance, 0.5-1.0 above), so bin midpoints are mapped through a
two-slope normalisation that pins 0.5 to the colormap's centre. Sampling linearly across the whole range
instead would put the white point at 0.6 and quietly assert that 0.6 is chance.
**Nothing is clipped** — the 0.2 floor sits below the matrix minimum of 0.405 (0.395 in the non-abx
matrix). This reverses an earlier clip-at-0.5 setting, which flattened all below-chance cells (44 at
the time) into one grey bin.
*Colour history, since the choice was iterated:* `SpectralColormap("npg")` was tried first and rejected —
its hues carry no rank, so magenta (1.0) vs blue (0.8) vs red (0.6) gave a reader no way to tell high
from low, and red read as "hot" while sitting near the bottom. A monotonic `ContinuousColormap("plum")`
fixed the ordering but was visually poor. The diverging scale solves both and adds the below-chance arm.
**Gridlines are off.** stylia's article style draws a grid; over a filled heatmap it lands on top of the
cells and strikes through the printed values.
**Peripheral tracks:** block category, organism class and predictor model on the top edge; organism class
on the left. No swatch legend (user-directed) — the block track labels itself in place and the organisms
are named on both axes, but note the narrow class bands (Fungi, Protozoa, Helminths, Mycobacteria) are
unkeyed colour only. Track axes **share x/y with the grid**, which is what guarantees cell alignment.
### Second view: shared actives (`10_overlap_matrix_top{N}`)
The same 15 x 17 axes and annotation tracks, a different quantity: **how many of the row organism's
top-N actives fall in the column's own top N**. AUROC asks "does this predictor RANK the
row's actives highly across the whole library"; this asks how many of the very same molecules it puts
at the top. A predictor can do the first well without doing the second.

> **Superseded 2026-09-01:** the 100 and 10000 panels described below were dropped — the pipeline now
> draws only the top-1000 cutoff, and `OVERLAP_MATRIX_CUTOFFS` no longer exists in `src/default.py`.
> Kept here for the reasoning behind the non-uniform bins and the multi-cutoff comparison itself.

**Drawn at three cutoffs** (`OVERLAP_MATRIX_CUTOFFS` = 100 / 1000 / 10000), each its own CSV and
figure, because where the line is drawn changes the picture completely — this is the finding, not
noise. Over the 210 off-diagonal bioactivity cells:

| cutoff | off-diagonal range | median | cells sharing nothing | median as % of N | chance (`N²/n_total`) |
|---|---|---|---|---|---|
| top-100 | 0-59 | 0 | **164 of 210** | 0.00% | 0.007 |
| top-1000 | 0-724 | 3 | 58 of 210 | 0.30% | 0.7 |
| top-10000 | 7-4119 | 410 | **0 of 210** | 4.10% | 73.8 |

At top-100 most organism pairs share nothing at all; by top-10000 every pair shares something and the
median pair shares 410 compounds. **The three panels are not interchangeable**: chance overlap grows
as N², so at top-10000 a cell showing a handful of shared actives is *below* chance, while the same
count at top-100 is far above it. A caption must say which cutoff it is showing and what chance is
there.

Bin boundaries are rescaled per cutoff by `plots_auroc_matrix.overlap_bins(top_n)`, which scales
`OVERLAP_MATRIX_BINS` by `top_n / 1000` so each bin stays the same **fraction** of the cutoff and the
three panels stay comparable. Two boundaries are pinned rather than scaled: `0`, and `1` — the
sharing-nothing/sharing-something boundary, which is meaningful at every cutoff and would otherwise
be scaled away (at top-100 the second bin would land on 1 and collide with it). After rounding the
remaining boundaries are forced strictly increasing, since the naive scale collides at top-100
(10 -> 1, 25 -> 2.5). `overlap_bins(1000)` returns `OVERLAP_MATRIX_BINS` unchanged, and the top-1000
CSV is **byte-identical** to the single-cutoff version it replaces.

**The AUROC matrix is not triplicated.** It uses the whole ranking, so its cutoff only decides which
compounds count as positives; `ACTIVITY_BINARIZE_TOP_N` remains its single value.

**Cost:** the property CSVs are read **once** for all three cutoffs (`eval_auroc_matrix.predictor_tops`
takes a list and computes every cutoff from the column already in memory). Reading them per cutoff
would have tripled the step's I/O over several GB for no new data.

**Renamed outputs:** the single-cutoff `08_overlap_matrix.csv` / `.png` / `.pdf` were deleted on
2026-08-10 after confirmation. They are fully reproduced by the `_top1000` files — the CSV and PNG
were byte-identical, the PDF differed only in its embedded creation timestamp. Anything referring to
the old names needs updating to `10_overlap_matrix_top1000`.
**A raw count, not Jaccard.** Both sets have exactly 1000 members, so `J = i / (2000 - i)` is a
monotone re-expression of the same number and orders the matrix identically — the count is the one a
reader can act on ("749 of the 1000 shared"). **The measure is symmetric**, so the bioactivity block is
a symmetric matrix, unlike AUROC's.
**Bins are NON-UNIFORM** (`OVERLAP_MATRIX_BINS` = 0, 1, 10, 25, 50, 100, 200, 400, 750 at top-1000,
rescaled per cutoff as above), tuned to a heavily skewed distribution: at top-1000 the off-diagonal
counts run 0-749 with a **median of 7**, and two random 1000-compound sets out of 1,355,109 would
share ~0.7 by chance. Uniform bins would put most of the matrix in one class. No bin holds more than a
third. The colourbar uses **uniform** spacing so the narrow low bins stay readable.
**Colour was SEQUENTIAL cobalt** (a single hue), matching the overlap heatmaps in step 09 and the EU
OpenScreen validation, until the 2026-08-31 change below. Still sequential, not diverging, either
way: a count's neutral is 0, at the end of the scale rather than in the middle, so there is nothing
to diverge around.

**Multi-hue spectrum — 2026-08-31 (user-directed, iterated twice).** The original ramp was a plain
white → `cobalt` 2-stop gradient (`plotting_utils.sequential_cmap`), which never gets darker than the
named hue itself (`#457B9D`) — over an 8-bin scale the mid-to-high bins came out as similar
pale-to-medium blues, hard to tell apart. A single-hue white→cobalt→dark-navy 3-stop version was
tried first and rejected (**not what was wanted** — "I want you to use more than one color, it is a
spectrum"). **Now uses `plotting_utils.spectrum_cmap`** over `default.OVERLAP_MATRIX_SPECTRUM =
("amber", "turquoise", "cobalt", "periwinkle")`: white → amber → turquoise → cobalt → periwinkle, a
genuine multi-hue ramp. The four hues are ordered by **decreasing perceptual luminance** (amber 0.77
→ turquoise 0.64 → cobalt 0.45 → periwinkle 0.41), so the scale still darkens monotonically and reads
unambiguously as a magnitude gradient even though hue changes at each stop — the same principle
behind well-known multi-hue sequential palettes (e.g. `YlGnBu`), and NOT the same thing as a
qualitative/rainbow map: stylia's `SpectralColormap` cycles hues with no such ordering, which is
exactly why it was rejected for step 10's (diverging) AUROC scale — see that figure's colour history
above. **This is a deliberate departure from "every set-overlap figure in the paper reads on one
hue"** — step 10's overlap matrices no longer match step 09/05's plain cobalt sequential style, and a
caption should say so if the two are shown together.

**Sampled from 0.0, not the small legibility-margin offset other sequential scales in this repo use**
(`plotting_colors.count_shades`'s `headroom`): the 0-shared-actives bin is meant to read as true,
blank white, since 0 is a common, meaningful value here, not an edge case to keep visible — 23.8% of
bioactivity off-diagonal cells (50 of 210) are exactly 0 at top-1000 (76.2% at top-100 and 0% at
top-10000 when those cutoffs were last drawn, so the white bin was invisible in that panel by
construction, not a bug). All three cutoffs share this
colormap function, so the change applies to all three, not only top-1000.

**Linear colour scale for step 10 only — 2026-09-02 (user-directed).** The discrete, non-uniform bins
above are drawn with `spacing="uniform"` — every bin gets equal visual height regardless of its
numeric width — which is exactly what a LOG-scale colourbar looks like (values 1/10/100/750 evenly
spaced) even though nothing is actually log-transformed. Flagged as confusing, so **step 10's
`10_overlap_matrix_top1000_{hclust,phylo}` now use a plain continuous LINEAR scale instead**:
`OverlapMatrixPlot(..., continuous_color=True)` swaps `discrete_overlap_cmap`'s `(ListedColormap,
BoundaryNorm)` for `(plotting_utils.spectrum_cmap(OVERLAP_MATRIX_SPECTRUM),
matplotlib.colors.Normalize(0, top_n))` — same four-hue palette, same 0-is-white anchor, but colour
now varies smoothly and proportionally with the actual value, and the colourbar ticks are matplotlib's
own evenly-value-spaced defaults rather than the skewed bin boundaries.
**The non-abx section below (see "Non-abx robustness check") now uses this same `continuous_color=True`
scale too, as of the 2026-09-02 fold that absorbed it into this step** — it used to keep its own three
cutoffs at the discrete default (`continuous_color=False`), on the reasoning that its non-uniform bins
were the deliberate fix for this same skew and not what was raised here. Folding it in to draw the
exact same plots as this section overrode that: both now share the class
(`plots_auroc_matrix.OverlapMatrixPlot`) *and* the scale.
**Consequence, expected rather than a bug:** with a median of 7 shared actives (of 1000) and a real
max of 749, a strictly linear 0-1000 scale renders almost every off-diagonal cell pale — only the
high-overlap cells, mostly among the Gram-negatives and *S. aureus* (up to 749), read as strongly
coloured. That IS what "normal"
(linear) looks like on data this skewed; the discrete bins existed specifically to counteract it.
**Cell-annotation text colour** (white vs ink) is picked from the colormap's own relative luminance
crossing 0.5 (`plots_auroc_matrix._dark_threshold`, ≈682 of 1000 for this palette+cutoff) rather than
a guessed fraction of `top_n` — `spectrum_cmap` mixes hues of different intrinsic lightness, so
"darker" and "higher value" don't track each other as simply as they would for a single-hue ramp.

**The two Δ-marked property columns — SUPERSEDED 2026-09-02.** `Δmw`, `Δclogp`, `Δtpsa` used to flag
the three physchem columns whose own "top N" was defined as furthest-from-median rather than
highest-value. Physchem was dropped from the matrix entirely (see "Merged predictors, dropped
physchem" below), so this marker no longer applies to anything and the code that drew it has been
deleted, not just left unused. The two property columns that remain (`cytotox`, `abx sim`) are both
one-directional highest-value rank-sums and need no such marker.

### Both figures carry a mean row, and both blank their diagonal
**Mean row.** A separate one-row band under each grid gives the **column-wise mean**, i.e. how a
predictor does averaged over all 15 organisms. It is kept OUTSIDE the main axes rather than added as a
16th row, so it can never be mistaken for another organism, and it shares the x axis so it stays
column-aligned. It also carries the column tick labels, since appending a band below the grid occupies
exactly where those labels would otherwise sit.
**The diagonal is excluded from the mean.** Those cells are an entity against itself — 1.00 AUROC and
1000/1000 shared, by construction — so including them would inflate every bioactivity column by a
guaranteed maximum.
**The diagonal is blanked in both grids**, drawn as a **dashed cell**, which distinguishes "deliberately
not shown" from "no value". For the overlap matrix this also frees the scale: the largest real overlap
is 749, and keeping the diagonal at 1000 would spend colour range on a cell that cannot be anything
else. Follows the convention in step 09. **The true values, diagonals
included, are still in both CSVs** — blanking is a display choice, and the build-time diagonal assert
still runs on the unmodified matrix.

**Three build-time checks**, each of which would otherwise fail silently and still look plausible: every
aggregate column's mean must be ~0.5 (a mean of percentile ranks must be; catches scaling along the wrong
axis), the diagonal must be 1.0 across all 15 (an organism against its own binarization; doubles as a
transpose test), and no cell may be missing. The script exits rather than drawing if any fails.
**Nothing is excluded any more.** This previously dropped 3 `eos9ivc` *M. tuberculosis* endpoints that
were absent from a step-07 cache built before their prediction file was staged; the rebuilt parquet
carries all three, and step 10 now reports 255 cells with none missing. The guard that caused it is
still live and still worth knowing about: step 10 intersects the selection with the columns actually in
the cache (`available=cached`) and **silently proceeds with fewer endpoints** rather than failing, so a
stale cache shows up only as a lower endpoint count in the log.

### Row-order comparison — 2026-08-31, simplified 2026-09-01, simplified again 2026-09-02

**Current state (2026-09-02): `hclust` is GONE too — `phylo` is the only order the script produces.**
The `hclust`/`phylo` comparison below (kept from the 2026-09-01 simplification) did its own job in
turn: `phylo` is what was kept. What the script draws now: **2 figures total** —
`10_auroc_matrix_phylo` and `10_overlap_matrix_top1000_phylo`. The `10_phylo_dendrogram`
diagnostic was removed 2026-12-06 (user-directed); `08_hclust_dendrogram` was dropped earlier,
alongside `hclust`. `10_row_order_comparison.csv`
carries a `baseline_position` and a `phylo_position` column per organism (no heatmap is drawn from
the baseline order); the `hclust_position` column is no longer written. See "Merged predictors, dropped
physchem — 2026-09-02" below for the column-count change (27 → 17) that ran alongside this. The rest
of this subsection is the **history of how the `phylo`-only choice was reached** — it describes the
fuller comparisons that ran on 2026-08-31 and 2026-09-01 and are not what the script produces today.

**`config/organism_taxonomy.csv` verified against live NCBI Taxonomy — 2026-09-01.** The table was
originally hand-compiled from general microbiology knowledge, not queried from a database, and was
flagged at the time as needing a spot-check. It has now been checked directly against NCBI's
E-utilities (`esearch` + `efetch`, `db=taxonomy`, one query per organism, taxids: *A. baumannii* 470,
*Campylobacter* 194, *E. coli* 562, *Enterobacter* 547, *H. pylori* 210, *K. pneumoniae* 573,
*N. gonorrhoeae* 485, *P. aeruginosa* 287, *E. faecium* 1352, *S. aureus* 1280, *S. pneumoniae* 1313,
*M. tuberculosis* 1773, *C. albicans* 5476, *P. falciparum* 5833, *S. mansoni* 6183).

**7 of the 75 cells (15 organisms x 5 ranks) were wrong and have been corrected:**

| organism | rank | had | corrected to |
|---|---|---|---|
| *Campylobacter* | taxonomic_class | Campylobacteria | **Epsilonproteobacteria** |
| *H. pylori* | taxonomic_class | Campylobacteria | **Epsilonproteobacteria** |
| *S. aureus* | order | Bacillales | **Caryophanales** |
| *M. tuberculosis* | taxonomic_class | Actinomycetia | **Actinomycetes** |
| *C. albicans* | taxonomic_class | Saccharomycetes | **Pichiomycetes** |
| *C. albicans* | order | Saccharomycetales | **Serinales** |
| *S. mansoni* | order | Diplostomida | **Strigeidida** |

`Caryophanales`/`Pichiomycetes`/`Serinales` are genuinely recent NCBI reclassifications (Bacillales
and Saccharomycetes/Saccharomycetales are still the names in most textbooks and much current
literature) — this is exactly the *C. albicans* taxonomy-in-flux caveat flagged when the table was
first written, now confirmed rather than merely suspected.

**None of the 7 corrections changes any figure.** Verified directly: `phylogeny_organism_order` and
`phylogeny_class_linkages`'s linkage matrices are **byte-identical** before and after the fix, and a
full pipeline re-run produced a byte-identical `10_auroc_matrix_phylo.csv`. This holds for a
structural reason, not by luck: *M. tuberculosis*, *C. albicans* and *S. mansoni* are singletons in
their `organism_class` (nothing to order against), and the two corrections inside the 8-member
Gram-negative group and the 3-member Gram-positive group both replaced one "different from its
neighbours" label with another — *Campylobacter*/*H. pylori*'s wrong class still differed from the
Gammaproteobacteria/Betaproteobacteria of the rest of the group either way, and *S. aureus*'s wrong
order still differed from the other two organisms' `Lactobacillales` either way. The table is now
correct **and** the dendrogram/heatmap it drives were never actually wrong.

Rows kept the same `ORGANISM_CLASS_ORDER` grouping throughout; two alternative WITHIN-class orders
were added for comparison against the (then-)existing alphabetical default, applied to **both** the
AUROC matrix and all three overlap-matrix cutoffs (12 figures total: 3 orders x (1 AUROC + 3
overlap)). None of the three was meant to be a "final" order on its own — all three were written and
drawn so they could be read side by side, using the SAME `hclust`/`phylo` organism order for the
AUROC matrix and every overlap cutoff, so a given organism sat in the same row across all four matrix
families.

- **`08_auroc_matrix_hclust.*`** — hierarchical clustering (`scipy.cluster.hierarchy`, no new
  dependency) on each organism's full 27-column row profile, correlation distance (1 − Pearson r,
  `ORGANISM_HCLUST_METRIC`) with average linkage (`ORGANISM_HCLUST_LINKAGE`), leaf order tidied by
  `optimal_leaf_ordering`. Clusters by profile SHAPE — which predictors rank an organism high vs
  low — not by overall AUROC level. **Visibly recovers a block**: *E. coli*, *K. pneumoniae*,
  *A. baumannii*, *Enterobacter*, *P. aeruginosa* and *N. gonorrhoeae* land adjacent at mutual AUROC
  0.94–1.00, with *H. pylori* and *Campylobacter* (the two Campylobacterota, weakest links to the
  rest at 0.47–0.88) pushed to the group's edges.
- **`10_auroc_matrix_phylo.*`** — within each class, organisms are ordered by the tuple (phylum,
  taxonomic class, order, family, genus) from `config/organism_taxonomy.csv`, so organisms sharing a
  family or genus end up adjacent. **Originally described here as "a plain lineage sort, not a
  computed tree" — superseded 2026-08-31**, the same day, once the `10_phylo_dendrogram` diagnostic
  was added: `phylogeny_organism_order` now derives from `eval_auroc_matrix.phylogeny_class_linkages`
  (a real ultrametric tree built from the taxonomy table, see the row-order-comparison section
  below), not an independent sort — the two cannot disagree. Two divergences from a naive
  alphabetical/genus read are worth knowing: *Campylobacter* and *H. pylori* are placed together
  (both Campylobacterota, a phylum split out of Proteobacteria) ahead of the rest of the
  Gram-negatives, and *N. gonorrhoeae* (Betaproteobacteria) sits apart from the six
  Gammaproteobacteria that make up the rest of that class.
  **`config/organism_taxonomy.csv` was verified against live NCBI Taxonomy on 2026-09-01** — see the
  dedicated note in the row-order-comparison section below for the method and what it found.
- **Only Gram-negative (8 organisms) and Gram-positive (3) actually reorder.** The other four
  classes are singletons (Mycobacteria, Fungi, Protozoa, Helminths) and are — and must be — in the
  identical row position across all three CSVs; `10_row_order_comparison.csv` confirms this
  (`baseline_position == hclust_position == phylo_position` for all four).
- **`10_row_order_comparison.csv`** carries one row per organism with its class and its 0-based
  position under each of the three orders (computed once, on the AUROC matrix's row set, and reused
  for every overlap cutoff), so the three don't need opening side by side to compare.
- **Overlap matrices**: `10_overlap_matrix_top{100,1000,10000}_{hclust,phylo}.csv` reuse
  `eval_auroc_matrix.reorder_bioactivity_axes` unchanged — the overlap matrix has the identical
  `(organisms x organisms+predictors)` shape as the AUROC matrix, so no new reordering code was
  needed, only re-running the existing per-cutoff invariants (diagonal == `top_n`, bioactivity block
  symmetric) after reordering to confirm nothing was corrupted by the permutation.
- Every reordered matrix re-runs its baseline invariant checks before drawing (`diagonal_check` for
  the AUROC matrix, the diagonal/symmetry asserts for each overlap cutoff), and all of them route
  through the now-shared `plotting_utils.merge_figure_cells` so `figure_cells.json` accumulates all
  12 entries instead of the last writer truncating the manifest — the same bug class already fixed
  for step 10's abx grid, now caught here before it could bite (`save_auroc_matrix_figure` previously
  wrote the manifest with `"w"` on every call).
- **`08_hclust_dendrogram.*` and `10_phylo_dendrogram.*`** (2026-08-31; both since removed, the
  phylo one and `save_dendrogram_figure` on 2026-12-06, user-directed) — diagnostics, not
  `BasePlot`s on the 3 cm cell grid (same departure as step 09's `pathogen_jaccard_figure`), one
  horizontal dendrogram per class with 2+ organisms (only Gram-negative and Gram-positive draw
  anything), sized in inches by leaf count, drawn by the shared `plots_auroc_matrix.
  save_dendrogram_figure`. Neither is entered into `figure_cells.json`.
  - **`08_hclust_dendrogram`**: x-axis = 1 − Pearson correlation distance. Reads the exact same `Z`
    linkage that ordered the `hclust` heatmap rows (`eval_auroc_matrix.hierarchical_class_linkages`,
    factored out of `hierarchical_organism_order`), so the tree shown IS the tree the heatmap was
    permuted by.
  - **`10_phylo_dendrogram`**: x-axis = taxonomic rank distance, an integer 1–5 = how many of the 5
    ranks (phylum, taxonomic_class, order, family, genus) two organisms do NOT share — sharing
    everything down to family merges at 1, sharing nothing (different phylum) merges at 5. This is
    an exact ultrametric by construction (a real nested classification, not a fitted distance), so
    `eval_auroc_matrix.phylogeny_class_linkages` assembles the one tree it implies directly
    (`_cartesian_linkage_from_order`) rather than approximating it with `scipy.cluster.hierarchy.
    linkage` on a pairwise matrix, which would face unnecessary tie-breaking — every pair among the
    three Enterobacteriaceae genera here (*E. coli*, *Enterobacter*, *K. pneumoniae*) is exactly
    equidistant. **`phylogeny_organism_order` was refactored to derive from this same linkage**
    (previously an independent tuple-sort with identical output), so the `phylo` heatmap and its
    dendrogram are now guaranteed to agree — verified: the row order is byte-identical to the
    already-documented one above (Gram-negative: Campylobacter, H. pylori, N. gonorrhoeae,
    Enterobacter, E. coli, K. pneumoniae, A. baumannii, P. aeruginosa; Gram-positive: S. aureus,
    E. faecium, S. pneumoniae). *The current run (2026-12-06) orders Gram-positive as S. aureus,
    S. pneumoniae, E. faecium; Gram-negative is unchanged.*
  - **A real bug caught by cross-checking the two**: `scipy.cluster.hierarchy.dendrogram` with
    `orientation="left"` draws leaf 0 at the BOTTOM and leaf n−1 at the TOP — the opposite of the
    corresponding heatmap's top-to-bottom row order. Both figures now call `ax.invert_yaxis()` so a
    reader can line up the dendrogram against its heatmap by eye; without it the two read in
    opposite vertical directions with no visual cue that anything was flipped.

### Merged predictors, dropped physchem, simplified layout — 2026-09-02

**Property predictors are two MERGED rank-sum columns, not 12 raw ones (user-directed).** Cytotoxicity's
6 columns and abx-resemblance's 3 are each percentile-ranked (`rank_pct`, the same scaling
`organism_scores` already uses) then SUMMED per compound — one column per family
(`eval_auroc_matrix.merged_predictor_scores`, written to `10_merged_predictors.csv` /
`xx_merged_predictors.csv`). **Physchem (`mw`, `clogp`, `tpsa`) was dropped, not merged** — those
three measure unrelated quantities from each other and from "how cytotoxic/antibiotic-like", so
summing their ranks would not be a meaningful number the way a within-family sum is. The matrix goes
from **15 x 27 to 15 x 17** (15 organisms + cytotox + abx). This is a **shared-constant change**
(`default.AUROC_MATRIX_BLOCKS`), confirmed with the user to apply to both this analysis and the
non-abx robustness check — see the "Non-abx robustness check" section below for what changed there.

**Sum, not mean — a display-magnitude choice, not a scientific one.** Both are a monotone rescale of
each other (`mean = sum / n_columns` for a fixed `n_columns`), so the ranking, AUROC and top-N
selection built from the merged column are byte-identical either way; nothing downstream depends on
which was used. `default.PREDICTOR_MERGE_AGG = "sum"` records the choice for review.

**Bonus finding, not requested but a direct consequence:** the non-abx section's old
`NON_ABX_MATRIX_BLOCKS` workaround — cutting the abx block down to `abx_score` alone because its
filter forces `num_sim_0_5_all`/`_subset` to a constant 0, which used to make `classify_predictor`
call them binary and `aggregated_matrix` raise — is no longer needed. `DataFrame.rank(pct=True)`
gives every tied (constant-0) row the same 0.5, a pure constant folded into every compound's sum, so
the merged abx column stays well-defined and continuous. **Verified on the actual re-run**: on the
filtered subset, `abx__merged__rank_sum` ranges exactly `[1.000, 2.000]` — two constant columns at
0.5 each plus `abx_score`'s own real `[0, 1]` rank_pct, exactly as the arithmetic predicts. The two
scripts now use the identical `AUROC_MATRIX_BLOCKS`.

**Missing-value handling in the merge**: `merged_predictor_scores` sums with `skipna=False`, so a row
missing any of a family's raw columns gets NaN in the merged column rather than a silently-partial
sum over fewer inputs than the rest of the library (66 rows have a missing `eos6ojg` value in the
full abx block; only 6 of those fall inside the specific 3 columns merged here). `aggregated_matrix`
and `_top_indices` already handle a NaN-bearing property column exactly this way (pairwise-complete
AUROC, NaN excluded from ever entering a top-N set) — no special-casing was needed.

**Column labels, top tracks, and panel shape (further user-directed cosmetic pass, same day):**
- **`cytotox_rank_sum`/`abx_rank_sum` were tried and rejected** in favour of plain **`cytotox`** /
  **`abx sim`** (`plots_auroc_matrix.PREDICTOR_FAMILY_LABELS`) — both merged columns are literally
  named `"rank_sum"` (see `AUROC_MATRIX_BLOCKS`), so *some* disambiguation was necessary; the family
  name alone reads cleaner than repeating the column name. "abx sim" rather than bare "abx": the
  merged column folds `abx_score` in alongside the two similarity counts, so "sim" (matching the
  raw `num_sim_0_5_*` column names) reads more accurately than the bare family key would.
- **The top model/class/block tracks are GONE** from both `AurocMatrixPlot` and `OverlapMatrixPlot`
  (user-directed: "not so informative now"). With only 2 property columns left, "model" was always
  "merged", "class" over the property columns was always the neutral/NA colour, and "block" only ever
  separated 15 bioactivity columns from 2 property ones — a distinction the `PREDICTOR_FAMILY_LABELS`
  column labels already make directly. `BLOCK_HUES` and the associated `col_block`/`col_class`
  (top)/`col_model`/`model_ids`/`model_colors` variables were deleted, not just left unused. Only the
  row-side (left) organism-class band remains.
- **Cells are now literally square**, not stretched rectangles: `heatmap()` gained an `aspect`
  parameter (default `"auto"`, unchanged for every other caller — `plots_euopenscreen.py`
  also shares this function) and the two matrix classes pass `aspect="equal"`.
  Panel footprint narrowed from the 27-column-era `cells=(3, 6)` (180 x 90 mm landscape) to
  `cells=(3, 3.6)` (108 x 90 mm), sized for the new 17-column width; `aspect="equal"` makes the cells
  exactly square regardless of any residual mismatch between this footprint and the actual data
  aspect, rather than depending on getting the mm math exactly right.

### Physchem overlap redefined as "top extreme" — 2026-08-31 — **SUPERSEDED 2026-09-02**
*History note: step numbers and script names below are as they were on its date; today's numbers are in the map at the top of this file.*

**Physchem was dropped from the matrix entirely on 2026-09-02** (see the section above) — this whole
mechanism (`_top_extreme_indices`, `OVERLAP_EXTREME_FAMILIES`, the `Δ`-prefixed column labels) no
longer applies to anything and has been deleted from the code, not just left unused. Kept below as
the historical record of why it existed and what it found while physchem was still in the matrix.

**For the overlap matrix's physchem block only** (`mw`, `clogp`, `tpsa` — the 3 columns in
`AUROC_MATRIX_BLOCKS`'s `"physchem"` family), a property's own "top N" is now the N compounds
FURTHEST FROM THE COLUMN MEDIAN in either direction (`eval_auroc_matrix._top_extreme_indices`,
gated by `default.OVERLAP_EXTREME_FAMILIES = {"physchem"}`), not the N compounds with the highest raw
value (`_top_indices`, still used everywhere else, including the abx-resemblance and cytotoxicity
property blocks). User-directed: MW/logP/TPSA can associate with pathogen activity by being unusually
far from typical in EITHER direction — an unusually small OR large molecule — not only by being
heavy, lipophilic or polar, so "the top 1000 MW compounds" was a one-sided question where a two-sided
one is more informative. **This changes only the overlap matrices' physchem columns**
(`08_overlap_matrix_top{100,1000,10000}*.csv`); the AUROC matrix's physchem columns are unaffected —
they were never a top-N selection to begin with, only a continuous Mann-Whitney rank against each
organism's own top-N actives.

**A caveat worth carrying alongside this change:** the AUROC block still assumes physchem associates
*monotonically* with activity (`rankdata` over the raw column, direction-signed but one-directional).
If a property's real association is genuinely two-sided — extreme in *either* direction predicts
activity — the AUROC matrix would still read it as chance (~0.5) even though the overlap matrix now
surfaces it. The two views are not measuring the same thing for physchem any more, and that should be
stated wherever both are read together. No AUROC-side change has been made; flagged for a decision if
a folded/extreme AUROC is wanted too.

**Verified against the current library** (`08_physchem_matrix_named.csv`, medians:
mw 374.09, clogp 3.32, tpsa 74.68): the switch is a near no-op for two of the three columns and a
complete flip for the third.
- **`clogp`: 0 of 1000 compounds in common** with the old top-1000-highest set — every one of the
  1000 most-extreme compounds is now BELOW the median, because the library's low-logP tail is
  further from the median (median − min = 5.32) than its high-logP tail (max − median = 3.68). "Top
  clogp" used to mean "most lipophilic"; the overlap matrix's `clogp` column now means "most
  hydrophilic", the opposite claim.
- **`mw` and `tpsa`: 1000/1000 and 999/1000 unchanged** — for both, the upper tail already happens to
  be the more extreme one in this library, so "top extreme" and "top highest" pick almost the same
  compounds. The redefinition is not vacuous for these two, just currently non-binding; it would bite
  if the reference library's distribution shifted.
- The top-10000 overlap matrix's off-diagonal minimum moved 7 → 0 between the two runs, a direct,
  verified consequence of the `clogp` flip (no other column changed).

### Rebuild status

*History (2026-08-06); today the selection is 315 endpoints.* `config/endpoint_selection.csv` then
selected **300** endpoints (up from 260: all 35 eos43d6
*M. tuberculosis* rows plus eos46ev/eos7kpb/eos9ivc).

**Steps 07–11 and 13–16 were deleted and rebuilt from scratch on 2026-08-06** (27 GB -> 3.1 GB, 11 m 20 s,
all eight exit 0). Every step's own internal assertion passed and every value reproduced the
incremental runs, so the from-scratch result is consistent, not merely successful:

| step | time | verification |
|---|---|---|
| 07 | 4m32s | parquet 1,355,109 x 395, **0 models skipped**; mean rank 0.5000 / SD 0.1289 |
| 08 | 2m07s | 3 Jaccard matrices at 300x300 (re-run 2026-08-07: 15 pathogens of interest, 254/300 columns) |
| 09 | 35s | 4 background grids; 15 pathogens at exactly 1000/1000 |
| 10 | 18s | 1,355,109 x 22, 0 missing |
| 11 | 62s | 55 endpoints; **16 `figure_cells` entries** (1 grid + 15 overlap) |
| 12 | 43s | 24 endpoints + merged toxicity projection |
| 13 | 89s | key order verified across 4 sources; 300 targets x 101 predictors = 30,300 pairs |
| 14 | 34s | **diagonal exactly 1.0**, organism-score column means 0.5000, 15 x 27 |

Two things only a from-scratch run surfaced:
- **`12_excluded_targets.csv` is correctly absent** — it is written only when a selected endpoint is
  missing from the parquet, which was true when the cache lacked `eos9ivc`. The file had survived
  every rename since as a stale artifact. Step 11 writes **5** CSVs, not 6.
- **1,200 of the 30,300 pairs are undefined** — the 4 constant-zero abx endpoints x 300 targets. A
  constant column has no ranking, so no AUROC exists. Recorded, never imputed.

**Not regenerated, by decision:** the five scaled matrix CSVs. Nothing reads them (only 3 of the 5
would ever be consumed, all by step 09, which derives them in memory instead) and they cost ~1 h 54 m.

### Partial rebuild at 307 endpoints — 2026-08-11
*History note: step numbers and script names below are as they were on its date; today's numbers are in the map at the top of this file.*

Triggered by adding `eos3f8h`'s 7 endpoints to the selection (300 -> 307). **Only the steps that read
the endpoint selection or step 05's parquet were re-run** — 07, 08, 09, 10, 14, all exit 0. Steps 09,
12 and 13 read neither (step 10 has its own separate parquet cache), so they were left alone and step
10 consumed their existing outputs. The prior outputs were moved aside to force the rebuild and then
**deleted with `tmp/` on 2026-08-12** (user-directed), so the 300-endpoint values survive only as the
figures quoted in this file.

| step | verification |
|---|---|
| 07 | parquet 1,355,109 x **402** (all Yes+No columns), **0 models skipped**; named matrix 1,355,109 x **307**; mean rank 0.5000 / **SD 0.1305** |
| 08 | 3 Jaccard matrices at **307x307**; kept **260 of 307 columns, 15 of 58 pathogens**; both identity checks unchanged |
| 09 | **byte-identical to the 300-endpoint build** — it draws only `eos3dys` CoAdd endpoints (20 across 9 organisms), so `eos3f8h` never enters it |
| 13 | 101 x 307 = **31,007** pairs (**1,228 undefined**); activity-self **307x307 = 94,249**; pathogen subset **70x70 = 4,900** |
| 14 | **15 x 27**, 405 cells none missing, **diagonal exactly 1.0**, organism-score column means 0.5000 |

**Six organism aggregates each gained exactly one endpoint**, and none gained more: *A. baumannii*
4->5, *C. albicans* 3->4, *E. coli* 11->12, *K. pneumoniae* 3->4, *P. aeruginosa* 5->6, *S. aureus*
4->5. *P. falciparum* stays at 13 and the five single-endpoint organisms (Campylobacter, Enterobacter,
*E. faecium*, *H. pylori*, *S. pneumoniae*) are unchanged, so step 08 is still **15 rows**.

**The AUROC matrix moved much more than "+7 of 307 endpoints" suggests: 210 of 405 cells changed**,
max absolute delta **0.115**, mean **0.0098**. This is mechanical, not a new finding — a changed
organism aggregate re-binarizes that organism's top-1000 actives, which shifts every cell in its row
*and* every cell in its column, so six affected organisms touch ~210 cells. **Any number quoted from
the 300-endpoint AUROC matrix must be re-read from the new CSV**, not carried over.

**Weight warning for the small aggregates.** For organisms with few endpoints, one `eos3f8h` column is
a large share of the merged score — a third of *C. albicans* and a quarter of *K. pneumoniae*. Those
rows now lean substantially on a single model, and on one whose endpoints are expected to correlate
with the others present. Whether that is acceptable weighting is a judgement call, not settled here.
(The CSV-export flag this note originally pointed to was removed 2026-09-01 as unused — see the
"Pipeline reorganization" note above; the matrices themselves are unaffected, only that export path.)

**Still stale:** step 01 only, for an unrelated reason — the metadata refresh (Ready 208 -> 214).

**The dendrogram diagnostic was removed (2026-12-06, user-directed).** Step 10 draws only the matrices.

**Overlap matrix format (2026-12-06, user-directed).** `10_overlap_matrix_top1000_phylo` and its
non-abx twin have a fixed 62 × 46.24 mm heatmap frame (the grid only; 56 mm wide until 2026-12-07, widened so
the 3-digit counts are not cramped, with the colour bar moved closer, 0.05 in instead of 0.12 in). The counts in the cells and the
mean row are 5 pt; all other text is 6 pt. The x axis uses 3-letter organism codes (Cam, Hpy, Ngo,
Ent, Eco, Kpn, Aba, Pae, Sau, Spn, Efm, Mtb, Cal, Pfa, Sma) and the blanked diagonal is grey stripes
on white (both 2026-12-06), outlined by a dashed line in the same grey (black until 2026-12-07). The frame was raised
from 38 to 43.9 mm tall to keep the 62.4 mm page height, then to 46.24 mm for a page 2.5 mm taller (2026-12-07,
user-directed); the page is now 97.3 × 64.9 mm.
The numbers in the cells and the mean row are centred on the digits (`CELL_TEXT_VA = "center_baseline"`; with
"center" they sat slightly high), and every step 10 colour bar has ticks and outline at the frame's 0.5 pt
(both 2026-12-07, user-directed).

## 11_confounder_analysis.py

**Physchem's own endpoint stats/distributions/UMAP panel — gained 2026-09-01, removed 2026-09-02.**
This step briefly carried physchem's descriptive figures (moved here when the former standalone
`08_physchem_matrix.py` was folded away), then had them removed again — user-directed, on review —
since they tested nothing about activity and this step's whole point is the confound check below; a
purely descriptive block of physchem figures didn't belong in it. See the "Former
`08_physchem_matrix.py`" note (in step 13's section) for the two-stage history and the historical
findings. Physchem itself is unaffected — its raw matrix (step 08) still feeds the predictor
performance analysis below as one of the three property families — only its standalone figures are
gone, and this step no longer depends on step 13 (the projection background) at all.

The script asks whether the property/resemblance columns carry any signal about pathogen activity.
Treats every column of step 08's physchem, abx and cytotox blocks as a
**predictor**, and every curated activity endpoint as a binary **target**, giving one performance
value per (predictor, target) pair — **101 x 315 = 31,815** as re-run on 2026-12-06 (was
101 x 307 = 31,007 on 2026-08-11, 101 x 300 = 30,300 on 2026-08-06 and 101 x 260 = 26,260 at 260
endpoints). Predictors by family: abx
55, cytotox 24, physchem 22 — all three read from step 08's cache directly, so this step needs
nothing but steps 07, 06 and (for the confounder check below) 09 — no figure-drawing script (11, 12,
13) has to run first. Three figures, one per predictor family, each a
box-with-jitter per predictor over its distribution across all 315 targets, sorted by median, with a
chance line at 0.5. Analysis in `src/eval_predictor_performance.py`, figures in
`src/plots_predictor_performance.py`; writes to `output/11_confounder_analysis/`.
**This is a descriptive association measure, NOT a trained model** — nothing is fitted, nothing is split,
no random seed is involved. Every value is a rank statistic over the full library.
**Target binarization:** `ACTIVITY_BINARIZE_TOP_N` = **1000** highest-scoring compounds = positive class,
the remaining 1,354,109 = negative. A user-directed **rank cutoff on a fixed count, never a score
threshold**, so prevalence is a constant 0.0738% across all targets. All 315 selected endpoints are
asserted to be `direction == higher` — the engine raises rather than silently inverting a `lower` one.
**Metric choice** is driven by the predictor's own value type, resolved on the **full column, never a
subsample**: continuous -> AUROC, binary -> balanced accuracy. Both share a 0.5 chance baseline, which is
the only reason they can share a y-axis; box colour encodes which is which. The full-column rule is not
pedantry — `n_radical_electrons` is 0 for all but ~1 compound in 5,000 and classifies as *binary* on any
sample, but as *continuous* (correctly) on the full column.
**AUROC is reported RAW and may fall below 0.5**, so anti-correlation stays visible rather than being
folded to its mirror image. This is load-bearing: `qed` has a median AUROC of **0.32** over the 315
targets (an *inverse* association), which folding would have disguised as moderate positive signal.
**AUROC is computed by the Mann-Whitney rank-sum identity**, not `sklearn.roc_auc_score`: the predictor is
ranked once (ties averaged, so the result is exact) and each target is then a 1000-element gather. 31,815
direct sklearn calls over 1.35M rows would run for hours. Verified identical to sklearn (<= 1e-16) on ten
real (predictor, target) pairs plus synthetic no-tie/heavy-tie cases.
**Missing values — nothing imputed, nothing dropped library-wide.** Two independent cases, both signed
off and both recorded in the outputs: (1) two *targets* have unscored compounds,
`eos8bpb:activity_score` (12,193) and `eos4zfy:maip_score` (15) — an unscored compound cannot be claimed to be in the top 1000, so it is ineligible for the positive class
and stays negative; (2) eleven *predictors* (all `eos6ojg`) share the same 6 unscored compounds and are
evaluated **pairwise-complete** over 1,355,103, with `n_compounds`/`n_unscored` in the summary CSV.
Filling 0 was rejected — these are similarity counts, where 0 asserts "no similar antibiotic found".
**Degenerate predictors give NaN, never 0.5:** four `eos19mt` flags (`arsenic_cpds`,
`b_lactamase_inhibitors`, `lipopeptides`, `polypeptides`) are all-zero library-wide, so balanced accuracy
is undefined; they account for all 1,260 NaN values (4 x 315) and appear as empty slots on the abx figure rather
than as chance-level boxes.
**`same_model` flag:** `eos3dys` supplies 2 cytotoxicity predictors *and* 20 of the 315 targets, so those
40 pairs share training data and are not independent evidence. They are kept and flagged in
`11_predictor_performance.csv` (exactly 40 rows) for exclusion downstream.
**Note (2026-09-02): this step used to draw two more figures here** — activity endpoints as
predictors of each other, and the same restricted to the 15 pathogens of interest — using data that
turned out to be bioactivity-only (no property data entered either computation). Both moved to step 09
in the second reorg pass; see that step's "Part 3" section for the current `09_activity_self_performance.csv`
/ `09_pathogen_subset_self_performance.csv` and their figures.

**The curated 12 predictors, three families in one panel**
(`11_performance_curated_predictors`, from `11_curated_predictor_performance.csv`). A user-directed
shortlist of the 101 property columns (`CURATED_PREDICTORS` in `src/default.py`) scored against the same
78 consensus-collapsed pathogen endpoints step 09's `09_pathogen_subset_self_performance.csv` uses
(`pathogen_subset_endpoints`) — 12 x 78 = 936 pairs. One box per
predictor, families in contiguous blocks and sorted by median within each, coloured physchem /
cytotox / abx.
**Predictors:** physchem `mw, tpsa, clogp`; cytotox `cytotoxicity_hepg2, cytotoxicity_hskmc,
cytotoxicity_imr90, cytotoxicity_ic50, ic50_hepg2_72h_5um_rank, ic50_hepg2_72h_10um_rank`; abx `abx_score,
num_sim_0_5_all, num_sim_0_5_subset`. Declared as bare column names and resolved against the
`{family}__{model_id}__{column_name}` names at read time, so a model version bump needs no edit here.
**All twelve are continuous, so the whole panel is one AUROC scale** — the engine asserts this rather
than assuming it, and raises if a binary column is ever added to the shortlist. This is what the
per-family figures cannot do: their abx block mixes AUROC and balanced accuracy, which must not be
pooled on one axis. It is also why colour can be a primary encoding here (3 families, a legible
3-entry legend) rather than the secondary cue it is forced to be at 15 pathogen groups.
**`same_model` flag:** `cytotox__eos3dys__cytotoxicity_ic50` shares a model with the eos3dys activity
targets, giving 16 non-independent pairs, flagged in the CSV.

### Endpoint confounder check (absorbed from the former standalone `15_bioactivity_endpoints.py`, 2026-09-02)

For every endpoint in step 09's `09_endpoint_quality.csv` ranking (263 endpoints, the same >5-endpoint
scope Part 3 of that step uses), finds the strongest non-same-model physchem/abx/cytotox predictor of
its own top-1000, using `eval_endpoint_quality.confounder_stats` against this step's own
`11_predictor_performance.csv`. The question is different from step 09's peer-agreement one: an
endpoint whose top-1000 is recovered almost perfectly by a single property column is, whatever its
peer agreement, largely reproducing a property filter rather than a bioactivity ranking.

**Strength is `|value - chance|`**, so a strong INVERSE predictor counts as strongly as a direct one;
the signed value is kept in `confounder_value` so the direction stays readable. `same_model` rows are
excluded — `eos3dys` appears in both `config/cytotoxicity_models.csv` and the activity endpoint
selection, so leaving them in would let one of its columns "predict" another of its own columns and
be reported as an external confounder.

**Written as its own output for now, not merged into step 09's table** ("for the moment", per the
review that decided this split): `11_endpoint_confounders.csv` (`endpoint`, `confounder_predictor`,
`confounder_family`, `confounder_metric`, `confounder_value`, `confounder_abs_dev`), joined against
step 09's ranking only for the printed report below, at read time rather than at write time — step 09
runs before this step, so it cannot carry this step's confounder columns when its own table is built.

**All 263 in-scope endpoints have a non-same-model confounder candidate** — cytotox is the
strongest predictor for 107 of them, physchem for 86, abx-resemblance for 70.

**Among the 40 weakest endpoints by step 09's `auroc_out_same_median` ranking, 5 have a confounder at
`|AUROC - 0.5| >= 0.4`:**

| endpoint | confounder predictor | confounder value |
|---|---|---|
| `eos8jx6:chembl_dose_response_8` | `physchem__eos4djh__n_aromatic_rings` | 0.932 |
| `eos8lcw:chembl_single_point_2` | `abx__eos11sm__abx_score` | 0.916 |
| `eos4an7:chembl_dose_response_21` | `physchem__eos4djh__mw` | 0.915 |
| `eos6wb7:chembl_dose_response_4` | `physchem__eos4djh__n_hetero_atoms` | 0.904 |
| `eos21dr:chembl_dose_response_7` | `physchem__eos4djh__qed` | 0.097 |

e.g. `eos8lcw:chembl_single_point_2`'s (*S. aureus*) top-1000 is recovered at AUROC 0.916 by
`abx_score` alone, so its "actives" track antibiotic-resemblance at least as much as a genuine
*S. aureus*-specific signal. The low-value row above is an equally strong confounder read the
other way: a LOW value means the predictor's own top-1000 (highest QED) is
enriched for the endpoint's *inactives*, which is exactly as informative as a high value once the
sign is read correctly — this is why strength is measured as absolute deviation from chance rather
than the raw value.

### Config changes: *M. tuberculosis* endpoint selection

*M. tuberculosis* is one of the 15 pathogens of interest but at the last commit had **all 35 of its
`eos43d6` columns marked `No`**, plus every other MTB bioactivity endpoint — so it was absent from every
activity figure. It was also the only ChEMBL pathogen model not fully selected (1/35, against 52/52 for
`eos4an7`, 19/19 for `eos8lcw`, 13/13 for `eos5eya` and so on). Fixed in two user-directed steps:

1. `eos43d6,...,consensus_score` flipped `No -> Yes`, taking the selection **260 -> 261**. A minimum fix
   to get MTB into the figures at all.
2. **All remaining MTB `bioactivity` endpoints selected, with two exceptions** (2026-08-06),
   taking the selection **261 -> 300**. MTB then carried **40 endpoints**, second only to *P. falciparum*
   (64); today it carries 48 and *P. falciparum* 63. Per model (as of 2026-08-06):

| model | endpoints | selected | rationale |
|---|---|---|---|
| `eos43d6` antimicrobial-activity-mtuberculosis | 35 | **35/35** | Now consistent with every other pathogen model, which are all 100% selected. |
| `eos9ivc` anti-mtb-seattle | 3 | **3/3** | Whole-cell MIC50/MIC90/WCS endpoints. |
| `eos46ev` chemtb | 1 | **1/1** | Whole-cell activity probability. |
| `eos7kpb` h3d-virtual-screening-cascade-light | 2 | **1/2** — `mtb` only | The raw column is kept, the normalised `mtb_norm` dropped (switched 2026-12-14, see below). |
| `eos24jm` qcrb-tb | 1 | **0/1** | **Target-based** (QcrB inhibition), not whole-cell activity — a different claim from every other endpoint in the block. |

The same rule excludes `eos9n1s` (hemozoin-inhibition-physchem, *P. falciparum*, `tmm_proba`, 0/1): hemozoin
inhibition is a single mechanism of action, not whole-cell activity against the parasite (user-confirmed
2026-12-14).

**`eos7kpb` reads the raw columns for every organism (resolved 2026-12-14, user-directed).** Until then MTB
used the normalised column (`mtb_norm`) while *P. falciparum* used the raw `pf_k1` and `pf_nf54`. MTB was
switched to the raw `mtb`, so the model is read one way. The choice has no effect on the results in
practice: on the 1,355,109-compound reference library each raw column and its `_norm` twin have Spearman
1.0 and the same top 1,000 compounds (checked for `mtb`, `pf_k1` and `pf_nf54`); they differ only in how
many values are tied (e.g. 67,434 tied values for `mtb` against 77,066 for `mtb_norm`), which does not reach
the top 1,000. MTB was the one switched because it is a single row (against two for *P. falciparum*) and
because `config/atlas_tiers.csv` already treats the raw columns as the endpoint (tier 1) and the `_norm`
columns as duplicates (tier 3). The atlas (steps 18–22) does not read the selection, so it is unaffected;
`config/atlas_endpoint_factors.csv` still labels `mtb_norm` "curated" from when it was built, and was left as is so
the atlas does not change.

**Permeability endpoints stay `No`, and that is not an MTB-specific decision.** MTB's 9 permeability
endpoints (`eos1lb5` x6, `eos3ujl`, `eos5jv3`, `eos8d8a`) are excluded under the config-wide rule that
only `bioactivity` rows are ever selected: permeability is 0/22 across all organisms, as are ADME 0/14,
toxicity 0/6, class_prediction 0/8, structural_alert 0/7 and physicochemical 0/2.

**`eos9ivc` (anti-mtb-seattle) arrived after the step-07 cache was built.** Its predictions were
missing when the cache was written and were downloaded on 2026-08-06 as
`isaura_preds_ref_library/eos9ivc_v2.csv` (1,355,109 rows, all 3 columns continuous in [0, 1], 0
missing). It needs no registration beyond this config — *M. tuberculosis* is already in
`config/pathogens_of_interest.csv`, so its columns name themselves `mtuberculosis__eos9ivc__*`.

**Downstream effect — step 07 DOES need a rebuild, and 08/09/15/16 after it.** The cache's
"contains every referenced endpoint, `Yes` and `No`" guarantee only covers models whose prediction
files existed at build time. Verified against `07_score_matrix_full.parquet` (393 columns): of the 300
now-selected endpoints, **297 are cached and 3 are missing — exactly `eos9ivc`'s**
`mic50_10um`, `mic90_10um`, `wcs_70percent`. So the eos43d6 flip alone would have needed no rebuild, but
adding eos9ivc does. Step 07 skips on file existence, not on content, so it will **not** notice by
itself: the 1.5 GB parquet and the five CSVs (25 GB total, ~2 h to regenerate) have to be removed for it
to rebuild.

**Obsolete as of the 2026-08-06 rebuild:** steps 07–11 and 13–16 were all re-run at 300 endpoints, so the counts
in their sections are current unless explicitly labelled historical. Any bare `260` / `67,600` /
`26,260` still in this file is a superseded value kept for comparison, not a live one. (Steps 07–12
were rerun again at 315 endpoints on 2026-12-06.)

### Non-abx robustness check (absorbed from the former standalone `xx_non_abx_matrix.py`, 2026-09-02)

Repeats the analysis above — the exact same two figures, same `phylo` row order, same
`continuous_color` overlap scale — on a library purged of antibiotic-like compounds. If the
organism-to-organism structure above were driven by known antibiotics converging on the same
scaffolds, the matrix would be reporting the library's composition rather than the models' behaviour.

**Two behaviour changes came with the fold, both required by "draw the exact same plots as the main
analysis":** the 100/10000 overlap cutoffs the standalone script also drew are gone (the main
analysis dropped those on 2026-09-01, this section now matches it — only top-1000 is drawn), and the
overlap figure now uses the same `continuous_color=True` linear scale the main analysis switched to
on 2026-09-02, not the discrete non-uniform-bin scale the standalone script still used. Neither is a
new decision — both simplifications already happened to the *main* analysis; this fold just brings
the non-abx section into line with it. The `phylo` row order itself is not recomputed — it depends
only on the fixed 15-organism list and `config/organism_taxonomy.csv`, neither of which changes
under the mask — and the dendrogram diagnostic is not redrawn (it would be identical).

**Filter** (user-directed; a compound is kept only if all hold), from step 08's abx parquet:
`eos11sm:abx_score < 0.5`; `eos2xeq:` `is_sim_known_ab`, `nitrofuran_motif`, `fluoroquinolone_motif`,
`carbepenem_motif`, `betalactam_motif` all `== 0`; `eos6ojg:` `num_sim_0_5_all`, `num_sim_0_5_subset`
both `== 0`. (`carbepenem_motif` is spelled with an "e" upstream — verified, not a typo. The unrelated
eos19mt column `b_lactams_carbapenems` uses an "a".) Per-filter pass counts are written to
`10_nonabx_filter_summary.csv`. Kept exactly as-is for now — not revisited in this pass.

**Cutoffs reviewed and kept on 2026-08-11.** The filter removes only 2.38%, so the alternatives were
quantified before deciding to keep it. The levers and what each would have cost:

- **`abx_score < 0.5` sits at the 99th percentile** (median 0.123, q90 0.219, q99 0.513), so it
  removes just 1.07% and is close to a no-op. Tightening to `< 0.3` / `< 0.25` / `< 0.2` would have
  removed 4.04% / 6.80% / 13.23% on that term alone.
- **Tanimoto 0.5 is a tight similarity radius** — only 1.45% of the library has any known-antibiotic
  neighbour there. `num_sim_0_3` flags **28.81%** and is by far the strongest available lever.
- **`eos19mt`'s 38 antibiotic-class structural flags are in `config/antibiotic_resemblance.csv` but
  deliberately not used** — they would flag 11.19% of the library (or 5.92% restricted to 22 core
  antibiotic classes, though 76,473 of those 80,234 hits are `sulfonamides` alone, a motif ubiquitous
  outside antibiotics).

The strictest combination considered (motifs + eos19mt + `num_sim_0_3` + `abx_score < 0.15`) would
have retained 51%. **The original cutoffs were kept**, so this analysis is a narrow test of *close
antibiotic analogues* rather than of antibiotic-like chemistry broadly — which is what its
conclusions can support, and no more.

**Retains 1,322,835 of 1,355,109 (97.62%)**; 32,274 removed. **6 compounds have a NaN in an eos6ojg
column and are excluded**, since NaN fails `== 0` — the conservative reading, reported in the log and
the summary CSV rather than silently applied.

**Ranks are recomputed within the subset** (user-directed): the mask is applied *before*
`scale_matrix`, so percentile ranks are relative to the 1.32M survivors. This is the counterfactual
"what if the library had never contained these compounds", not "which of the full library's top-N are
antibiotic-like". It is also what keeps the column-mean ≈ 0.5 assertion meaningful.

**The abx block is cut to one column, giving 15 x 25 — SUPERSEDED 2026-09-02.** Kept as history: the
filter used to force `num_sim_0_5_all`/`num_sim_0_5_subset` to a constant 0 for every retained
compound; `classify_predictor` then called them binary and `aggregated_matrix` raised, because the
matrix puts every column on one AUROC scale. The workaround was `NON_ABX_MATRIX_BLOCKS`, cutting the
abx block down to `abx_score` alone.

**Uses the same merged cytotox/abx rank-sum columns as the main analysis (15 x 17), and needs no
workaround.** `NON_ABX_MATRIX_BLOCKS`, an earlier abx-block-to-one-column workaround, has been
deleted — this section uses the identical `AUROC_MATRIX_BLOCKS` the main analysis does.
`DataFrame.rank(pct=True)` gives every tied (constant-0) row the same 0.5, a pure constant folded
into the sum, so the merged abx column stays well-defined and continuous without needing to drop
anything. **Verified on the actual re-run**: `abx__merged__rank_sum` on the filtered subset ranges
exactly `[1.000, 2.000]` — two constant columns at 0.5 each plus `abx_score`'s own real `[0, 1]`
rank_pct, exactly as the arithmetic predicts. See the "Merged predictors, dropped physchem" section
above for the full method and the sum-vs-mean rationale
(`eval_auroc_matrix.merged_predictor_scores`, `PREDICTOR_MERGE_AGG = "sum"`). Ranks are still
recomputed WITHIN this section's masked subset before merging, same rule as everything else here.

**Row alignment is the failure mode that would not raise.** The main analysis above indexes its
property CSVs *positionally* from positions derived from the step-07 parquet and never reads their
`key`; a filtered score matrix against unfiltered property CSVs would give a full, plausible, wrong
matrix, and the diagonal check would still pass because it only touches the bioactivity block. Three
guards: `_assert_key_alignment` runs before any compute here (the main analysis above does not call
it — masking is this section's own risk to guard against), the abx parquet's key order is checked
against step 07's, and one mask is threaded through every reader with
`eval_auroc_matrix._apply_row_mask` re-checking its length at each.

**Results (375-cell, 15 x 27/25 era) — SUPERSEDED 2026-09-02**, kept as history since the column set
that produced them (raw physchem `clogp`, per-model cytotoxicity columns) no longer exists:

| block | median &#124;delta&#124; vs step 10 | max |
|---|---|---|
| all 375 cells | 0.0290 | 0.5737 |
| bioactivity 15 x 15 | 0.0253 | 0.3194 |
| property 15 x 10 | 0.0507 | 0.5737 |

39 of 375 cells crossed the 0.5 chance line, the largest against `clogp` (*S. aureus* 0.297 -> 0.685)
and raw cytotoxicity columns. Cross-checked at the time by an independent key-based join on one cell
(returned 0.6848, matching the positional pipeline).

**Current run on the merged 15 x 17 columns (2026-12-06):** over 255 cells (17 shared columns), max
`|delta|` **0.5309**, median **0.0351**; 11 cells cross the 0.5 chance line. The four largest shifts
are in the merged **abx** column: *Enterobacter* 0.9976 -> 0.4666 (|delta| 0.5309), *S. pneumoniae*
0.8259 -> 0.4124 (0.4135), *N. gonorrhoeae* 0.9409 -> 0.5879 (0.3530) and *A. baumannii*
0.9960 -> 0.6529 (0.3431); the fifth is a bioactivity cell, *S. aureus* row against the
*S. mansoni* column, 0.5568 -> 0.8847 (0.3279). (On 2026-09-02 the max was 0.5759 and the median
0.0250.) This is expected for the abx column: the abx block is now dominated by `abx_score`'s own truncated-to-(0.004,
0.5) range on this subset (see above), so an organism whose full-library abx AUROC leaned heavily on
`abx_score` specifically will move the most under the filter. **No cell needs re-verification by an
independent join this time** — the mechanism producing the largest shifts (a truncated single column
now carrying nearly all of the merged predictor's signal) is understood directly from the merge
arithmetic, unlike the 2026-08-11 `clogp` shift, which needed the independent check to rule out a
masking bug. The delta table is written to `10_nonabx_auroc_delta_vs_full.csv` and reported, never
asserted against a bound — **this is an observation, not a conclusion**; the interpretation is a
scientific call.

## 12_ecoli_endpoint_map.py
Maps the selected *E. coli* endpoints (25 across 8 models in the 2026-12-06 snapshot) by how much their
top-1000 compounds overlap: one dot per endpoint, placed by classical MDS (PCoA) of the pairwise
distance `1 - s / (2N - s)`, where `s` is the number of compounds two endpoints share among their top
`N`. It is a Figure 3 panel (`12_ecoli_endpoint_map`, saved at **45.0 x 45.0 mm**, declared 1.5 x 1.5 cells; it has no frame, axes or axis labels, so it saves at that size). The models legend, the dot-size key and the colour bar are
inside the map, in 6 pt (the stylia legend size): the models legend at the top left, "Abx-like fraction" centred over the colour bar (0.26 of the axes wide) directly below it at the top right, and "Train size" (no colon) with the two key circles and their decades at the bottom left. The colour bar moved from the bottom right to the top right on 2026-12-07 (user-directed); its label sits on the same line as the first model entry (eos5eya), with the models legend moved up against the top edge, and the map was shifted down (`view_shift` (0.07, -0.10); the plot refits the view to clear the legends). Text is measured at 600 dpi, the resolution the panel is saved at, so the gaps hold in the saved file. Dot diameters and ring widths are 0.5 x those drawn for a 96 mm map
(`ECOLI_MAP_DOT_SCALE`).
It reads **only step 07's parquet**, so it needs neither step 08 (antibiotic matrix) nor step 09
(Jaccard cache).

**Cutoff:** `N` = `ACTIVITY_BINARIZE_TOP_N` = 1,000 of 1,355,109 compounds, the same as step 09.
The shared counts are checked against `eval_correlations.topn_overlap_matrix` (identical; both use `topn_indices`, seeded ties since 2026-12-17, see step 09).
**Dot colour:** (colour bar "Abx-like fraction", fixed 0 to 1 in 0.1 bins, ticks at 0, 0.5 and 1) share of the endpoint's top 1,000 flagged by `eos2xeq` `is_sim_known_ab` (the flag
is `selected = No` in the endpoint selection but is kept in the step 07 parquet), in 0.1 bins.
**Markers (user-directed, 2026-12-02):** every dot carries a small black filled marker at its centre, one shape per model, handed out in the legend order (most endpoints first; `_MODEL_MARKERS`). The first five are the user's list, the last three my choice: star `eos5eya`, triangle `eos3dys`, circle `eos5nqn`, filled plus `eos6m2k`, filled X `eos1soi`, diamond `eos3f8h`, square `eos4e40`, 4-point star `eos8bpb`. All are 2.0 pt (`_MARKER_PT`; the smallest dot is about 2.6 pt across), so shapes differ in visual weight; the legend markers are larger. The cross on the `eos5eya` consensus dot was removed.
**Dot area:** training-set size, log scale (`ECOLI_MAP_*` constants in `src/default.py`; before scaling the smallest dot is 38 pt2 and the largest 1000 pt2; 28 and 750 before 2026-12-03, 20 and 550 until the PCoA swap on 2026-12-02, and 14 and 380 before; the ring is 0.6 x 0.5 pt wide, it was 0.8); the
`eos5eya` consensus has no training set of its own; since 2026-12-05 its size in `config/ecoli_endpoints_summary.csv` is **375,280**, the unique InChIKeys across its 12 sub-model training sets (the same value as `config/model_training_sizes.csv`; verified against the staged `data/raw/chembl_model_datasets/ecoli/`). Before, it took the mean of the other 12 endpoints (31,988). The plot still falls back to that mean for any endpoint left without a size.
**Grey lines (user-directed, 2026-12-02):** endpoints that share many of their top 1,000 compounds are joined by
thin lines under the dots, in two tiers by the number shared: more than 250 (`ECOLI_MAP_EDGE_MIN`) a light grey
line, 62 pairs; more than 500 (`ECOLI_MAP_EDGE_STRONG_MIN`) a darker, slightly heavier line drawn above, 11 pairs.
That is 73 of the 300 endpoint pairs. A faint third tier above 150 (48 more pairs) was drawn until the same
day and removed. Two random sets of 1,000 share about 0.7 by chance. The lines are gentle arcs, as if drawn by
hand: each is a quadratic curve bowed to a random side by a random amount (`ECOLI_MAP_EDGE_BOW`, drawn with
`RANDOM_SEED`, so the figure is the same on every run). A line avoids every dot it does not join: if the
first arc would pass over one, wider arcs on either side are tried (up to 0.8 of the line's length). A line
with no clear arc is still drawn (user-directed, 2026-12-15; it was left out before), as the arc that runs
under the other dots the least, so it can look as if it ends at a dot it only crosses; the script prints
how many (7 at the last run). The layout uses every pair.
**Ties:** a top-1000 set is not unique when compounds tie with its last member; the script prints
those endpoints (six `eos5eya` endpoints, 1 to 5 compounds each at the last run) and does not
resolve them.
**Layout (user-directed, 2026-12-02): the PCoA layout is the Figure 3 panel (`12_ecoli_endpoint_map`); metric MDS from
the PCoA start is `12_ecoli_endpoint_map_metric`.** Earlier the same day the metric map was the panel; it was swapped back
to PCoA. Metric MDS (SMACOF) refines the PCoA solution by minimising the stress directly (deterministic, no random
start). It fits better: stress 0.34 against 0.38 for PCoA (after the best uniform scale), Spearman rho -0.57
against -0.52. The Figure 3 PCoA map is turned by 45 degrees (user-directed, 2026-12-06; a layout is only defined up to rotation, distances do not change). The script asks for `view_pad` 0.672, `view_shift` (0.07, 0.148); if a dot would then come within 1.5 pt of a legend or leave the axes, the plot fits the least zoom-out, and at that zoom the nearest shift, that keeps every dot clear, and logs "view refitted ..." (last run: `view_pad` 0.762, `view_shift` (0.26, 0.14)). The metric map asks for (0.92, (0.30, 0.10), no rotation) and was refitted to 0.960, (0.38, 0.04). Both layouts are in
`12_ecoli_endpoint_summary.csv`. PCoA packs most dots into a tight cluster, so at the last run 7 of the 73 grey
lines had no arc that clears the other dots; the script prints the count for the PCoA map.
**Orientation (user-directed, 2026-12-15):** the sign of a PCoA axis is arbitrary, and it flipped when step 07 was
regenerated on 2026-12-09 (8 pairs changed by 1 shared compound, a tie effect, and both axes mirrored).
`classical_mds` now turns each axis so its largest-magnitude coordinate is negative, which is the orientation of
the 2026-12-07 figure, so the map keeps its orientation between runs.
**Models legend (user-directed, 2026-12-02):** the model labels on the map were removed and the models legend is
back, at the top left: one marker per model (the same shape as inside its dots) with its number of endpoints in brackets (every dot of the model, so 13 for `eos5eya`, which includes the consensus), sorted from most to fewest, ties alphabetical. Every ring is black (user-directed, 2026-12-02; the purple model tones were removed). The fitted view
keeps the dots clear of the legend text. The label placement code
(`EcoliEndpointMapPlot._callout_ring`, `CALLOUT_RING` and `CALLOUT_ADJUST` in the script) is kept but no longer
used: pass `callout_ring=CALLOUT_RING, callout_adjust=CALLOUT_ADJUST` to draw the labels again, with the earlier
view settings already in the script.
**Seeds:** PCoA has no random start, so a seed changes nothing. `--n-seeds N` additionally draws N
metric-MDS (SMACOF) layouts from random starts (seeds 42, 43, ...) into `output/12_ecoli_endpoint_map/seeds/`,
each rotated or reflected onto the PCoA layout so they can be compared by eye (no distance changes).
The seeded maps use the default view, not the one tuned for the main map, so a label can overlap a dot in a
seeded map.
**Layout quality:** Spearman rho between shared count and map distance is printed (-1 would be a
perfect layout; -0.52 at the last run). Only distances between dots mean anything.
**Annotations:** `config/ecoli_endpoints_summary.csv` is curated by hand. Its training sizes came
from a table that is not in the repo, so they cannot be regenerated. The `eos8bpb` row comes from the MechGate
preprint (arXiv 2610.33809, Section 2.7): training set 16,237 molecules (4,582 active), active = MIC <= 8 ug/mL,
built on ChEMBL, no strain named; the same size is in `config/model_training_sizes.csv` (2026-12-03). The
training-data sizes of the other `eos8bpb` measures (45 to 933 molecules) are not used here.

## 13_reference_library_projection.py
**Current format (2026-12-06, user-directed).** All four methods (PCA, UMAP, t-SNE, TMAP) are drawn in
the UMAP format: a 2 × 8 grid of the 15 organisms in step 10's AUROC-matrix order, each showing its top
1000 compounds by step 10's own aggregate score as a density-shaded scatter, with a vertical density
key in the 16th cell. The same compounds are drawn in every method's figure. Step 10 must run first
(the script stops otherwise). `13_top1000_per_pathogen.csv` (per-pathogen top 1000 by `consensus_score`)
is still written because step 14 reads it. The eos3dys (CoAdd) figure, its CSV
(`13_coadd_top1000_per_endpoint.csv`) and its code were removed, as were the older 4 × 4 per-pathogen
grids for PCA/t-SNE/TMAP. The history below describes earlier versions.

Visualises where the reference library sits in chemical space, highlighting each pathogen's
highest-predicted-activity compounds. `eos1klk` (fetched by `00_download_data.py`) computes four 2D
projections of the library — PCA, UMAP, t-SNE, TMAP; each gets its own figure: a silver background of the
full library's density, with each of the 15 pathogens in `config/pathogens_of_interest.csv` getting its own
panel showing its `PROJECTION_TOP_N` highest-scoring compounds (by `consensus_score`) in crimson. This is a
**rank cutoff (top-N), never a score threshold** — no `consensus_score` cutoff value is chosen or reviewed,
only a compound count. Analysis in `src/eval_projection.py`, figures in `src/plots_projection.py`; writes to
`output/13_reference_library_projection/`.
**The UMAP panel is redrawn to match step 10's AUROC matrix exactly, so it now differs from the PCA/t-SNE/
TMAP panels described above** (`Matrix14OrderedUmapGridPlot` in `src/plots_projection.py`,
`matrix10_top_n_per_organism`/`run_matrix10_umap` in `src/eval_projection.py`):
- **Row order** matches step 10's phylogeny-within-organism-class order exactly (read from
  `output/10_auroc_matrix/10_row_order_comparison.csv`'s `phylo_position`), not the alphabetical order the
  other three methods still use.
- **Top-1000 selection** is step 10's own aggregate per-organism score (rank-pct-scaled endpoints averaged
  per organism, read straight from `output/10_auroc_matrix/10_organism_scores.parquet`), not this script's
  own per-pathogen `consensus_score`. **These are different compound sets** for any organism with 2+ merged
  endpoints — only the five single-endpoint organisms (Campylobacter, Enterobacter, E. faecium, H. pylori,
  S. pneumoniae) are guaranteed identical to the PCA/t-SNE/TMAP top-1000.
- **Optional, not fatal, if `10_auroc_matrix.py` has not been run yet** (changed 2026-09-01 — see the
  "Pipeline reorganization" note after step 07 for why). Every other output of this script — the
  background grids, the per-pathogen PCA/t-SNE/TMAP panels, the coadd panels — has no dependency on
  step 10 and is produced regardless. Only this one panel needs it; if step 10 hasn't run, the UMAP
  panel falls back to this script's own per-pathogen `consensus_score` ranking (the same one PCA/
  t-SNE/TMAP use) with a printed note, and rerunning this script after step 10 upgrades it to the
  matched panel. Before this fix, the check ran at the top of the script and blocked EVERY output on
  step 10 — which was one leg of a real circular dependency (this script's background also gates
  steps 11/14/16's figures, and those steps' matrices used to gate step 10 in turn).
- **Density-shaded scatter, one shared colour scale** — user-directed, revised 2026-09-01 (the original
  4-hue `spectrum_cmap(OVERLAP_MATRIX_SPECTRUM)` read as busy/uneven at this scale): each panel's top-1000
  points are shaded by local KDE density (`scipy.stats.gaussian_kde`) through
  `stylia.DivergingColormap("crimson_cobalt").cmap.reversed()` — the house "coolwarm" equivalent (also the
  hue pair matrix 14's own AUROC matrix uses), cool cobalt = sparse, warm crimson = dense, one shared scale
  across all 15 panels. Points are drawn sparsest-first so the densest cluster in each panel is always on
  top, never partly painted over by sparser points. Marker size is smaller than the PCA/t-SNE/TMAP panels'
  (`MATRIX10_UMAP_POINT_SIZE = 2.5` vs `POINT_SIZE = 4`), sized for the smaller panel below.
- **Footprint: `cells=(1.8, 3.0)` = 90 x 54 mm** — user-directed, "half of stylia's two-column print width"
  (180 mm / 2 = 90 mm) for a 3-row x 5-col grid of strictly square 18 mm panels (90 mm / 5 cols = 18 mm;
  3 rows x 18 mm = 54 mm). A fractional-cells figure per the sanctioned exception in
  `docs/figure_conventions.md`.
- **No frame, no ticks, no "UMAP 1"/"UMAP 2" axis labels, no marker legend, no class-colour swatch**
  (the last two dropped 2026-09-01, user-directed) — the only panel chrome is the pathogen name, drawn as a
  real `loc="left"` axis title (the same mechanism `plotting_utils.roc_panel` uses for its own per-cell
  identifier) so it sits in the space above the axes and can never overlap a scatter point, however the
  data happens to be laid out.
- **Fixed axis range `(-1, 1)` both axes** — user-directed. The real UMAP extent runs slightly wider on both
  axes (roughly `-1.17` to `1.09`, per `13_umap_background.csv`), so a thin sliver of the outer background —
  and possibly a handful of top-1000 points — falls outside this fixed frame and is not drawn.
**Memory:** only one pathogen's `key` + `consensus_score` columns (of each ~424 MB prediction file) are read
at a time, immediately reduced to its `PROJECTION_TOP_N` highest rows and discarded — no more than one
pathogen's raw scores, and never all 15 prediction files, are held in memory together. The score ranking
does not depend on projection method, so each pathogen's top-N is computed once and reused across all four.
**Second figure family — the same view from `eos3dys` (CoAdd), UMAP only.** Alongside the 15 ChEMBL-derived
pathogen models, the script draws one more grid driven by a single independent predictor: `COADD_MODEL_ID`
(`eos3dys`, `coadd-antimicrobial-activity`, an array of LazyQSAR models trained on CoADD screening data),
which covers **9** of the same organisms. Same library, same layout, same background grid (reused, not
recomputed) and the same top-1000 rank cutoff, so the two families can be read side by side: agreement is
evidence from an independently trained model, disagreement is a finding.
- **`eos3dys` has no `consensus_score`** — its 22 outputs are independent per-strain, per-assay endpoints —
  so its top 1000 is ranked **per endpoint**, on that endpoint's own score, not per organism. Still a pure
  rank cutoff.
- **Endpoints are grouped onto organisms, one panel each** (9 panels, 3x3 grid). Seven organisms carry 1–2
  endpoints; **E. coli and P. aeruginosa carry 4 each** (extra strains: `lpxC`/`tolC`, `PAO397`). Endpoints
  sharing a panel are drawn as shades of one hue, with the **darkest shade the wild-type reference strain**
  — that ordering comes from `config/endpoint_selection.csv` row order, which happens to list wild-type
  before sensitised/resistant. Each endpoint's name is printed in its own shade, so the annotation is the
  key (a shared legend cannot name endpoints that differ per panel).
- **Endpoint set** = the `eos3dys` rows of `config/endpoint_selection.csv` with
  `assay_type == "bioactivity"` → **20** endpoints. This excludes its two `Homo sapiens` columns
  (`cytotoxicity_ic50`, `hemolitic_activity`), which are selected in `config/cytotoxicity_models.csv` and
  belong to step 16 instead.
- **UMAP only** (`COADD_PROJECTION_METHOD`) — 9 organism panels at four methods each is 4x the panels for
  no added insight, and UMAP is the layout the pathogen figures are read from. Same rationale as
  `TOX_PROJECTION_METHOD`; the engine takes the method as an argument, so this is revisable.
**Key decisions, for review:**
- **Top N per pathogen** (`PROJECTION_TOP_N`, in `src/default.py`) is **1000** — user-directed. The same
  count is used per endpoint for the `eos3dys` family.
- **Grid resolution** (`PROJECTION_BINS`) for the silver background density is **60x60** cells per method —
  sized to stay legible at the ~30x30 mm panel size in a 15-pathogen small-multiples grid, not a fitted
  value.
**Known metadata gap (not fixed here):** `eos3dys`'s Airtable `Target Organism` field omits *Escherichia
coli* although the model has four E. coli endpoints. This figure reads organisms from
`config/endpoint_selection.csv`, so it is unaffected, but the Airtable record should be corrected.

### Former `08_physchem_matrix.py` — folded away 2026-09-01, its stats/figures removed 2026-09-02
*History note: step numbers and script names below are as they were on its date; today's numbers are in the map at the top of this file.*

This script no longer exists as its own file/folder, and its history has two stages. **First
(2026-09-01):** its matrix-building half (raw physchem calculation, column naming, the "all 22 kept
though 5 are near-redundant" and "upstream spelling kept" notes) moved to `06_property_matrices.py`
above, and its stats/figures half (endpoint stats CSV, the 22-panel distributions grid, the
3-descriptor UMAP panel) moved to `12_confounder_analysis.py`, next to the predictor-performance
analysis that was physchem's only remaining consumer. **Second (2026-09-02, user-directed):** that
stats/figures half was removed from step 12 entirely, not moved again — it tested nothing about
activity, and step 12's whole point is the confound check, so a purely descriptive block of physchem
figures didn't belong there. Physchem itself is unaffected: its matrix (step 06) still feeds step
14's predictor-performance analysis as one of the three property families, unchanged; only its
standalone per-descriptor stats/distributions/UMAP are gone. **All prior findings quoted under this
heading are historical** (from before the 2026-09-02 removal) and recoverable from `git log` if the
per-descriptor stats/distributions are ever needed again: 5 near-redundant descriptors (verified on
200k rows: `n_rings`/`n_aliphatic_rings`/`n_aromatic_rings`/`n_saturated_rings` each exactly the sum
of their two carbocycle/heterocycle components; `n_radical_electrons` 0 for all but ~38 of 200,000),
observed ranges MW 198.9–699.5 / cLogP −2.0–7.0 / `n_rings` ≤ 6 (the library's filter, not the
model's), and the three misspelled Datamol column names kept verbatim to match the real CSV header.

## 14_abx_projection.py
**Enrichment figure (2026-12-06, user-directed).** Only the bubble grid (`14_abx_enrichment_bubbles` +
`_key`) is kept alongside the heatmap; the triangle variant, its key and its code were removed. Bubble
size is now |log2(odds ratio)| capped at `ABX_ENRICHMENT_LOG2OR_CAP` (10), as the triangles were, so
depleted (blue) cells are sized like enriched ones; odds ratio 0 is the smallest bubble. The raw
odds-ratio size cap `ABX_ENRICHMENT_OR_SIZE_CAP` (1000) was removed from `src/default.py`.
**Layout (2026-12-07, user-directed):** pathogens down the rows (left), shortened class names along the
bottom, colour bar on the right (ticks every 2.5, tick marks and outline as thin as the 0.5 pt frame); the page was set to
**94 × 60 mm** and is now **97.7 × 60 mm** after adding, left of the grid, step 10's pathogen-class colour band (no text; names
moved left of it). Columns keep the eos19mt order except Penams, placed right after Penicillins (`BUBBLE_CLASS_AFTER`; it is the
penicillin core). The grid frame is fixed at
61.48 × 31.6 mm (`BUBBLE_FRAME_MM`, tuned so the page comes out at that size), so cells are 2.46 × 2.11 mm;
bubbles are sized in points and drawn as true circles. (A vertical layout with classes as rows was tried the
same day and dropped.) Class names are shortened only where the dropped word is implied by the kept one
(`BUBBLE_CLASS_LABELS`): Aminoglycosides (aminocyclitols), Aminopyrimidines (the eos19mt class is any
2- or 4-aminopyrimidine, CHEBI:38338; trimethoprim is only its drawn example), Ansamycins, macrolides (rifamycins are ansamycins), β-lactams (all), Carbapenems, Cephalosporins,
Penicillins (all β-lactams), Phosphonates (phosphonic acid der.), Polyketides I / II, Quat. ammonium.

The antibiotic-resemblance score matrix's endpoints on the library UMAP, plus their pathogen
enrichment. **Matrix-building moved to `08_property_matrices.py` on 2026-09-01** (see the "Pipeline
reorganization" note after step 07) — this step now reads `08_abx_matrix_named.csv` directly rather
than rebuilding it from `config/antibiotic_resemblance.csv`'s 55 selected endpoints across 4 models,
so it no longer needs a raw prediction file open. Everything below is otherwise unchanged: same
column naming (`abx__{model_id}__{column_name}`, a constant group code in the pathogen slot), same
un-normalized convention. Engine `src/eval_abx_matrix.py`, figure `src/plots_abx_projection.py`;
writes to `output/14_abx_projection/`.
**The highlight rule is not a rank cutoff.** 44 of the 55 endpoints are binary or small integer counts,
so each panel shows every compound with a value > 0, capped at `PROJECTION_TOP_N` — never padded. **19
endpoints hit that cap**, so their panels show an arbitrary key-ordered subset, not the full flagged
set; read each panel's `n_shown/n_nonzero` annotation.
**4 endpoints are constant zero library-wide** (`arsenic_cpds`, `b_lactamase_inhibitors`,
`lipopeptides`, `polypeptides`) and are omitted from the **figure only** — they remain in the matrix and
the stats CSV. 32 of 55 have fewer than 1000 non-zero compounds. 66 missing values, kept.
**Reuses step 13's `13_umap_background.csv`** rather than recomputing the density, so its panels are
directly comparable to the pathogen ones. **Point colour (2026-12-07, user-directed):** the points are coloured by their own density on step
15's scale (cobalt → periwinkle → crimson, `plots_projection.density_scatter`), with step 13's vertical
"Relative density" key in the grid's first empty cell, captioned "Non-zero compounds (max 1000)".

### Pathogen top-1000 x eos19mt antibiotic-class Fisher enrichment (replaces the former Jaccard/UMAP
overlap analysis, 2026-09-01)
For every pathogen and every one of eos19mt's 38 antibiotic structural classes (not the mixed
9-endpoint, 4-model set the earlier overlap version used — "belonging to specific antibiotic classes
as defined by eos19mt" is the question actually asked), tests whether being in the pathogen's top
`PROJECTION_TOP_N` (by `consensus_score`, from step 13) is associated with belonging to the class
(value > 0), via a one-sided (`alternative="greater"`) Fisher exact test over the full ~1,355,109
compound reference library. Analysis in `src/eval_abx_enrichment.py`, figure in
`src/plots_abx_enrichment.py`; both replace and delete `src/eval_pathogen_abx_overlap.py` /
`src/plots_pathogen_abx_overlap.py` and their outputs (user-directed).

**Contingency table**, per (pathogen, class) pair, over the full library:

```
                      in top-N     not in top-N
    class member         a              c
    not class member     b              d
```

Compounds with a missing value in that class's column are **excluded from the pair's table**
(never imputed to 0) — the class's own missingness. `scipy.stats.fisher_exact` on `[[a, b], [c, d]]`
gives `(odds_ratio, p_value)`. A class with **no variance** over the resulting universe (e.g. the
four constant-zero eos19mt columns — `arsenic_cpds`, `b_lactamase_inhibitors`, `lipopeptides`,
`polypeptides`) has nothing to test: its `odds_ratio`/`p_value` are `NaN`, not a
computed-but-meaningless value.

**Row order** is eos19mt's 38 classes in `config/antibiotic_resemblance.csv`'s file order — verified
to match the model's own native output order (`eos19mt_v2.csv`'s header). **Column order** is the 15
pathogens in step 10's phylogenetic order, reusing `eval_auroc_matrix.bioactivity_order` /
`organism_order` / `phylogeny_organism_order` rather than re-deriving it, so this matrix's columns can
never disagree with the AUROC matrix's rows.

**`14_abx_enrichment_long.csv`** — 570 rows (15 pathogens x 38 classes): `pathogen_code`, `pathogen`,
`column_name`, contingency counts `a,b,c,d`, `n_class_nan`, `odds_ratio`, `p_value`, and a
Benjamini-Hochberg-adjusted `p_value_fdr` (for reference only — the wide matrices below and the
figure's asterisks always use the raw, unadjusted `p_value`, since multiple-testing correction was
not part of what was asked).

**`14_abx_enrichment_odds_ratio.csv` / `14_abx_enrichment_pvalue.csv`** — the two 38 x 15 wide
matrices (rows = classes, columns = pathogens, both orders above), raw values, one metric each.

**Figure** (`14_abx_enrichment_matrix`): colour = `log2(odds ratio)`, diverging around 0, clipped at
`ABX_ENRICHMENT_LOG2OR_CAP` so the 0/infinite odds ratios that occur (e.g. `glycopeptides` has a
single non-zero compound library-wide, so it lands either entirely inside or entirely outside a
pathogen's top-N) still render at the scale's extreme rather than breaking the colormap — the printed
cell text is always the TRUE odds ratio, never the clipped colour value. A trailing `*`/`**`/`***`
marks the raw p-value at `ABX_ENRICHMENT_SIG_THRESHOLDS` (0.05/0.01/0.001) — a display convenience,
not a multiple-testing claim. One top track shows each pathogen's `organism_class`.

## 15_abx_class_scaffolds.py
Draws one structure figure per eos19mt antibiotic class motif from `config/abx_class_scaffolds.csv`
(no network, no other input). Figure code in `src/plots_abx_structures.py`; writes to
`output/15_abx_class_scaffolds/`.
**Scope: 24 of eos19mt's 38 classes** (user-selected, 2026-12-03). eos19mt defines each class by ChEBI
ontology terms (its `criteria.py`), not by a structure, so every motif is a drawing chosen for this
paper: the ChEBI term's generic SMILES where it has one (beta-lactams, penicillins, carbapenems,
cephalosporins, phenols, quaternary ammonium, sulfonamides), otherwise hand-drawn from the ChEBI
definition and reviewed by the user. The `smarts` column is only used to check example molecules; it
does not define class membership. The two macrocycle classes (`ansamycins_rifamycins_macrolides`,
`polyketides_type_1`) draw a 14-membered lactone as a typical size; their label states the rule
(ring >= 12 atoms).
**Drawing:** the molecule-auditing skill's `svg_for()` recipe (CoordGen, `bondLineWidth = 1` at its 250
px panel, `clearBackground = False`, `PrepareAndDrawMolecule`) plus black atoms, rendered at 600 dpi
with line width and labels scaled up to keep that look. **One shared scale** for all motifs (the
largest at which every motif fits a 1 x 1 cell; set by the tetracycline core), so bonds and labels are
the same size in every file; `15_motif_scales.csv` records each drawing's measured scale. The RDKit
image is placed in a `BasePlot`, so the PDF holds it as a raster image, not vector paths
(user-directed, to keep the exact RDKit look; confirmed acceptable 2026-12-05).
**Class-list check:** the 24 motifs are the 24 classes step 14 draws on the 2026-11-30 snapshot.
Because the list is curated by hand, step 15 compares it with step 14's
`14_abx_enrichment_odds_ratio.csv` (same "drawn" rule as step 14) and prints a WARNING if they differ;
it does not stop. Run step 14 first for the check to apply.
**Cropped files (2026-12-07, user-directed):** each motif file is cut to its drawing plus a 0.5 mm white
margin (`CROP_MARGIN_MM`) instead of a 30 x 30 mm panel, so files range from about 7.6 x 6.7 mm
(quaternary ammonium) to 28.1 x 10.8 mm (tetracycline core). The drawing scale is unchanged and shared,
so placed at 100% the structures keep their relative sizes.
**File numbers (2026-12-07, user-directed):** each motif file is `17_<NN>_<class>`, where `NN` is the class's
row in step 14's bubble grid (01 = top), so the files sort in that order for placing by hand. A row
with no motif keeps its number unused (14, Nucleosides, on the current snapshot; the numbers follow the bubble grid's order,
so Penams is 10).
**Transparent background (2026-12-07, user-directed):** every step 15 file (single motifs and the row) is
saved with a transparent background: PNGs carry an alpha channel, PDFs have no page fill and hold each
structure as an image with an alpha mask (`BasePlot.transparent`, read on the fixed-page save path).
**Motif row (2026-12-07, user-directed; changed 2026-12-16):** `15_motif_row` (was `15_motif_row_top10`), one horizontal row of 100 x 15 mm (at most
100 mm long and 15 mm tall) under step 14's bubble grid, in step 14's column order. **Selection:** the
10 classes with the most filled red bubbles in step 14 (odds ratio > 1 and p < 0.05, over the 15
pathogens): β-lactams (all) 10, Cephalosporins 9, Fluoroquinolones 8, Quinolines 11, Quinolones 8,
Polyketides II 6, Carbapenems 5, Depsipeptides 5; four classes tie for the last two places at 4
(Aminoglycosides, Ansamycins/macrolides, Penicillins, Polyketides I) and the user chose Aminoglycosides and
Penicillins. **Changed 2026-12-16 (user-directed):** Aminoglycosides out; Quaternary ammonium and Pyridinium in,
the classes behind the *C. albicans* and *S. mansoni* bubbles, which the manuscript names (quaternary ammonium:
75 and 12 compounds in the top 1,000, p = 6e-120 and 6e-11; pyridinium: 4 and 1, p = 1e-9 and 0.015). 11 motifs, so
the row is no longer the top 10 by count. Each motif is turned (0-165° in 15° steps; atom labels stay upright) to the angle that
lets the whole row be drawn largest (`plan_row`): all at one shared scale (72% of the single files; 73% with the earlier 10),
at least 1 mm apart, centred on one line, the first and last at the page edges.
**Bubble figure with the motifs (2026-12-07, user-directed):** `15_abx_enrichment_bubbles_motifs` (100.0 x 75.6
mm) is step 14's bubble figure, unchanged (rebuilt from step 14's saved odds-ratio and p-value tables), with
the motif row centred on the whole bubble page (pathogen names to colour-bar label), so it overhangs both ends equally, and a 4 mm band between them
(`LINK_BAND_MM`; 8 mm before, shortened for shorter lines); the motifs sit on the band's top edge (bottom-aligned). Each motif is joined from its bottom centre to the top of its class column by figure 19's
leader line (thin silver cubic S-curve, `LEADER_WIDTH` 0.4 pt); motifs and columns share one order, so no
two lines cross.

## 16_toxicity_projection.py
Endpoint stats and the toxicity projection for the **cytotox** block (`config/cytotoxicity_models.csv`,
24 selected endpoints across 4 models: `eos42ez`, `eos7m30`, `eos3le9`, `eos3dys`).
**Matrix-building moved to `08_property_matrices.py` on 2026-09-01** (see the "Pipeline
reorganization" note after step 07) — this step reads `08_cytotox_matrix_named.csv` directly rather
than rebuilding it, so it no longer opens a raw prediction file for the matrix itself. Writes
`output/16_toxicity_projection/`. Endpoint-stats logic shared with step 08 via `src/eval_property_matrix.py`.
**Every column here is a prediction**, unlike the physchem block's deterministic descriptors. The two
must not be treated interchangeably.
**`eos7m30`'s own 8 physicochemical columns stay `No`** in the config, so `eos4djh` remains the single
physchem source and no two blocks can disagree about molecular weight or logP.
**Carrying the model ID matters here:** two models score HepG2 —
`cytotox__eos42ez__cytotoxicity_hepg2` vs `cytotox__eos3le9__ic50_hepg2_72h_5um` — and the column name
is what keeps them apart.
**Endpoint selection is not made here** — it is the manually curated `selected` column. No threshold or
cutoff is applied; raw outputs pass through unchanged. 0 missing values across all 24 endpoints.

### Toxicity projection (merged in from a former standalone script, 2026-08-06)
The toxicity counterpart of step 13, on the same `eos1klk` chemical-space layout: a silver
full-library density background with each toxicity endpoint's most toxic compounds, coloured by their
own density on step 13's scale with step 13's vertical "Relative density" key to the right of the grid
(captioned "Top 1000 most toxic"; 2026-12-07, user-directed; they were plain crimson before). One
small-multiples figure (`16_umap_top1000_toxicity`), 24 panels — one per `selected == "Yes"` endpoint in
`config/cytotoxicity_models.csv` — scored from step 08's cytotox matrix. Analysis in
`src/eval_tox_projection.py`, figure in `src/plots_tox_projection.py`; writes to
`output/16_toxicity_projection/`. Panels are labelled with both the endpoint and its model ID, since
several endpoints read overlapping biology from different models (two HepG2 readouts, three cytotoxicity
readouts).
**Top N per endpoint** is `PROJECTION_TOP_N` = **1000**, shared with step 13 — a **rank cutoff, never a
score threshold**, so no score value is chosen or reviewed, only a compound count.
**Projection method:** only UMAP (`TOX_PROJECTION_METHOD`) of the four `PROJECTION_METHODS` is drawn —
24 endpoints x 4 methods would be 96 panels, and UMAP is the layout step 13's pathogen figures are read
from, so the two are directly comparable. The engine takes the method as an argument if others are wanted.
**Direction — which end is "most toxic":** all 24 endpoints are ranked **highest-first**
(`TOX_RANK_DESCENDING`). For the 23 classification endpoints the score is the predicted probability of
the toxic/active class, so this is direct. `ld50_zhu` is the one regression endpoint and the one genuine
ambiguity: eos7m30 emits it in `log(1/(mol/kg))`, where the reciprocal inverts the dose scale, so a
higher value is a *lower* LD50 and therefore more acutely toxic. Note that the eos7m30 column metadata
labels it `direction: low`, which describes the underlying LD50 dose rather than the transformed value
actually emitted — **the two disagree, and this was resolved in favour of highest-first by user sign-off**,
corroborated by its positive Spearman correlation (+0.21 to +0.30) with all six independently-trained
cytotoxicity models (eos42ez x3, eos3le9 x2, eos3dys) on a 150k-compound sample.
**Score ranges of each top 1000 are printed to stdout** — worth reading before interpreting a panel, as
the endpoints are very unevenly saturated: `dili`'s top 1000 spans 0.996-0.999 and `sr_are`'s 0.964-1.000
(the cutoff separates almost nothing), whereas `nr_ar_lbd`'s spans 0.393-0.863.
**Memory:** the ~720 MB step-16 cytotox matrix is streamed in chunks reading `key` + the 24 score columns only
(never the `input` SMILES column, which is most of the file), with each endpoint's running top-N reduced
after every chunk.

## 17_eosquality_training.py
Scores a seeded random sample of the Ersilia reference library against each model's **training sets**
with the **pre-fitted eosquality artifacts** (nothing is fitted here): how far does the library sit from what
each Figure-3 model was trained on? Artifacts are `<eos_id>_<vN>_domain.zip` files fetched by
`00_download_data.py` (`--eosquality-only`, uses `eosquality.catalog()` / `fetch()`) into
`data/raw/eosquality_artifacts/`, fitted on the Ersilia reference library v0 with eosquality 0.4.0 (0.4.1 for the
15 ChEMBL antimicrobial models at v1; eos7s53 0.3.2).
One group per (model, organism) of the pathogen-subset endpoints (`config/endpoint_selection.csv`),
plus the cytotoxicity models and `eos11sm` `abx_score`. An artifact holds all training columns of its model;
a group is scored with eosquality's public `run(columns=<group columns>)`, which searches only those columns'
training sets and combines them at the 66th percentile (eosquality's own rule; no extra rule is added here).
A `consensus_score` group uses every non-consensus column of the artifact.
Writes per-molecule scores, a per-group summary (`17_summary.csv`) and, with `--plot-only` (in the `paper`
env), five panels (`src/plots_eosquality_training.py`): `17_eosquality_training`, `17_eosquality_inner_outer`
(+ `_nolabels`), the pathogen-activity dumbbell `17_eosquality_dumbbell` and its violin version
`17_eosquality_dumbbell_violin` (outer = library sample vs training, inner = training vs itself, dot area =
training-set size).
**Violin layout (2026-12-07, user-directed):** the plot frame of `17_eosquality_dumbbell_violin` is fixed at
**53.808 x 45.268 mm** (`VIOLIN_FRAME_MM`; the page, 87.2 x 79.6 mm, is cropped round the content). X ticks,
tick labels and the axis title are on the top axis; the title sits on the line of the first model label. The reference-library key sits below the frame, centred on
it, 3 columns; the training-set size key sits right of the frame, centred on its height, titled "Training
set / molecules" on two lines, with sizes 10², 10³, 10⁴, 10⁵. The model-label column starts half a line below the top of the tick band and runs 5 mm past the bottom of
the reference-library key (`VIOLIN_LABEL_OVERFLOW_MM`). The plain dumbbell keeps its layout.
**Pooled rows (dumbbell only):** `eos3f8h` (EU OpenScreen) and `eos3dys` (CO-ADD) are each drawn as ONE row,
because every pathogen of these models was trained on one compound library (user-directed, 2026-12-01; constant
`EQ_POOLED_MODELS` in `src/default.py`): E. coli, K. pneumoniae and P. aeruginosa of `eos3f8h` share one identical
training set, so their per-pathogen dots were identical. A pooled group (`pooled_<model>` in `17_groups.csv`,
kind `pooled`) is scored with `run(columns=<all the model's pathogen columns>)` (`eos3dys`: all 16 columns, user-chosen,
including the small MIC panels, which lowers its value to 0.268 against 0.267 to 0.351 per pathogen). Its inner values
pool the distinct training sets once each, and its dot area is the library size (largest column), not the sum.
The row is drawn with a pie dot and a striped outer violin in the pathogen colours. The per-pathogen groups stay
in the CSVs and the other panels.
**Inner values** are the leave-one-out distances stored in each artifact (eosquality has no public accessor, so they
are read from the zip's `training_distance` files); for groups with several columns they are pooled across
columns, which is not eosquality's per-molecule 66th-percentile rule (only defined for query molecules).
**Sample:** 10,000 library molecules (`EQ_TRAINING_QUERY_N`, seed `RANDOM_SEED` = 42), the same for every model.
**Not covered** (listed with the reason in `output/17_eosquality_training/17_groups_skipped.csv`): models with no
artifact in the store (checked 2026-12-05: eos2l0q, eos3le9, eos4rta, eos4zfy, eos7kpb, eos8bpb, eos9ivc;
the published artifacts all match the snapshot versions, rechecked 2026-12-07 against the 2026-12-06 snapshot;
eos7s53 was added 2026-12-05), and group columns that
are not in the artifact (2026-12-05: eos5nqn `hts_activity`, whose artifact holds only `tolc_activity`, so the
E. coli eos5nqn group is scored on `tolc_activity` alone; eos3le9 uses its v2 `*_rank` names). Such columns are
listed, never mapped silently.
**Environment:** the `paper` env, with eosquality 0.4.1 since 2026-12-05 (its exact pins RDKit 2026.3.1, FPSim2
0.7.4 and eosframes 1.2.0 match the env; it brought pandas 3). It replaced the older git commit of the exploratory
`xx_eosquality.py`, removed 2026-12-05.

## 18_endpoint_cache.py
First stage of the endpoints atlas (Figure 4); was `xx_endpoint_cache.py` until 2026-12-05. Lists every output column
of the Ready Annotation and Projection models in the snapshot (from the run_columns of step 00), and saves each numeric
one as a `.npy` array in reference-library order under `data/processed/isaura_endpoint_cache/` (about 12 GB; not on
eosvc, it is rebuilt from the Isaura files). `endpoints_all.csv` there records, per endpoint, the model version and why
an endpoint is not used; it goes to this repo's eosvc. Runs locally. `--models` caches only some models;
`--spot-check N` re-downloads random compounds from Isaura and compares them with the files on disk.
**Rebuilt 2026-12-08:** 148 models, 2,236 usable endpoints (77 more than on 2026-12-07). The 2026-12-07 table predated
the last Isaura downloads, so eos3mk2, eos3xhm, eos48ue, eos4cxk, eos4tcc and eos8g50 were "csv missing" there.
**ChemFH (`eos7ye0`) at v3 since 2026-12-08:** until v3 reached Isaura that day, the cache read v2 through
`REFLIB_VERSION_OVERRIDES` (`src/default.py`, now empty). v3 has the same 17 columns; its 10 rule columns equal v2's
and its 7 probabilities correlate 0.984 to 0.993 with v2's. The v2 file is in `tmp/eos7ye0_v2_retired_20261208/`. Still not usable: `eos2srx`, `eos3wzy`, `eos9bll` (not in Isaura) and
`eos6tpo`, `eos8a5g` (text outputs).

## 19_endpoint_pairs.py / 19_endpoint_pairs.sh
Second stage (was `xx_endpoint_pairs.*`): Pearson / Spearman and top- / bottom-k overlap, AUROC, AUPR and enrichment
(k = 100, 1,000, 10,000, 100,000) for every pair of cached endpoints. Too heavy for a laptop: the `.sh` runs it as a
SLURM job array (`plan`, `run` per batch, `validate` against a plain reference implementation), and `merge` joins the
batches into `output/19_endpoint_pairs/endpoint_pairs_all.csv.gz` (46 statistics per pair, 1.1 GB) and then calls
`slim`, which writes `endpoint_pairs_slim.csv.gz` (the columns step 20 reads; nothing filtered). Both files go to this
repo's eosvc. Ties are broken by a seeded random order per endpoint (`RANDOM_SEED` and the file name).
**Local runs (2026-12-08):** a version change makes a model's pairs "new", but its old rows would still be merged, so
the old rows go first: for ChemFH v2 -> v3, `pairs_existing.csv` was rebuilt from the merged matrix without the 37,859
`eos7ye0` pairs, `plan` and `run` (4 batches, 32 workers) computed them again, and the merge holds 2,498,730 pairs, none
twice. The earlier files are in `tmp/19_backup_20261208_chemfh_v2/`.

## 20_endpoint_atlas_layout.py
Lays the endpoint columns of the atlas out on a square grid: one tile per column, placed close to the columns it
agrees with, inside contiguous countries and provinces. Writes the tiles, their members, the layout (a grid
scaffold), diagnostics and a category map.
**Columns (user decisions, 2026-12-01 to 2026-12-15):** the endpoint-pair matrix has 2,236 endpoints; 720 columns are
tiered in `config/atlas_tiers.csv`. Left off: Human targets, ChEMBL targets (`eos1vms`), Antiviral, ToxCast
(`eos481p`), flag columns with fewer than 10,000 flagged compounds, the projection models (they train the Chemical
space SOM), and the 77 columns of `config/atlas_dropped_copies.csv` (pure copies of another column, derived
descriptors, constant classes and uncertainty columns, each signed off in the column audit of 2026-12-15; see
`docs/2026-12-15_atlas_layout_audit.md`). 643 columns make 643 tiles.
**No Broad-spectrum province (user decision 2026-12-16):** it was mostly MolE (`eos6m2k`), whose columns are ~40 human
gut commensal strains; each strain now sits in Gram-positive or Gram-negative by its Gram type
(`config/endpoint_selection.csv`), with `apscore_gpositive` and `apscore_gnegative` beside them, and `apscore_total`
(the overall summary) is left off. The antibiotic-likeness columns (`eos11sm` `abx_score`, `eos6ojg`
`num_sim_0_3_all`, `eos2xeq` `is_sim_known_ab`) moved to Antibiotic classes. 642 columns make 642 tiles.
**Affinity:** top-tail agreement (sign-off 2026-11-30), k = 10,000 (0.7% of the 1,355,109 library): the mean of the two
log enrichments of one column's top-10,000 compounds inside the other's, over the largest possible (0 = chance, 1 =
identical). The 34 sparse columns (fewer than 10,000 compounds above their minimum: the `eos19mt` classes and the
`eos2xeq` motifs) are re-scored on their positive compounds, with a pseudocount of 1 (`ATLAS_SPARSE_PSEUDOCOUNT`),
cached in `20_sparse_affinity.csv`.
**Tile size (user decisions 2026-12-15 and 2026-12-16):** a column's weight is `1 / sqrt(columns of its model)`
(`ATLAS_MODEL_DAMPING` = 0.5: a model with many outputs does not take one share per output), times 2 if Ersilia built the
model (`ATLAS_ERSILIA_FACTOR`), times 2 if the column is in an anti-infective country (Antibacterial, Antifungal,
Antiparasitic; `ATLAS_FOCUS_FACTOR`, the focus of the paper), times 0.5 for substructure flags and motifs (`eos19mt`,
`eos2xeq` and columns with role `flag`). A model's summary columns (consensus and aggregate) weigh 3 times its largest
other column (`ATLAS_SUMMARY_FACTOR`). Weights are scaled to fill the grid exactly, at least one sub-cell per tile. The
anti-infective factor replaced a paper-use factor (1 + 0.25 x analysis steps of this paper that name the model) on
2026-12-16: it gave nearly the same country areas but depended on the paper's own analyses. Tiers no longer change the
size (`ATLAS_TIER_WEIGHTS` all 1).
**Arrangement:** classical MDS of `1 - affinity` between tiles, rotated or mirrored (orthogonal Procrustes) to match the
2026-12-08 orientation (`config/atlas_orientation_reference.csv`). Countries and provinces are grown from their regions
on a territory reference (`config/atlas_territory_reference_v2.csv`): each takes its current area from the cells nearest
its reference region, so only borders move. Chemical space keeps its cells. Inside a province, tiles take its cells by
Hungarian assignment of their embedding positions; a greedy swap repair keeps every country and province one blob.
38 x 38 cells (`ATLAS_GRID`), laid out in 76 x 76 sub-cells. Deterministic, no seed. On 2026-12-16 neighbouring tiles
agree at 0.32 against 0.13 for all pairs; country and province contiguity 1.000.
**Territory reference v2 (user decision 2026-12-16):** built by `tools/build_atlas_territory_reference.py` (run it,
then step 20 again, whenever the areas change a lot). Each province has an anchor point (`config/atlas_province_anchors.csv`)
placed where it was on the signed-off 2026-12-14 map (`config/atlas_territory_reference.csv`, kept), so countries keep
their places and neighbours. The grid is split into compact regions of exactly each province's current area around the
anchors: Hungarian assignment of cells to the nearest anchor, then 8 damped re-centrings (each anchor moves half way
to the centre of its cells). Grown from the 2026-12-14 map itself, whose areas no longer matched the size rule,
Antifungal had become a needle reaching Chemical space, Metabolism and clearance a pinched spike, and Mycobacteria two
pieces. The anchors are a judgement call, chosen to keep the 2026-12-14 arrangement.
**Chemical space:** 100 grid cells, four provinces of 25 (one per reference space, `ATLAS_CHEM_PROVINCES`); step 22
divides each into the 8 x 8 lattice of its SOM (step 21).
**Source:** `output/19_endpoint_pairs/endpoint_pairs_slim.csv.gz` (step 19).
**Environment:** needs `stylia` (in the `paper` env).

## 21_molecule_atlas_maps.py
Builds the molecule x tile matrix for the 217 example molecules in `config/atlas_molecules.csv`: each column's value
is read from the local per-model prediction files (fetched from Isaura by step 00) and converted to a percentile
against the full 1.35M-compound library; a tile's percentile is the mean of its member columns' percentiles. The
per-column tables are written too.
**Molecules:** ChEMBL 37 (2026-05-01) approved small molecules found in the library by exact flat-SMILES match
(the library is only read): all 154 anti-infectives (WHO ATC J01, J04, P01, J02/D01, P02), plus 30 random
withdrawn-or-black-box and 30 random other approved drugs (seed 42). Built by `tools/select_atlas_molecules.py`.
Three more were added by hand on 2026-12-07 for step 24's panel: Terfenadine (CHEMBL17157, withdrawn), Fexofenadine
(CHEMBL914) and Nilotinib (CHEMBL255863, black box). All three are in the library, matched by exact flat SMILES as
the tool does; no new predictions were needed. Re-running the tool would drop them (they are not random picks). Pentamidine (CHEMBL55, ATC P01CX01) was added by hand on
2026-12-27 for the panel, replacing Miltefosine; it is in the library (exact flat-SMILES match), so no new predictions
were needed.
**Tile percentile = reference-library percentile (user decision 2026-12-08):** a tile's value is no longer the mean of the molecule's column percentiles (a mean of percentiles is pulled towards 0.5, so it is not a library percentile). Every library compound gets the tile score (mean of its column percentiles, from step 18's cache), and the molecule's tile percentile is the share of the 1,355,109 library compounds scoring below it (ties half). Chemical space cells keep their closeness rank among the province's cells.
**Drawn value = local consensus, sigma 1.5 (user decision 2026-12-27, `ATLAS_DRAW_SIGMA` = 1.5):** the value step 22
draws (`21_percentiles.csv`) is the library percentile of the Gaussian-weighted mean of the column percentiles of the
tile and its neighbours in the same province (sigma 1.5 cells; other provinces get no weight, so borders stay sharp).
Each tile's own percentile is in `21_tile_percentiles.csv`. History: introduced 2026-12-15; set to 0 on 2026-12-16 with
an averaging surface in step 22, so that the maps were smoothed once only; restored on 2026-12-27 together with the
soft-maximum surface, because the maps had lost the look of the manuscript figure. Measured on what the 12 panel maps
show: own region minus the best other anti-infective region 17 percentile points (15 with the averaging surface, 11
with the soft maximum alone); the maps follow single columns less closely (correlation 0.57 with each tile's own value,
0.68 with averaging), which is the price of clearer regions. Library and molecule percentiles share one mid-rank rule,
so a molecule tied with a block of library compounds takes the block's mid-rank (fixed 2026-12-16; tied flags had been
drawn at 0 or 100).
**Layout check:** `21_layout_fingerprint.json` records the step 20 tiles these tables were built from; steps 22 and 24
stop if it does not match the current layout (tile names are reused by every step 20 run).
**Percentile:** raw (no direction flip, no threshold). Columns in step 07's matrix are read from it, the others from
the model's own prediction file; every column read from a file is listed in `21_column_map.csv`. **Versions:** on
2026-12-07 every input is on the Airtable snapshot 2026-12-06: the 120 prediction files (116 atlas + 4 chemical-space
models) carry the snapshot version; step 07's matrix equals those files (all 58 of its models, checked on 3,000
compounds); and the step 18 cache and step 19 pairs record snapshot versions for every model. All 285 file columns
now match by exact name. (An earlier run, with step 19 computed from newer releases than the local files, needed 56
renamed matches and assumed `*_rank` columns were monotone in the file's score; neither applies now.)
**Missing models:** `eos2b6f`, `eos531m`, `eos7eos`, `eos7s53` and `eos8bpb` had no local prediction file on
2026-12-01 (37 columns, 21 flat tiles). They were fetched from Isaura the same day with
`00_download_data.py --annotation-only` (now `--only`; 1,355,109 compounds each; NaN in `eos2b6f` 3.6%, `eos8bpb` 0.9%, none in the others), and
every tile now has values.
**Chemical space (SOM):** one province per reference space (`ATLAS_CHEM_PROVINCES`, user decision 2026-12-01); the
province is an 8 x 8 lattice (`ATLAS_CHEM_LATTICE`, 64 cells, row-major) of a self-organizing map trained on the 2D projections of
that model alone, staged by step 00 (the same 1,355,109 reference-library compounds): PCA, UMAP, t-SNE and TMAP (8
numbers per compound) for `eos26a4`, `eos1klk` and `eos45di`, the single MolCompass t-SNE (2 numbers) for `eos19dk`.
Each projection is one block, centred and scaled to unit spread (one factor for both axes, the pooled standard
deviation), so every projection counts equally (scaling by extent let TMAP and t-SNE dominate and crushed PCA and UMAP
into their dense cores). Batch SOM, numpy only, deterministic: PCA initialisation, 40 passes on a seeded random sample of
200,000 compounds (`RANDOM_SEED`), neighbourhood narrowing from 3 to 1 cells (`ATLAS_SOM_*`, the start widened to 0.6 of the lattice side; tried on 2026-12-01 on a 49-cell
joint SOM: ending at 0.5 cells gave topographic error 18%, 1.0 gave 4%, 1.5 gave 3% with very uneven cells; 1.0 was taken).
Fit on 2026-12-01 at 8 x 8, topographic error 2.3% / 3.4% / 3.0% / 0.1% (natural products / reference library / Enamine / ChEMBL),
no empty cells, 7,000 to 57,000 compounds per cell. All compounds are assigned to a cell. Each molecule gets, per cell, the
share of library compounds that lie farther from the cell's weight than the molecule does (a closeness percentile, ties
mid-rank), added to `21_percentiles.csv` as `chem:<model>:<i>`. Written: `21_som_cells_<model>.csv` (cell, row, col,
weights, compounds per cell). A molecule far from a reference space (a drug in natural-product space) has no close cell there:
that province stays flat, which is information, not a failure. Distances are in the projection frames, not chemical
distances. 2D projections carry only position, so the terrain is a hill around the molecule's region; the SOM sets its shape
and scale. An earlier joint SOM (`eos1klk` + `eos19dk`, 100 cells) was replaced by these four.
**Why 64 cells (2026-12-01).** A 5 x 5 lattice (25 cells) looked too simple: the 214 molecules landed on 19 to 24 cells and the 1.4-cell
terrain blur merged each province into one hill. Retraining the SOM at 25, 64, 100, 144 and 196 cells (`eos1klk`, `eos19dk`): the
cells that are some molecule's best cell grow from 23 (of 25) to 49 (of 64), 66 (of 100) and 92 (of 196) for `eos1klk` (22, 38, 58 and
73 for `eos19dk`), quantization error falls by half from 25 to 100 cells, topographic error stays at 5% or less, and class grouping (ATC
level-4 subgroups, distance between best cells as a fraction of the lattice side) is unchanged. 64 was taken (user decision); the
cells are drawn smaller than endpoint cells, and their hills use a narrower blur (`ATLAS_CHEM_SIGMA` = 0.8 cells, against 1.4).
**Which models help in ONE SOM (ablation, 2026-12-01, joint 49-cell SOM; superseded by one SOM per province).** The SOM was trained on every subset of the four models. *z* compares how far
apart the best cells of molecules of one ATC level-4 subgroup lie (14 subgroups with at least 4 molecules, 138 molecules)
with shuffled labels (more negative = classes cluster more tightly). *Best value* is each molecule's highest cell value
across the 214 molecules: a low 10th percentile means many molecules are far from every cell and their country is flat.
Neither measure is a goal in itself.

| Models (ref = eos1klk, coconut = eos26a4, enamine = eos45di, molcompass = eos19dk) | Blocks | Topographic error | Within-group distance | z | Best value: median | 10th pct | Min |
|---|---|---|---|---|---|---|---|
| molcompass | 1 | 0.011 | 2.75 | -8.2 | 0.95 | 0.84 | 0.69 |
| coconut | 4 | 0.032 | 3.10 | -6.3 | 0.86 | 0.04 | 0.00 |
| enamine | 4 | 0.034 | 3.74 | -5.4 | 0.95 | 0.79 | 0.23 |
| ref | 4 | 0.041 | 2.97 | -9.0 | 0.88 | 0.59 | 0.03 |
| coconut+molcompass | 5 | 0.034 | 3.37 | -6.2 | 0.84 | 0.03 | 0.00 |
| enamine+molcompass | 5 | 0.025 | 3.09 | -7.0 | 0.90 | 0.74 | 0.22 |
| ref+molcompass | 5 | 0.047 | 2.82 | -10.8 | 0.84 | 0.54 | 0.05 |
| coconut+enamine | 8 | 0.057 | 3.47 | -7.0 | 0.84 | 0.07 | 0.00 |
| ref+coconut | 8 | 0.038 | 3.16 | -11.0 | 0.78 | 0.05 | 0.00 |
| ref+enamine | 8 | 0.025 | 3.19 | -7.1 | 0.89 | 0.60 | 0.08 |
| coconut+enamine+molcompass | 9 | 0.053 | 3.32 | -6.5 | 0.81 | 0.09 | 0.00 |
| ref+coconut+molcompass | 9 | 0.043 | 3.84 | -4.6 | 0.76 | 0.07 | 0.00 |
| ref+enamine+molcompass | 9 | 0.030 | 3.15 | -6.7 | 0.86 | 0.56 | 0.09 |
| ref+coconut+enamine | 12 | 0.034 | 3.45 | -8.2 | 0.83 | 0.14 | 0.00 |
| ref+coconut+enamine+molcompass | 13 | 0.039 | 3.75 | -4.3 | 0.80 | 0.12 | 0.00 |

Reading: MolCompass (`eos19dk`) is the best single addition: alone it clusters classes about as well as `eos1klk` and every
molecule has a close cell (best-value minimum 0.69); `eos1klk` + `eos19dk` is the best balance of the two measures. COCONUT
(`eos26a4`) raises class clustering when paired with `eos1klk` (z -11.0) but leaves about one molecule in ten far from every
cell (10th percentile 0.05), because reference-library compounds and drugs are out of domain in natural-product space. All
four together cluster classes least well (z -4.3). Equal weighting means each model's blocks count in proportion to their
number (`eos1klk`, `eos26a4`, `eos45di` four each, `eos19dk` one).

## 22_atlas_terrain_maps.py
Draws the atlas as a map: territories rebuilt on a fine raster (`ATLAS_GEO_RES` = 40 pixels per cell) with seeded
noise so borders wind, borders traced once per pair of neighbours with a category-colour stripe on each side, names
set along each territory's main axis, hatched out-of-bounds cells and a map-sheet frame. Then, per molecule, the tile
values become a landscape with a multi-hue palette, contours and soft-light relief, in two modes: raw percentile, and
difference from the average example molecule.
**Tiles are not squares (user suggestion, 2026-12-01):** inside each province the land pixels are divided among its
tiles by an area-weighted Voronoi (power) diagram started at the tiles' grid positions, so every tile's area is its
weight over the province's summed weight (exact, no rounding to whole cells) and edges never cross a border; a tile
cut in pieces by a winding border keeps its largest piece. `--tiles` draws the outlines.
**Landscape = soft maximum of tile hills (`ATLAS_TERRAIN_SURFACE = "adaptive"`, the surface of the manuscript figure;
restored 2026-12-27):** each tile is a hill, flat over the tile and falling off as a Gaussian outside it (width 0.6 x the
tile's diameter, clipped to 0.7-2.0 cells, `ATLAS_TERRAIN_ADAPT`); the landscape is the neutral value plus the p-norm
(p = 3) of the high hills minus that of the low ones, capped at the highest nearby tile (`ATLAS_TERRAIN_CAP`) so that
agreeing neighbours make a plateau, not an overshoot. Strong values stay strong. Used on step 21's local consensus.
**Tried and dropped (2026-12-16 to 2026-12-27):** a province-bounded Gaussian average of the tile values
(`--surface average`, `--avg-sigma`, `terrain_field_average`), with no consensus in step 21. It was the only smoothing,
but it pulled every map towards the middle, made hard steps at province borders and stripes in Chemical space; the
user found the maps much worse than in the manuscript.
**Colour scale (user decision 2026-12-08):** percentile maps use a fixed scale: the palette runs from the 0th to the 100th percentile of the reference library, so a colour (and a contour) means the same library percentile on every map, and the bold 50% contour is the library median; the key reads 0 to 100. The palette still turns white at 0.975, which now means the top 2.5% of the library: the user kept this cut-off on 2026-12-08, after seeing that panel B shows more white than with the stretch. Colours show the local consensus of the province, not one column. Relative maps keep the stretch below. Until 2026-12-07 percentile maps also used it.
**Stretch (relative mode):** one logistic stretch per mode, fitted on the 2nd to 98th percentile of all 214 maps so maps are
comparable. Contours every 2.5%, index lines every 10%, bold at 50%. The palette runs through saturated magenta
and reaches white at 0.975, where the highest values peak, so only the true summits glow pale while high
ground stays vivid (user decision, 2026-11-30). The palette has 4096 steps so the short ramp to white shows no banding.
**Chemical space:** one more country of the square map, in the middle so it borders several countries. Its 100 cells,
in four provinces (one SOM each, step 21), carry a value per molecule like any tile, so the standard terrain code draws it: a
landscape per molecule whose summit sits near the molecule's best cells. In `relative` mode a cell is the difference
from the average example molecule, as for every endpoint. Designs tried and rejected (user, 2026-12-01): margin insets; a terrain of the percentile of distance; a
separate landmass; a fixed library density with a dot (the same for every molecule).
**Output:** molecule maps are PNG only (hundreds of files); the base map and colour keys also get a PDF.
Names: a small country with several provinces (Chemical space) gets a shorter name so its provinces find room for theirs; long province names have short display forms (`SHORT_NAMES` in `src/atlas_geography.py`). Border and name placement are indicative, not data. Needs `stylia` (in the `paper` env).

## 23_atlas_legend_panel.py
Draws the legend panel of the atlas figure: a numbered miniature of the base map with its tile outlines, and the numbered key of countries and provinces in the
colours of the map. Numbers (1 to 21, in key order) sit on the provinces and inside the key chips.
**Size:** 2 x 3 cells = 60 x 90 mm, portrait, one third of the 180 mm page width (user decision, 2026-12-05: the earlier tile
close-up added little, so the square was dropped for a larger miniature).
**Antibiotic classes is a country of its own (user decision, 2026-12-05):** `eos19mt` is a class-level model whose 37 tiles
do not correlate with the antibacterial-activity tiles, so `config/atlas_categories.csv` now sets it as a country (fuchsia).
Steps 20 and 22 were re-run: it takes 39 cells and Antibacterial keeps 632. Country hues are now fixed in
`COUNTRY_HUES` (`src/plots_atlas.py`), so a new country no longer shifts the others.
**eos2xeq columns (user decision 2026-12-08):** the model row put all seven columns in Antibacterial / Broad-spectrum.
`has_pains` and `has_brenk` now go to Drug-likeness and synthesis / Chemotypes and alerts (next to ChemFH), and the four
antibiotic motifs (β-lactam, carbapenem, fluoroquinolone, nitrofuran) to Antibiotic classes; `is_sim_known_ab` stays in
Broad-spectrum. Step 20 was re-run; the tiles keep their ids.
**Environment:** needs `stylia` (in the `paper` env).
**Position swap (user decision, 2026-12-05):** Antibiotic classes sits above Drug-likeness on the right edge. Step 20 exchanges
the centroids of the paired countries in `ATLAS_SWAP_COUNTRIES` (`src/default.py`) before the layout; contiguity is unchanged
(country 1.000, province 0.997). This removed the small tongue of the Absorption province (tiles `eos39dp:ppb` and
`eos81ew:pampa5_proba1`) that poked into Drug-likeness.
**Straight-segment geography (user decision, 2026-12-05):** `build_geography(style="segments")` (default, `src/atlas_geography.py`)
replaces the noisy winding territories. All tiles are the cells of one power diagram over the sheet (area = the tile's
grid cells; the 64 SOM cells of a Chemical space province are spread over that province's grid cells), a province is the union
of its tiles, and country and province borders run along the shared tile edges, so every outline is made of straight
segments. The old construction stays available as `style="smooth"`. Chemical space cells are stored apart as
`tiles["lattice_polys"]` and drawn by the legend. Known limits: Antibacterial / Mycobacteria is in two pieces (a small
fragment next to Permeability) and the country names of Drug-likeness and Chemical space can touch province names.
The terrain maps in `output/22_atlas_terrain_maps/png` predate this and need step 22 re-run.
**Border smoothing:** after the power diagram, every border chain is smoothed (25 Laplacian steps of 0.5, `smooth_iter` and
`smooth_step` in `_build_segment_geography`), junctions and sheet edges pinned, so Chemical space and the other countries lose
the spikes where small and large tiles interlock; tiles and borders move together and stay straight-edged.
**Meander (user decision, 2026-12-05):** the first straight-edged version looked like a Voronoi diagram, not a map. Every shared
tile edge is now cut into pieces of at most 0.3 cells and the whole diagram is displaced by one smooth field (`warp` in
`_build_segment_geography`: correlation 1.1 cells / amplitude 0.22 cells, plus 0.4 / 0.06; zero on the sheet edge). Shared vertices
and edge points move together, so tile outlines and borders still coincide; border smoothing was lowered to 8 steps.


## 24_atlas_compound_panel.py
**Light pink summits (user, 2026-12-15):** readers took the flat white summits for empty areas. The top of the terrain
ramp (`ATLAS_TERRAIN_STOPS`, 0.95 to 1) now fades from a light to a very light pink, and thin level lines are drawn every
0.005 above 0.92 (`SUMMIT_*` in `src/plots_atlas_terrain.py`). This applies to every terrain map; steps 22 (the sixteen
molecules, both modes, with `--export-arrays`), 32 (`literature_panel`, map stage) and 24 were re-run.
Panel B of the atlas figure: fifteen compound terrain maps (percentile mode) in a 5 x 3 grid, 120 x 90 mm (4 x 3 cells), each captioned with the compound name and its class. Run step 22 first with the same fifteen names:
`22_atlas_terrain_maps.py --names <the fifteen> --mode percentile --export-arrays`.
**Compounds** (revised 2026-12-16 and 2026-12-27, user; rows are stories). Row 1, antibacterials in map order:
Linezolid, Nalidixic acid, Ciprofloxacin, Penicillin G, Pretomanid. Row 2, antifungals and antiparasitics: Fluconazole,
Ciclopirox, Praziquantel, Chloroquine, Primaquine. Row 3: Pentamidine (an approved antiprotozoal for leishmaniasis and
trypanosomiasis; its two highest regions are malaria 83 and Leishmania 81, with Helminths 77 and Antifungal 74 close
behind) and Voriconazole (an antifungal), then the new compounds from step 32 (Butyrolactol A, DN1, NG1). Pentamidine
replaced Miltefosine on 2026-12-27: Miltefosine's map lit up Antifungal (95) above its Leishmania tiles (82). No
antileishmanial reads cleanly: the three Leishmania columns (eos60mw) also rank Fluconazole, the antimalarials and some
NSAIDs at the top; amphotericin B, the antimonials, paromomycin and allopurinol are not in the reference library.
Clotrimazole was tried first in Voriconazole's place and dropped because it lit up nearly every anti-infective region.
Each approved drug was kept only if its own region is clearly above the other anti-infective regions (2026-12-16
review in `docs/2026-12-15_atlas_layout_audit.md`). Run step 22 with the twelve approved names first.

## Layout compactness and geography (2026-12-05)
Step 20 adds a capacity-constrained Lloyd iteration to the country and province splits (`ATLAS_COMPACT_PULL = 0.25`, `ATLAS_COMPACT_ITERS = 12`). It removed the Mycobacteria exclave (province contiguity 0.997 to 1.000) and raised neighbour affinity (0.232 to 0.240). Step 22 uses the smooth border style with `ATLAS_GEO_SEED = 1`, chosen by eye (seed 42 folded the Chemical space edge). Country names on the maps and in the legend are bold title case, never all capitals.

**Seed 8 (user decision, 2026-12-08).** On the new layout (ChemFH, BayeshERG and FASTSOLV added, 38 x 38 grid) seeds 1-8 were compared by eye; seed 8 was chosen (seed 2 grew an Antifungal tongue, seed 4 a pinched neck, seeds 3 and 5 crowded the Drug-likeness names). On this layout Helminths is a block of 28 cells with its name inside it.

**Geography spikes (2026-12-05).** Step 22 now uses `ATLAS_GEO_SEED = 6` (compared with seeds 1-6 on the current layout), `ATLAS_GEO_SMOOTH = 0.9` and `ATLAS_GEO_OPEN = 0.7`: after the noise, each territory is morphologically opened (`atlas_geography._open_labels`), which removes slivers and peninsulas narrower than 1.4 cells and rounds wedge tips. All three values were chosen by eye.

## Atlas panels B and terrain colour (2026-12-05)
**Cell swaps:** `ATLAS_CELL_SWAPS` (`src/default.py`) exchanges three pairs of cells in the finished step 20 layout, chosen by eye, so Toxicity no longer reaches the bottom edge as a wedge. Each tile keeps its province; neighbour affinity changed from 0.240 to 0.239.

**Panel B (step 24):** 5 x 3 maps of 21.6 mm, name and class under each, a percentile colour key along the bottom (ticks at 0, 25, 50, 75, 100 placed through the step 22 logistic stretch). The first four compounds are the review drugs, the other eleven are placeholders. Country borders are a plain white line and contours are thinned (`LINE_SCALE = 0.4`) because the maps are about 22 mm.

**Terrain saturation:** `ATLAS_TERRAIN_SATURATION = 1.0` (`src/default.py`), the palette signed off on 2026-11-30. On 2026-12-05 70% saturation and three alternative palettes (muted hypsometric, even-lightness, cool-to-warm earth with lighter blues) were compared by eye and rejected; the setting stays available for lower values.

## 25_molport_condense.py
Condenses the MolPort predictions into one queryable table: one parquet part per chunk under
`tmp/molport_condensed/`, with the columns listed in `config/molport_endpoints.csv` side by side. Runs in
about a minute (15 ChEMBL models: 533 parts, 3.4 GB, 5,322,799 compounds).
**Inputs (rewritten 2026-12-07):** one CSV per model in this repo's eosvc, `key, input, <outputs>`, every
compound in the standardized library order: `data/raw/molport/{model}_{vMajor}.csv`, then
`data/raw/chembl_predictions/molport/` (the 15 ChEMBL models). No S3 credentials are needed any more; the
step used to stream the AI2050 chunk files from a private bucket.
**eos4n4d_v1 (assembled here, 2026-12-08):** the AI2050 bucket held 532 of 533 chunks; chunk 528 was run on this
machine with Ersilia 0.1.64 (Docker image `ersiliaos/eos4n4d:latest`, built 2026-10-30; the snapshot lists v1.1.0), after the same image reproduced 500
cluster predictions from chunk 527 exactly. Two ferrocene-type compounds in chunk 528 have no prediction, as in eos11sm.
**Versions come from the Airtable snapshot**, not from the config's `version` column: a config row at
another version is reported and the snapshot version is read; a model absent from the snapshot is skipped.
Columns are named `{model}_{vMajor}__{column}`. On 2026-12-07, 26 of the 44 configured models were behind
the snapshot (the 15 ChEMBL models v5/v6 -> v1, and 11 others), so step 26's hard-coded column names and
the config need updating once all files are uploaded.
**Missing files stop the step** unless `--allow-missing` is given, which condenses the models present and
lists the rest (also written to `_manifest.json`). A configured column absent from a file always stops it.
**Row alignment is asserted, not assumed.** Every chunk compares the `input` column of all models and
writes nothing on a mismatch, and every file must hold exactly the library's rows.
**Chunk boundaries:** the per-model files carry none, but step 26 needs them to assign catalogue IDs.
`config/molport_chunk_sizes.csv` holds the rows per standardized chunk, taken from the table the earlier
S3 version of this step built with the same alignment check. **22 of the 533 chunks are short** (standardization
dropped molecules), not only chunks 12 and 34. Checked 2026-12-07: the rewritten step reproduces that table's
`input` column in all 533 chunks, and the ChEMBL sub-model columns are identical to the v5/v6 values (only
`consensus_score` changed with v1).
**Model choices kept from the S3 version:** `eos4k4f` is excluded (run on the raw, not the standardized,
library); `eos7ike` (eNTRy rules) is excluded for incomplete coverage (417 of 533 chunks); `eos7m30` (ADMET)
replaces `eos7d58`, which is no longer in the snapshot (same 49 columns).
**Output location:** `tmp/`, a derived cache rebuilt from `data/raw` in a minute.

## 26_molport_recipes.py
**Default since 2026-12-08: the selection tree.** Builds six named datasets from the condensed
table, each the one before it narrowed by one step, and writes the three leaves with every
compound ranked and the best compound of each Murcko scaffold flagged (`scaffold_representative`).
The older recipes (described after this section) still run with `--recipes all`.

```
molport_data -a-> molport_a -b-> molport_ab                                   malaria (leaf)
                            -c-> molport_ac -d-> molport_acd -e-> molport_acde narrow spectrum (leaf)
                                                             -f-> molport_acdf broad spectrum (leaf)
```

Each step was signed off by the user on 2026-12-08. Counts are from the condensed table rebuilt
that day from the 2026-12-06 model snapshots. The tree page is kept as a private Claude artifact.

| step | dataset | compounds | rule |
|---|---|---|---|
| a | `molport_a` | 1,557,947 | The STEP 1 physchem, alerts and toxicity rows (below), **plus CO-ADD cytotoxicity < 0.50 and haemolysis < 0.50** (eos3dys, moved here from Track 2.1). The four antibiotic rows moved to d: eos19mt classes overlap antimalarial chemotypes and must not filter the malaria branch. |
| b | `molport_ab` | 168 (131 scaffolds) | At least **2 of 3** doors agree. MMV: eos4rta NF54 LDH or luminescence single-point rank in the **library top 0.5%** (≥ 0.604 / ≥ 0.640). MAIP: eos4zfy `maip_score` in the **library top 0.5%** (≥ 60.1). ChEMBL: eos4an7 `consensus_score` **≥ 0.5**. |
| c | `molport_ac` | 3,805 | Track 2.1's three doors and chembl confirmation, unchanged (below). |
| d | `molport_acd` | 1,953 (1,463 scaffolds) | The four STEP 1 antibiotic rows, **plus no β-lactam motif** (eos2xeq `betalactam_motif` < 0.5). |
| e | `molport_acde` | 217 (153 scaffolds) | All four Gram-positive models below the library p75 (Track 2.1b, below), **and no CO-ADD MRSA or EU-OS S. aureus / E. faecalis score ≥ 0.50**. |
| f | `molport_acdf` | 109 (95 scaffolds) | Not in e, **and** eos18ie ≥ 0.3, **or** ChEMBL Gram-positive consensus ≥ 0.5 in ≥ 2 of 3 (eos8lcw, eos81zy, eos5q52) confirmed by any CO-ADD MRSA / EU-OS Gram-positive score ≥ 0.50. |

**Why these cutoffs.**
- **b, top 0.5%:** neither MMV nor MAIP comes with a recommended cutoff. MAIP's authors, in their
  2023 prospective screen, took the top ~1% of 7.6M MolPort compounds per method. The user chose
  0.5% over 1% (430 compounds) and 0.1% (29). eos4an7 is a LazyQSAR rank, so 0.5 is the drug-like
  p90 (2.94% of MolPort).
- **b, two of three:** there is no independent malaria model precalculated on MolPort to confirm
  with, as CO-ADD / EU-OS do for bacteria, so agreement between models plays that role.
  Routes: MMV + ChEMBL 95, MMV + MAIP 38, MAIP + ChEMBL 31, all three 4.
- **b, not used:** the two MMV IC50 outputs, MMV HepG2 (eos3le9) and the MAM model (eos80ch).
- **d, β-lactam:** closes the gap recorded at STEP 1 sign-off (β-lactam motifs survived STEP 1).
- **e, the 0.50 exclusion:** removes the 20 compounds that the p75 rule keeps but CO-ADD or
  EU-OS predict Gram-positive active.
- **f:** built like c's doors. There is no Gram-positive equivalent of GNEProp. The confirmation is
  nearly all the CO-ADD MRSA MIC model.

**Scaffold representative, per leaf:** b by number of doors, then the mean library percentile of
the three malaria scores (MMV as the higher of LDH and luminescence); e by the
`track21b_gramneg_selective` recipe score; f by the `eskape` (breadth) recipe score. Analogues are
kept and flagged, never removed.

**EU-OS and CO-ADD** are read from the condensed table since 2026-12-08: eos3dys v3 and eos3f8h v3
are precalculated on all 5.3M compounds (`role = external` in `config/molport_endpoints.csv`). On
the 24,567 compounds of the earlier local run they agree at Spearman 1.0 on all 29 columns.

**What 0.5 and 0.65 mean (wording corrected 2026-12-08, rules unchanged).** The ChEMBL consensus
scores (c's chembl door, f's chembl door, b's eos4an7) and the CO-ADD / EU-OS scores are LazyQSAR
ranks against a fixed reference of drug-like molecules, not probabilities: 0.5 = beats 90% of that
reference (p90), 0.65 = beats 99% (p99, the models' documented decision boundary for a hit). So the
chembl doors admit at the p90 and the CO-ADD / EU-OS confirmation in c is at the hit boundary.

```bash
python scripts/26_molport_recipes.py                  # the tree
python scripts/26_molport_recipes.py --recipes all    # the older recipes
```

Outputs: `26_molport_{ab,acde,acdf}_selection.csv`, `26_tree_counts.csv`, `26_step_{a..f}.csv`
(what each criterion admits or removes) and `26_tree_summary.csv`. `26_tree_percentiles.csv` feeds the step 34
dots: for each dataset and each of the 107 columns the tree filters on, the mean MolPort percentile (mid-rank over
all 5,322,799 compounds). Each column carries the direction its step favours (user sign-off 2026-12-08): `lower`
for toxicity, alerts, ChemFH, antibiotic classes and similarity, abx_score, logP; `higher` for QED, complexity and
every malaria and Gram-negative activity column; `range` for molecular weight (kept between two bounds, never
turned); `grampos` for the Gram-positive columns, favourable low on the narrow leaf and high on the broad one.
Binary filters also carry `flag_share` (share of compounds with a value > 0), and an extra row,
`eos19mt_v3__any_class`, gives the share where any antibiotic class fires. Every column also carries `tail_share`, the
share of the dataset's compounds at or above MolPort's 90th percentile (mid-rank percentile ≥ 0.90; user decision
2026-12-08). Tied columns put less than 10% of MolPort itself in that tail (mean 6.2%), so the step 34 enrichment is
taken against MolPort's own tail share, not against 0.10.

### The older recipes
Applies **fourteen** selection recipes to the condensed table and writes ~100 scaffold-diverse
compounds each to `output/26_molport_recipes/`, plus `26_recipe_summary.csv`. Their shared STEP 1
is, since 2026-12-08, step a plus the four antibiotic rows of step d: the 2026-12-07 STEP 1 plus
the CO-ADD toxicity filters. The track gates no longer apply CO-ADD toxicity themselves.
**Model versions (2026-12-07):** every column name is `{model}_{vMajor}__{column}` at the Airtable snapshot's
version, as step 25 writes it: the `version` columns of `config/molport_endpoints.csv` and
`config/molport_recipe_blocks.csv` and the names written in the script were moved to the snapshot (the 15 ChEMBL
models v5/v6 -> v1; eos2xeq v2, eos19mt v3, eos7ye0 v3 and eight more), and `eos7m30` replaces `eos7d58`. Scores
will change once step 25 is rerun on the new files: the ChEMBL consensus scores changed with v1, and new
major versions of the other models may give different values.

**Full design note: [`docs/2026-12-05_molport_recipes.md`](../docs/2026-12-05_molport_recipes.md).**
That file carries the per-recipe rationale, the evidence-quality table and the decisions still
awaiting sign-off. This section covers only the mechanics.

**Recipes are declared, not coded.** `config/molport_recipe_blocks.csv` holds one row per
(recipe, block, column) and `config/molport_recipe_stories.csv` holds the narrative purpose of
each; both are generated by `tools/build_molport_recipe_blocks.py`. Adding a recipe is a config
change, not a code change. `config/molport_endpoints.csv` keeps one job only: deciding what
step 25 downloads.

**Scoring — percentile rank, not thresholds.** Each endpoint becomes a percentile rank over the
library, flipped where `direction == lower`. Absolute cutoffs are never used: `eos5nqn`'s outputs
have a median of 0.0004 and a 99th percentile of 0.07, so a fixed probability threshold would mean
something different for every model.

**Three reductions, applied before anything is combined.** This is the most important mechanical
choice in the design, and it replaces the old flat mean over scored columns:

| reduction | why |
|---|---|
| columns -> model (mean) | `eos4an7` emits 52 columns, `eos3804` emits 1. Otherwise one model outvotes another 52:1. |
| models -> organism (mean) | *S. aureus* has two models, *E. faecium* has one. Otherwise *S. aureus* counts double. |
| blocks -> score (weighted mean) | activity 1.0; gate, liability, adme, chemotype 0.5. Otherwise a 13-column liability block outvotes a 3-organism activity block. |

The old behaviour weighted a recipe by how many assays happened to be curated for each organism.

**Four scoring modes**, set per recipe in the config:

| mode | definition |
|---|---|
| `depth` | mean organism percentile |
| `breadth` | fraction of organisms above the 99th percentile |
| `orthogonal` | per organism `min(curated, experimental)`, then `max` across organisms |
| `selective` | `best - mean(others)`, rescaled to [0,1]; the winning organism is reported per compound |

`orthogonal` takes the **minimum** of the two evidence types on purpose: a compound scores only
where a ChEMBL-curated consensus model and an independent laboratory whole-cell screen agree, so no
single over-confident model can carry a hit. Only four organisms have both (*E. coli*,
*S. aureus*, *A. baumannii*, *N. gonorrhoeae*) - that scarcity is the binding constraint on the
most rigorous recipe in the set.

One deliberate exception to the mean rule: the `chemotype` block of `novel_chemotype` is reduced
with **min**, because "belongs to no known antibiotic class" must be governed by the strongest of
the 38 class matches. Averaging would let an obvious macrolide pass on the 37 classes it is not.

**Every recipe reports spectrum.** `spectrum_breadth` (how many organisms a compound clears at the
99th percentile) and a per-organism percentile column ride along in every selection, whatever the
recipe scored, because it is the most useful single piece of context for reading a hit.

**Evidence quality is not uniform and the recipes do not hide it.** Training-set sizes range from
544,107 compounds (`eos43d6`, *M. tuberculosis*) to 438 (`eos5qya`, *N. gonorrhoeae*) and 96
(`eos7iak`, *Campylobacter*). The `enteric` and `gonorrhoea` recipes rest on the bottom two and are
labelled EXPLORATORY in their stories: a hit there is a hypothesis about a model, not a compound.

### STEP 1 — the pre-filter shared by every recipe

**Signed off 2026-12-07. ON by default; disable with `--no-step1`.** One library-wide gate on
four axes, applied before any recipe-specific scoring, so every recipe ranks within the same
pool. **It keeps 1,202,677 of 5,322,799 compounds (22.59%).**

Like the novelty filter it is applied *after* percentile ranks are computed and *before* the
pool cut, so a compound's score never depends on which filter is active — only whether it is
eligible to be picked.

| axis | criterion | removes alone | removes here | remaining |
|---|---|---|---|---|
| physchem | MW 300–600 | 820,815 | 820,815 | 4,501,984 |
| physchem | QED > 0.4 | 739,751 | 658,893 | 3,843,091 |
| physchem | logP ≤ 5 | 671,972 | 304,146 | 3,538,945 |
| physchem | `eos12x7` nsps_score > 12 | 1,723,568 | 909,495 | 2,629,450 |
| alerts | no PAINS (`eos2xeq`) | 308,037 | 135,370 | 2,494,080 |
| alerts | no Brenk (`eos2xeq`) | 1,510,130 | 425,845 | 2,068,235 |
| alerts | ≤ 3 of 7 ChemFH flags (`eos7ye0`) | 872,931 | 87,375 | 1,980,860 |
| toxicity | HepG2 ≤ 0.2 (`eos42ez`) | 1,624,159 | 340,182 | 1,640,678 |
| toxicity | HSkMC and IMR90 ≤ 0.5 (`eos42ez`) | 95,233 | 5 | 1,640,673 |
| toxicity | ≤ 3 of 12 Tox21 > 0.5 (`eos7d58`) | 297,425 | 5,772 | 1,634,901 |
| antibiotic | no antibiotic class fires (`eos19mt`) | 426,308 | 116,387 | 1,518,514 |
| antibiotic | not similar to known abx (`eos2xeq`) | 6,112 | 217 | 1,518,297 |
| antibiotic | no AntibioticDB neighbour at Tc 0.3 (`eos6ojg`) | 1,595,339 | 268,165 | 1,250,132 |
| antibiotic | `eos11sm` abx_score ≤ 0.2 | 598,916 | 47,455 | **1,202,677** |

"Removes here" is order-dependent and the order above is the one signed off; the 1,202,677
total is not. Written to `output/26_molport_recipes/23_step1_cascade.csv` on every run.

**Why the Tox21 count and not hERG or DILI.** The ADMET endpoints are not calibrated for an
absolute cutoff on this library: `dili` has a median of 0.921 and `herg` 0.620, so a 0.5 rule
would remove 77% and 64% of MolPort on model calibration rather than on toxicity — while
`nr_ar_lbd` (median 0.010) would remove 0.03%. Requiring *zero* of all 19 endpoints below 0.5
keeps only 4.4% of the library. STEP 1 therefore counts positives across the **twelve Tox21
assays proper** (`nr_*`, `sr_*`) and leaves the seven clinical endpoints out. If hERG and DILI
are ever wanted they belong as within-library percentile ranks, not absolute cutoffs.

**Two criteria are near-inert in this order and are kept only for completeness of the
methods**: the skeletal-muscle/lung-fibroblast gate removes 5 compounds beyond HepG2 ≤ 0.2,
and `eos2xeq is_sim_known_ab` removes 217 beyond the class and AntibioticDB filters.

**Known gap.** STEP 1's antibiotic axis supersedes the `--novelty` presets below and omits
their four structural motifs, so **1,318 β-lactam-motif compounds (0.11% of the pool) survive
it**. Fluoroquinolone, nitrofuran and carbapenem motifs are removed anyway by Brenk and the
class filter. Layer `--novelty strong` on top to exclude the β-lactams too.

**The risk to revisit first** if a recipe comes back thin or chemically monotonous is Brenk
(425,845) plus nsps > 12 (909,495): together 1.33M removed on lead-likeness grounds rather
than liability grounds. The toxicity gates are not the place to look.

```bash
python scripts/26_molport_recipes.py                  # STEP 1 on, the signed-off default
python scripts/26_molport_recipes.py --no-step1       # pre-STEP-1 behaviour
```

### STEP 2, TRACK 2.1 — Gram-negative, entered through three doors

STEP 2 splits into two tracks, both drawing from the STEP 1 survivors. Track 2.1 asks for
Gram-negative whole-cell activity. Its eligibility gate is a **union, not a cascade**: a
compound enters through any door, and the `route` column in the output lists every door that
admitted it (e.g. `chembl+collins`). Signed off 2026-12-07. Recipe `track21_gramneg`; the
gate is `track21_entry()` in the script.

| Door | Criterion | Admits (MolPort) |
|---|---|---|
| `gneprop` | `eos5nqn` **both** `tolc_activity ≥ 0.2` **and** `hts_activity ≥ 0.2` | 11,147 |
| `collins` | **either** `eos4e40 inhibition_50um ≥ 0.5` **or** `eos3804 abaumannii_inhibition_probability ≥ 0.5` | 21,054 |
| `chembl` | `consensus_score ≥ 0.5` in **at least 3 of 5**: `eos5eya` *E. coli*, `eos2e3s` *P. aeruginosa*, `eos6wb7` *K. pneumoniae*, `eos9bpi` *Enterobacter*, `eos21dr` *A. baumannii* | 76,315 |
| | admitted by more than one door | 5,127 |
| | **union** | **103,332** |
| | **union ∩ STEP 1 — the Track 2.1 pool** | **20,351** |

20,351 compounds, 13,492 distinct Murcko scaffolds, median pairwise Tanimoto 0.137. Routes:
`chembl` 19,471 · `collins` 435 · `gneprop` 315 · `chembl+collins` 127 · `chembl+gneprop` 3.
Before the `chembl` door was added (earlier the same day) the pool was 880: 318 `gneprop`,
562 `collins`, 534 scaffolds.

**The `chembl` door, and its two caveats.** 0.5 is a LazyQSAR rank, not a probability: the
compound beats 90% of a fixed reference of drug-like molecules. It is looser than the models'
documented decision boundary for a hit, 0.65 (p99), which is applied instead in the CO-ADD /
EU-OS confirmation. (Corrected 2026-12-08: earlier text called 0.5 each classifier's own
decision boundary.) And it is not equally strict per organism — share of the STEP 1 pool at ≥ 0.5: *E. coli*
1.0%, *A. baumannii* 2.6%, *K. pneumoniae* 5.4%, *Enterobacter* 6.2%, *P. aeruginosa* 7.3% —
so a 3-of-5 vote can be met by the three most permissive models alone. And these scores are
not calibrated like GNEProp (library means 0.17–0.22), so 0.5 is only ~2.5× the mean: much
weaker enrichment than the other doors. The door supplies 96% of the pool and is meant to be
**narrowed afterwards with the EU-OpenScreen (`eos3f8h`) and CO-ADD (`eos3dys`) models**, which
were never precalculated on MolPort and are being run on these 20,351 compounds only (local,
`tmp/track21_euos_coadd/`, ~150 compounds/min per model). Also note that the ChEMBL consensus
scores track general antibacterial activity more than Gram-negative activity specifically:
*S. aureus* ChEMBL correlates 0.61 with *E. coli* ChEMBL.

**Why the thresholds are where they are.** `eos5nqn` is calibrated: its library means are
0.00434 (`tolc`) and 0.00235 (`hts`), implying base hit rates of 0.43% and 0.24%. Those sit
inside the 0.1–0.5% the source screen reports, so the calibration assumption is checkable and
checks out, and 0.2 is **~46× and ~85× the screen's own hit rate**. ⚠️ **That multiple is our
justification, not the paper's threshold** — bioRxiv returned HTTP 403 to every automated
fetch, so the authors' own criterion was never read. Do not cite it as theirs.

The same logic does **not** transfer to the Collins models. `eos4e40` (Stokes 2020, halicin,
*E. coli* at 50 µM) and `eos3804` (Liu 2023, abaucin, *A. baumannii*) have library means of
0.0274 and 0.0438 — matching 46× would need a probability above 1. At 0.5 they sit at ~18×
and ~11× their own screens' rates, and take the top 0.034% / 0.013% of the STEP 1 pool.

**Why a union.** The doors barely agree. Inside the STEP 1 pool, Spearman between `eos5nqn`
`tolc` and the Collins models is **0.16** and **0.28**, and −0.25 to −0.01 with the five
ChEMBL consensus scores; at ≥ 0.4 the GNEProp and Collins doors share **zero** compounds. They are independent votes, not a strict/loose pair of the same test. The
union is also *more* diverse than either door alone (median Tanimoto 0.128 vs `gneprop`'s
0.150 over its own 318).

**Not a cross-check:** `eos74km`'s `gram_negative` class probability correlates with none of
these three models (|ρ| < 0.05). It is not measuring the same thing; do not use it to validate
this track.

**Known and unresolved — the joint ranking collapses the `gneprop` door.** Measured on the
two-door pool of 880, before the `chembl` door existed: ranking all 880 together and
diversity-picking 100 returned **98 `collins` / 2 `gneprop`** (GNEProp median rank 658 of
880). Not re-measured on the 20,351-compound pool. Two causes, only one legitimate:

1. *Circularity.* `eos4e40` and `eos3804` are two of the eleven columns in this recipe's
   activity block, so compounds admitted by the Collins door are then ranked using the same
   models (activity block mean 0.695 vs 0.552).
2. *A real permeability gap.* `eos5nqn` was trained on an **efflux-deficient tolC** strain, so
   it calls active things wild-type *E. coli* pumps out, and the accumulation/efflux gate block
   marks them down (0.462 vs 0.561). This is evidence, not an artefact.

No fix has been applied. **Compounds are still being accumulated across tracks, so Track 2.1
is run with `--n-select 0`, which writes the whole eligible pool instead of picking 100.** The
ranking question is deferred until the final slate is assembled.

```bash
# all track pools, whole, no diversity pick. --pool-size must exceed the pool (default 10,000
# would silently truncate Track 2.1 to its top-scoring 10,000).
python scripts/26_molport_recipes.py \
    --recipes track21_gramneg,track21b_gramneg_selective,track22_grampos \
    --n-select 0 --pool-size 1000000
```

Outputs `output/26_molport_recipes/23_track21_entry.csv`, `23_track21b_entry.csv` and
`23_track22_entry.csv` (what each door and filter admits) alongside the usual selection CSVs.

#### Track 2.1 narrowing with EU-OpenScreen and CO-ADD

Neither `eos3f8h` (EU-OpenScreen, 7 columns) nor `eos3dys` (CO-ADD, 22 columns) was
precalculated on MolPort. Both were run locally on 2026-12-07, only on the track pools: the
20,351-compound Track 2.1 pool and the 4,216 Track 2.2 compounds not already in it — 24,567 in
all, in `tmp/euos_coadd/predictions.parquet` with a `provenance.json` beside it. (`tmp/`, not
`data/`: `data/` syncs to a public bucket and MolPort-derived predictions are not cleared for
release.) Throughput was ~150 compounds/min per model with two running in parallel, so running
them on the whole 1.2M STEP 1 pool (≥ 5 days per model) was not attempted.

**The scale.** Both report LazyQSAR 3.9.2 **rank scores anchored to a fixed reference library
of drug-like molecules**: 0.25 = reference median, **0.50 = beats 90% of drug-like space**,
**0.65 = beats 99%, the models' own decision boundary for a hit**, 0.75 = beats 99.9%. Checked in
the lazyqsar source at v3.9.2 (`lazyqsar/utils/ranking.py`, `TAIL_ANCHORS` / `DECISION_RANK`).
So, unlike most models here, these cutoffs have an absolute meaning.

**Rule, signed off 2026-12-07:**

1. The `chembl` door must be **confirmed**: at least one CO-ADD or EU-OS Gram-negative column
   (10 CO-ADD columns over *E. coli*, *K. pneumoniae*, *A. baumannii*, 2 *P. aeruginosa*
   strains; 4 EU-OS columns) is a **hit, ≥ 0.65**.
2. **Every** door must pass **CO-ADD toxicity: cytotoxicity and haemolysis both < 0.50** (not
   in the top 10% of drug-like space).

**Result: Track 2.1 goes from 20,351 to 2,158** (1,613 scaffolds). Routes: `chembl` 1,339 ·
`collins` 501 · `gneprop` 294 · `chembl+collins` 24. A compound admitted by `collins` or
`gneprop` stays in when its `chembl` route is unconfirmed. **Track 2.1b goes from 625 to 197.**
The code refuses to run if a STEP 1 compound that needs these predictions has none, so loosening
a door later cannot silently drop compounds.

| Option considered (on the 19,601-compound `chembl` door) | Keeps |
|---|---|
| any CO-ADD Gram-negative column a hit | 1,538 |
| any EU-OS Gram-negative column a hit | 56 |
| **CO-ADD or EU-OS hit — chosen** | **1,578** |
| CO-ADD and EU-OS hit | 16 |
| CO-ADD or EU-OS in top 10% (≥ 0.50) | 14,664 |
| CO-ADD and EU-OS both in top 10% | 1,616 |
| CO-ADD toxicity < 0.50 (alone) | 18,337 |

**What the comparison showed.**
- CO-ADD agrees with the ChEMBL consensus at Spearman 0.36–0.38 inside the pool; EU-OS at
  0.19. EU-OS rarely calls a hit (its training screens had 14–139 actives per organism), so
  CO-ADD does most of the confirming. **Unverified:** if the curated ChEMBL models included
  CO-ADD screens deposited in ChEMBL, part of the agreement is shared training data.
- The toxicity columns are new information: Spearman with STEP 1's HepG2 model is 0.12
  (cytotoxicity) and 0.01 (haemolysis). Each removes ~7% of each door.
- **CO-ADD independently corroborates the GNEProp caveat.** Median CO-ADD Gram-negative activity
  is 0.117 for the `gneprop` door vs 0.314 for `chembl`, and CO-ADD's *E. coli tolC* minus
  wild-type is **+0.154** for `gneprop` vs −0.147 for `chembl`: the GNEProp compounds look
  efflux-dependent, as expected from a model trained on a *tolC* strain. Recorded; not acted on.
  Holding `gneprop` to the confirmation rule would nearly empty it.

**Caution:** CO-ADD and EU-OpenScreen are this paper's validation sets (scripts 05 and 06).
Selecting compounds with them is fine; using these selections to support a claim about model
performance would be circular.

### STEP 2, TRACK 2.1b — Gram-negative AND selective (not Gram-positive)

Takes the Track 2.1 output and keeps only compounds **not predicted active against
Gram-positives**: **every** Gram-positive model must score **below the library 75th
percentile**. Recipe `track21b_gramneg_selective`; the gate is `track21b_entry()`, built as
"Track 2.1 gate AND selectivity", so any later change to Track 2.1 (e.g. narrowing its
`chembl` door with EU-OS / CO-ADD) flows into 2.1b automatically. Signed off 2026-12-07 —
the user's choice of p75, over the p90 first proposed.

| Gram-positive model | Library p75 (raw score) | Removes from the 20,351 alone | Sole reason for removal |
|---|---|---|---|
| `eos18ie` *S. aureus* (Wong 2024) | 0.050 | 10,297 | 298 |
| `eos8lcw` *S. aureus* (ChEMBL) | 0.280 | 16,672 | 622 |
| `eos81zy` *E. faecium* (ChEMBL) | 0.319 | 11,245 | 117 |
| `eos5q52` *S. pneumoniae* (ChEMBL) | 0.337 | 17,536 | 1,076 |

**Result, on the narrowed Track 2.1 pool (2,158): 197 kept**, 127 Murcko scaffolds. By door:
`gneprop` 109, `collins` 70, `chembl` 18. Before the narrowing (on 20,351) it was 625 — `chembl`
440, `gneprop` 115, `collins` 70 — so the narrowing removed almost all `chembl` compounds that
looked Gram-negative-selective: CO-ADD / EU-OS rarely confirm them.

**Adding the CO-ADD / EU-OS Gram-positive counter-screens changes almost nothing** (measured,
not applied): no CO-ADD MRSA / EU-OS *S. aureus* / *E. faecalis* hit still keeps 197; none in
their top 10% keeps 188. The four MolPort models already do the work.

**Why percentiles, why all four.** Percentiles put the four models on one scale. On raw
scores, the permissive *S. pneumoniae* model (47% of the pool at its own 0.5 cut) would do
most of the removing; here no single model decides. The low p75 values mean a survivor's
predicted Gram-positive activity is no higher than an ordinary MolPort compound's, on all four
models.

**Most of the Track 2.1 pool is predicted Gram-positive-active too.** Median of each
compound's highest Gram-positive percentile: `gneprop` 0.80, `collins` 0.92, `chembl` 0.98.
The ChEMBL consensus scores track general antibacterial activity, so `chembl`-door compounds
are the least Gram-negative-specific; GNEProp's are the most.

Alternatives considered (survivors from the 20,351):

| Rule | Keeps |
|---|---|
| not in the Track 2.2 pool | 17,116 |
| no Gram-positive model at its Track 2.2 cut | 8,950 |
| every Gram-positive model below library p90 | 3,494 |
| **every Gram-positive model below library p75 — chosen** | **625** |
| every Gram-positive model below library p50 | 40 |
| margin, max Gram-negative pct − max Gram-positive pct ≥ 0.20 | 1,024 |

**Caveats.** "Selective" here means "not predicted Gram-positive active" — weaker evidence
than a positive prediction. Truly Gram-negative-only activity is unusual and typically needs a
target that only Gram-negatives have (the outer-membrane lipopolysaccharide machinery), so
expect false selectives; treat this as enrichment, not proof. Two independent Gram-positive
counter-screens are being computed for this exact pool — EU-OS `saureus` / `efaecalis` and
CO-ADD MRSA (`tmp/track21_euos_coadd/`) — and could be added to the rule.

### STEP 2, TRACK 2.2 — Gram-positive, door by door

The second track, also drawing from the STEP 1 survivors, built the same way as Track 2.1: a
union of doors, the `route` column recording which admitted each compound. Ranking inside the
pool is the existing `grampos` recipe's (no permeability gate: Gram-positives have no outer
membrane). Recipe `track22_grampos`; the gate is `track22_entry()`. **Two doors, narrowed with EU-OS / CO-ADD.**

| Door | Criterion | Admits (MolPort) | In STEP 1 pool |
|---|---|---|---|
| `collins` | `eos18ie saureus_inhibition_probability ≥ 0.3` | 10,430 | 493 |
| `chembl` | `eos8lcw` *S. aureus* `consensus_score ≥ 0.5` **required**, plus **at least 1 of** `eos81zy` *E. faecium* / `eos5q52` *S. pneumoniae* `≥ 0.5` | 60,985 | 6,996 |
| | admitted by more than one door | 2,035 | 38 |
| | **union** | **69,380** | **7,451** |

7,451 compounds, 4,817 Murcko scaffolds, median pairwise Tanimoto 0.147. Routes: `chembl`
6,958 · `collins` 455 · `chembl+collins` 38. Both doors signed off 2026-12-07.

**Overlap with Track 2.1: 3,235 of the 7,451 (43%)** are also in the Track 2.1 pool, nearly
all through the `chembl` door (3,068 of its 6,996). The two tracks together hold 24,567 distinct
compounds. Kept for now: a compound in both tracks is a broad-spectrum candidate.

**Why the `chembl` door requires *S. aureus*.** 0.5 is not equally strict per organism —
share of the STEP 1 pool at ≥ 0.5: *S. aureus* 0.96%, *E. faecium* 1.74%, *S. pneumoniae*
6.74%. A plain "2 of 3" rule (the direct analogue of Track 2.1's) would admit 12,486, but 5,490
of those on *E. faecium* plus the permissive *S. pneumoniae* model alone. Requiring
*S. aureus* anchors the door on the priority pathogen and on the strictest, best-supported
model (19 sub-models vs 9 for the other two), while still asking for a second organism.

| Rule considered | Admits | In Track 2.1 | Scaffolds |
|---|---|---|---|
| ≥ 0.5 in all 3 | 2,558 | 1,229 | 1,706 |
| ≥ 0.5 in at least 2 of 3 | 12,486 | 3,927 | 8,489 |
| ***S. aureus* ≥ 0.5 AND 1 other ≥ 0.5** — chosen | **6,996** | **3,068** | **4,512** |
| top 1% in at least 2 of 3 | 5,383 | 2,365 | 3,550 |
| top 1% in all 3 | 671 | 368 | 524 |

**Why `eos18ie` at 0.3.** `eos18ie` is Wong et al. 2024 (*Nature*, Collins lab). Facts checked against the
authors' repository `felixjwong/antibioticsai` (Nature and Europe PMC refused the full text):
the training screen has **512 actives in 39,312 compounds (1.30%)**, counted from their
`train.csv`; "active" is ≥ 80% inhibition at 50 µM (Ersilia metadata). Their README calls 0.409
"a high antibiotic prediction score" for a worked example — an anchor, **not** a stated
selection cutoff; their filtering notebook starts from a ready-made hit list, so the cutoff they
applied to their 12M-compound screen is not in the code.

Calibration is weaker than GNEProp's: the MolPort mean is **0.0368, 2.8× the 1.30% training
hit rate**, so the model over-predicts here and "× hit rate" multiples are inflated by ~2.8×.
Use the pool percentile as the honest measure:

| Cutoff | × training hit rate | Top % of STEP 1 pool | Admits | In Track 2.1 | Scaffolds | Median Tanimoto |
|---|---|---|---|---|---|---|
| 0.2 | 15× | 0.45% | 5,469 | 1,537 | 3,496 | 0.146 |
| 0.25 | 19× | 0.14% | 1,631 | 554 | 1,087 | 0.148 |
| **0.3** | **23×** | **0.04%** | **493** | **201** | **359** | **0.155** |
| 0.35 | 27× | 0.013% | 151 | 73 | 121 | 0.163 |
| 0.4 | 31× | 0.003% | 41 | 28 | 38 | 0.188 |

0.3 sizes the door like Track 2.1's single-model doors (318, 562) and keeps it diverse; above
0.35 the set narrows into series.

**STEP 1 removes almost everything this model is confident about**: 1,272 of the 1,273
MolPort compounds at ≥ 0.5, 91% of them on the antibiotic axis — its confident calls are mostly
known anti-staphylococcal chemistry. And STEP 1's toxicity axis already applies the same
paper's counter-screen: `eos42ez` is Wong et al.'s HepG2 / skeletal muscle / IMR-90 ensemble.

#### Track 2.2 narrowing with EU-OpenScreen and CO-ADD

Same scheme as Track 2.1 (see its narrowing section for the LazyQSAR scale and the
validation-set caution), **with a lower confirmation cutoff. Signed off 2026-12-07:**

1. The `chembl` door must be **confirmed**: at least one of CO-ADD MRSA (`inhib_50`,
   `mic_25`), EU-OS *S. aureus* or EU-OS *E. faecalis* is **≥ 0.50 (top 10% of drug-like
   space)**.
2. **Every** door must pass the same **CO-ADD toxicity filter** (both < 0.50).

**Why 0.50, not Track 2.1's 0.65:** these models rarely call a Gram-positive hit. Share of the
`chembl` door at ≥ 0.50 / ≥ 0.65: CO-ADD MRSA inhibition 3.2% / 0.0%, CO-ADD MRSA MIC 24.2% /
1.2%, EU-OS *S. aureus* 0.4% / 0.0%, EU-OS *E. faecalis* 1.3% / 0.0%. At 0.65 the door would
keep 41 compounds (Track 2.2 = 504, nearly all `collins`).

**Result: Track 2.2 goes from 7,451 to 1,737** (1,212 scaffolds, median Tanimoto 0.144).
Routes: `chembl` 1,274 · `collins` 453 · `chembl+collins` 10. Tox pass rates: `chembl` 85.2%,
`collins` 93.9%. No new predictions were needed: the 4,216 Track 2.2 compounds not in the
Track 2.1 pool were run on 2026-12-07 (`tmp/euos_coadd/`).

### STEP 2, TRACK 2.2b — broad-spectrum (Gram-positive AND Gram-negative)

Takes the narrowed Track 2.2 output and keeps compounds that **also** carry Gram-negative
evidence **not** from the ChEMBL consensus models. Recipe `track22b_broad`, gate
`track22b_entry()`, ranked by the `eskape` breadth recipe. Signed off 2026-12-07, chosen over a
Gram-positive-selective 2.2b (target: at least 100–200 compounds after 2.1b and 2.2b).

Gram-negative evidence is any of:
- the GNEProp door (`eos5nqn`, both endpoints ≥ 0.2);
- the Collins door (`eos4e40` or `eos3804` ≥ 0.5);
- a CO-ADD / EU-OS Gram-negative **hit**, ≥ 0.65 (the same 14 columns as Track 2.1).

**Why the ChEMBL Gram-negative models are left out:** they track general antibacterial
activity (*S. aureus* vs *E. coli* ChEMBL Spearman 0.61), so most Gram-positive compounds pass
them. They alone would admit 664 more compounds.

**Result: 250 kept**, 202 Murcko scaffolds, median Tanimoto 0.143. Gram-negative evidence:
CO-ADD / EU-OS 222, `collins` 38, `gneprop` 1 (a compound can have more than one). The `route`
column reads `<Gram-positive door(s)> | gramneg:<evidence>`. **Disjoint from Track 2.1b** by
construction. **Caution:** most of the Gram-negative evidence is CO-ADD, a validation set of
this paper, so this track leans hardest on it.

Options measured on 2026-12-07 (all within STEP 1; none needed new predictions):

| 2.2b option | Compounds | Scaffolds |
|---|---|---|
| **2.2 at 0.50 AND (gneprop or collins or CO-ADD/EU-OS Gram-neg hit) — chosen** | **250** | **202** |
| same, 2.2 at 0.65 | 63 | 53 |
| 2.2 at 0.50 AND any 2.1 door, ChEMBL included | 865 | 571 |
| 2.2 at 0.50 AND any whole-cell Gram-neg model ≥ library p90 | 713 | 518 |
| Track 2.1 narrowed AND Track 2.2 at 0.50 | 201 | 161 |
| Track 2.1 narrowed AND all 4 Gram-pos models ≥ library p75 | 325 | 269 |
| *Gram-positive-selective:* 2.2 at 0.50 AND 4 whole-cell Gram-neg models < p75 | 450 | 390 |
| *Gram-positive-selective:* same, 2.2 at 0.65 | 78 | 65 |

A literal mirror of 2.1b (all nine MolPort Gram-negative columns < p75) keeps **0**: the ChEMBL
Gram-negative models score 74–98% of Track 2.2 at p75 or above.

**Open for Track 2.2:** overlap with Track 2.1 is kept (201 of the 1,737 are also in narrowed
Track 2.1). It does not reach the final sets: 2.1b and 2.2b share no compound.

### The antibiotic-novelty filter

**Superseded by STEP 1's antibiotic axis as of 2026-12-07, and now defaults to `none`.**
Leaving `strong` on would double-filter and change the pool that was signed off. Its one
remaining use is the four structural motifs STEP 1 omits. The rest of this section describes
the filter as it stood before STEP 1.

`--novelty strong` was signed off on 2026-12-05, after the unfiltered run was shown to be
rediscovering known antibiotics (see the diagnostic table below).

Every preset excludes a compound that is flagged by `eos2xeq is_sim_known_ab`, has **any**
AntibioticDB antibiotic within Tanimoto 0.5 (`eos6ojg`), or carries a β-lactam, fluoroquinolone,
nitrofuran or carbapenem motif. The presets differ only in the last two criteria:

| preset | `eos11sm abx_score` | AntibioticDB at Tc 0.3 | library eligible |
|---|---|---|---|
| `moderate` | ≤ 0.50 | not required | 98.6% |
| `strong` | ≤ 0.25 | must be 0 | 68.6% |
| `maximum` | ≤ 0.121 (library median) | must be 0 | 40.7% |
| **`none`** (default since 2026-12-07) | — | — | 100% |

```bash
python scripts/26_molport_recipes.py --novelty strong  # also exclude the four abx motifs
python scripts/26_molport_recipes.py --no-step1 --novelty strong  # pre-STEP-1 behaviour
```

**Why these numbers.** Antibiotic-like compounds are only ~0.8% of the library but ~74% of an
unfiltered antibacterial selection — they are rare overall and concentrated at the top of the
ranking. A strong filter therefore costs very little breadth. The `strong` preset's extra 30% comes
almost entirely from the Tanimoto 0.3 neighbour rule (1,595,339 compounds on its own, against
299,163 for the `abx_score` ceiling and 38,396 for the Tc 0.5 rule). That loose-similarity rule is
the one that actually works: close-similarity rules alone leave remote analogues of known
chemotypes in place, which is exactly how the fluoroquinolone series survived.

`maximum` is available but not recommended: `eos11sm`'s absolute scale is not calibrated, so
cutting at the library median discards half the library on an uncalibrated score.

**The filter runs over the whole library, after scoring and before the top-`pool_size` cut.** Two
consequences worth knowing. Scores are percentile ranks computed over the *full* library and are
never recomputed, so filtering changes only who is eligible, never anyone's score. And the pool is
the best 10,000 *novel* compounds rather than the survivors of a pool already dominated by known
antibiotics — filtering the pool instead would have thrown away ~74% of it and picked from the
remainder. The preset and the exclusion count are recorded in `novelty_preset` and
`novelty_excluded_library` in the summary.

The antibiotic-resemblance models (`eos11sm`, `eos2xeq`, `eos6ojg`, `eos19mt` — 57 columns) and the
counter-screens (`eos42ez`, `eos7ye0` — 20 columns) are **also** carried into the output as columns,
so the filter's effect stays auditable in the deliverable. The counter-screens filter nothing.

**Catalogue IDs are verified, not assumed.** Two libraries are in play. The catalogue file
(`smiles_ids.csv`) follows the **raw** library, which is uniform: 532 chunks of 10,000 plus a last
of 2,863, i.e. 5,322,863 compounds exactly. The models consumed the **standardized** library, which
is *not* uniform — standardization dropped molecules from a handful of chunks (12, 34, 158, 197,
217 and others: 8 compounds in the first 217 chunks). For a chunk where the two counts agree,
standardized row *i* is raw row *i* and the catalogue entry sits at `chunk * 10000 + i`. Where they
disagree, every row after the first drop shifts by an unknown amount, and the molecules cannot be
re-matched because standardization also rewrites structures (salt stripping, tautomers) — so a raw
SMILES need not canonicalise back to its standardized form. Those compounds get a **blank**
`molport_id` rather than a guessed one, and the count lands in `n_without_molport_id` in the summary.

The mapping is then checked rather than trusted: a sample of rows is scored at the true offset and
at a deliberately shifted one. An absolute floor would be useless here, because agreement at the
true offset is only 80–98% (standardization again) and varies with chunk. The shifted control is
what makes the test sharp — measured **98.2% true vs 0.0% at a +7-row control**. Below
`CATALOGUE_MATCH_MIN` or within `CATALOGUE_CONTROL_RATIO` of the control, the script writes nothing.

**Diversity pick:** the best-ranked compound of each distinct Bemis-Murcko scaffold, taken in rank
order from a pool of `--pool-size` (default 10,000). Acyclic compounds each count as their own
scaffold rather than collapsing into one group.

**Antibiotic-likeness diagnostic.** The summary carries three columns for the selection next to the
same figure for the whole library, so "is this recipe just rediscovering known antibiotics?" is
answerable from the table rather than by eye. `eos11sm abx_score`, `eos6ojg num_sim_0_5_all` (count
of AntibioticDB antibiotics within Tanimoto 0.5) and `eos2xeq is_sim_known_ab`. These are the
**reporting** columns; the filter that acts on them is the novelty preset above.

A fourth measure, `selection_median_tanimoto`, is the median pairwise Tanimoto (Morgan r2/2048)
*within* each selection — a direct test of "is this one chemical series?", which the scaffold count
cannot answer. Above `ONE_SERIES_TANIMOTO` (0.40) the script prints a warning; it still filters
nothing.

#### Why the filter exists: the unfiltered run

This is what `--novelty none` produces on the full library (all 533 chunks, 5,322,799 compounds).
Library median `abx_score` is 0.121; library median AntibioticDB neighbours and `is_sim_known_ab`
are both 0. **This is no longer the default output** — it is kept here as the evidence behind the
filter, and is reproducible with `--novelty none`.

| recipe | abx_score (sel. / lib.) | AntibioticDB neighbours | similar_to_known_ab | fluoroquinolone motif | median pairwise Tanimoto |
|---|---|---|---|---|---|
| gramneg | **0.75** / 0.12 | **4** / 0 | **74/100** | **72/100** | 0.32 |
| eskape | **0.74** / 0.12 | **4** / 0 | **74/100** | **69/100** | 0.27 |
| mtb | 0.14 / 0.12 | 0 / 0 | 6/100 | 0/100 | 0.17 |
| malaria | 0.17 / 0.12 | 0 / 0 | 3/100 | 0/100 | 0.11 |

The two antibacterial recipes are recovering known antibiotics: in both, **about three quarters of
the 100 selected compounds carry a fluoroquinolone motif** and are flagged as similar to a known
antibiotic, against a library baseline of essentially zero. The top `gramneg` compounds are
N-acylpiperazinyl fluoroquinolones (norfloxacin/ciprofloxacin analogues) with consecutive MolPort
catalogue IDs, i.e. one vendor series, despite sitting on *distinct* Murcko scaffolds. So a
distinct Murcko scaffold does **not** mean a distinct chemotype, and the scaffold pick alone will
not deliver novelty — note that the median pairwise Tanimoto (0.32, 0.27) stays below the
`ONE_SERIES_TANIMOTO` warning line and therefore does *not* catch this on its own.
`mtb` and `malaria` sit at library baseline on every antibiotic measure.

Two liability counts worth reading alongside the above, also out of 100 selected: Brenk alerts
(gramneg 39, eskape 63, **mtb 99**, malaria 64) and PAINS (gramneg 1, eskape 7, mtb 13, malaria 19).
The `mtb` selection being 99/100 Brenk-flagged is the clearest single argument for open decision 3.

This is unsurprising rather than wrong: `eos5nqn` and the ChEMBL *E. coli*/ESKAPE models were
trained largely on known antibacterials, so ranking on them recovers that chemistry. It is the
finding that produced the novelty filter.

#### The filtered run (`--novelty strong`, current default)

The same four recipes, same scores, same pool size, with the filter on. Out of 100 selected
compounds each:

| recipe | abx_score (sel. / lib.) | sim. to known AB | any antibiotic motif | AntibioticDB nbrs (Tc 0.5 / 0.3) | median pairwise Tanimoto | top score |
|---|---|---|---|---|---|---|
| gramneg | 0.10 / 0.12 | 0 | 0 | 0 / 0 | 0.14 | 0.948 |
| mtb | 0.11 / 0.12 | 0 | 0 | 0 / 0 | 0.16 | 0.859 |
| eskape | 0.12 / 0.12 | 0 | 0 | 0 / 0 | 0.14 | 1.000 |
| malaria | 0.15 / 0.12 | 0 | 0 | 0 / 0 | 0.12 | 1.000 |

Every selection now sits **at or below** the library baseline on `abx_score`, where `gramneg` and
`eskape` were at 0.75 before. The fluoroquinolone series is gone. Two further effects worth noting,
neither of them a goal of the filter:

- **Scaffold diversity rose**: the `gramneg` pool went from 5,200 to 6,086 distinct Murcko
  scaffolds and `eskape` from 5,431 to 6,543, because the filter removes a dense cluster of
  near-identical chemotypes. Median pairwise Tanimoto within a selection roughly halved
  (gramneg 0.32 → 0.14, eskape 0.27 → 0.14), so the earlier one-series problem is resolved.
- **Top scores barely moved** for `eskape` and `malaria` (both still 1.000); `gramneg`'s best fell
  from 0.980 to 0.948. The filter costs very little ranked activity signal.

Brenk and PAINS counts are essentially unchanged (gramneg 27/6, mtb **95**/13, eskape 47/14,
malaria 53/14 out of 100). The novelty filter does not address structural liabilities — `mtb` is
still almost entirely Brenk-flagged, which remains open decision 3.

### Settled decisions
- **Antibiotic-likeness** (2026-12-05): `--novelty strong`, applied library-wide by default. See
  the novelty-filter section above for the exact criteria and the evidence.
- **Malaria** (2026-12-05): dropped from the recipe set at the user's request; the work refocused
  on antibacterial recipes. `eos4an7` remains staged, so it can be restored as a config change.
- **`eskape`** (2026-12-05): `eos81zy` (*E. faecium*) added, the *E. coli* endpoints kept by
  request. Read it as ESKAPE+*E. coli* rather than ESKAPE proper.

### Decisions taken unattended on 2026-12-05 — REVIEW THESE FIRST
Put to the user before the session went unattended, and not answered. All three are reversible.
1. **Liabilities are scored down, not filtered** (weight 0.5): cytotoxicity, assay interference,
   chelator fragments, NTD alerts, PAINS/Brenk. Nothing is dropped on a threshold, which keeps the
   sign-off rule intact — but see open decision 2, which this does not resolve.
2. **`orthogonal` aggregates across organisms with `max`**, not `mean`: strong agreed evidence for
   at least one organism rather than agreement everywhere.
3. **Block weights 1.0 activity / 0.5 everything else.** Defensible but arbitrary; a single
   `WEIGHTS` constant in `tools/build_molport_recipe_blocks.py`.

### Open decisions (none are hardcoded)
These are recorded here rather than chosen in code, per the sign-off rule in `CLAUDE.md`.
1. **Gates.** Whether permeability/efflux endpoints should *filter* (drop below a percentile) rather
   than contribute to the rank, as they do now.
2. **Counter-screens.** Cytotoxicity and frequent-hitter cutoffs: drop, or down-weight. The `mtb`
   selection was 95/100 Brenk-flagged under scoring alone, so this is the live one.
3. **Diversity.** Whether to replace the Murcko pick with fingerprint clustering (Butina/MaxMin on
   Morgan r2/2048). Less pressing than it was: the novelty filter roughly halved within-selection
   similarity on its own.
4. **`eos7ike`** at 78% coverage: keep excluded, or include with gaps.
5. **Run `eos6m2k` and `eos3dys` on MolPort.** Both are in the manuscript's own panel and neither
   was precalculated on this library. `eos6m2k` (~30 gut commensals) would turn `narrow_selective`
   into a real *spares-the-microbiome* story; `eos3dys` (CoADD, 5 organisms) would roughly double
   the organisms eligible for `orthogonal` scoring. These are the two highest-value additions.
6. **`eos7m30`** (ADMET) replaces `eos7d58` in `config/molport_endpoints.csv` (2026-12-07); its MolPort
   predictions still have to be uploaded to `data/raw/molport/`.
7. **Publishing:** the MolPort catalogue IDs and per-model predictions are in the public eosvc bucket
   (`data/raw/molport/`, 2026-12-07); the condensed table stays in `tmp/`.

`eos0h1a` and `eos0p1a` are **not to be used** (instruction of 2026-12-05) and are absent from
`config/molport_endpoints.csv` and from `SPECS` in `tools/build_molport_endpoint_config.py`.
They remain unidentified: absent from the Hub Airtable, 404 on both GitHub and DockerHub, and not
referenced in the cluster bucket's own scripts or configs.

## 27_literature_predictions.sh
Runs the 8-compound literature shortlist of new-class anti-infectives through 37 Hub models
**live with the Ersilia CLI** (fetch from DockerHub, serve, run, delete; one image on disk at a
time). The compounds and their provenance are in `config/literature_compounds.csv` and
`docs/2026-12-05_literature_new_classes.md`; the models, each with the reason it was picked, are in
`config/literature_models.csv`.
**Shortlist** (user decision, 2026-12-05): JNJ-6640, NG1, DN1, lolamicin, LEI-800, MMV367, DMU371,
butyrolactol A. These 8 were picked from the 21 candidates that have a verified structure and no
recorded pathogen activity in ChEMBL, favouring a flagship paper and a clear new target.
**Model set** (user decision, option "b"): the matched pathogen models for each compound, plus
the 15 ChEMBL pathogen models (spectrum), CO-ADD (`eos3dys`), EU-OPENSCREEN (`eos3f8h`) and
human cytotoxicity (`eos42ez`). Known gaps: no *T. cruzi* model (DMU371) and no *C. auris* model
(butyrolactol A). `eos43d6` (Mtb) is "In maintenance" in Airtable; its result needs that caveat.
**No Isaura** for these compounds: they are new, so nothing precomputed is used for them.
**Stereo variants** (user decision, 2026-12-05): the reference library stores stereo-flattened
SMILES, and live scores moved by up to 0.11 between the stereo and flat forms. So every compound
with stereochemistry (JNJ-6640, LEI-800, MMV367, butyrolactol A) also runs as a flat copy, giving
12 rows per model. With the flat input, the live `eos42ez` scores for MMV367 and butyrolactol A
matched the stored Isaura values to about 10 decimal places.

**Compound sets** (`RUN`, from `config/literature_runs.csv`): `shortlist8` is the 8 above;
`gradient` (user decision, 2026-12-05) adds same-era controls in three tiers. **seen** (4):
ChEMBL pathogen actives CMX410, acidomycin, MMV006833, MED6-189. **established_class** (2):
ACX-801 (ibezapolstat chemotype), EDI048 (KDU731 chemotype). **new_class** (19): every verified
new-class compound. **ambiguous** (1): NQNO, in ChEMBL but with no antibacterial data. T111 is
left out because it has no public structure. Outputs go to `output/27_literature_predictions/<run>/`.
**Circularity** is recorded in `config/literature_circular.csv`: (compound, model) pairs where
the model, or its training data, was used to discover or design the compound. These are NG1 and
DN1 (Krishnan et al. *Cell* 2025: eos69jj, eos18ie, eos42ez) and compounds 1 and 2 (Wong et al.
*Nature* 2024: eos18ie, eos42ez). Enterololin was checked and is not circular: it came from a
wet-lab screen.

## 28_literature_percentiles.py
Places each live score from step 27 in the reference-library distribution of the same model
column. Those predictions are staged from Isaura with
`00_download_data.py --isaura-models config/literature_models.csv`.
**Percentile** is a mid-rank, (n_below + 0.5·n_equal) / n_ref. It describes position only:
**no activity threshold is applied**, and where to draw an "explained by the Hub" line is still
to be decided with the user. Two checks ride along. The live run's Docker Hub major version
must match the Isaura file's version (`version_match`); a mismatch is reported, not fixed.
Only rows with `rank_on = yes` (the flat form) are a like-for-like position. Shortlist compounds already in the reference library (MMV367, butyrolactol A, matched on the
InChIKey connectivity block) get their stored Isaura score next to the live one, as a
reproducibility check.

## 30_terrain_models_fetch.sh
Fetches, with `ersilia fetch`, the 136 models behind the terrains figure (`config/terrain_models.csv`,
list from the user 2026-12-05) and keeps them installed: nothing is served, run or deleted.
**Skip rule (user decision 2026-12-05):** a model that is already installed is skipped, whatever its
version. `_versions.tsv` records DockerHub's latest release next to the local card's Release.
Only a different major version is flagged (`local_major_differs`), because the card can lag behind the
image. A model whose DockerHub `latest` has no vX.Y.Z tag is not fetched (`no_release`). The script
stops before a fetch when the Docker root has less than `MIN_FREE_GB` (default 100) free.

## 31_terrain_isaura_reflib.py
Downloads Isaura reference-library predictions for the same models, at the **major version of
DockerHub's latest release** (user decision 2026-12-05). No fallback to an older version: models that
Isaura doesn't have yet are reported as `not_in_isaura`. A local `{id}_{vMajor}.csv` with one row per
reference-library compound (1,355,109) is skipped. A shorter file is reported and left alone unless
`--retry-incomplete` is given. "Complete" is a row count only; empty values inside rows are not checked.
Per-model results go to `output/31_terrain_isaura/_status.tsv`.
Run per compound set: `python scripts/28_literature_percentiles.py <run>`, writing to
`output/28_literature_percentiles/<run>/`, with `tier` and `circular` columns.

## 32_terrain_new_compounds.py
Terrain maps for compounds that are not in the reference library. Runs every model behind the atlas locally with
the Ersilia CLI, places each output in the library distribution as step 21 does, and draws the maps with step 22
(percentile mode, fixed library scale). Usage: `python scripts/32_terrain_new_compounds.py --input <csv> --run <name>`,
where the CSV has `compound_id, name, smiles`; outputs go to `output/32_terrain_new_compounds/<run>/` (maps in `maps/png/`).
Three stages (`--stage check|run|map`, all by default):
**check:** required models = the models of the tile columns in step 20's `20_tile_members.csv` plus the four
Chemical space models (123 on 2026-12-08). Missing models are fetched with step 30. **If any is still missing, the
step stops (user decision 2026-12-08).** The installed release is read from the image's build date (the DockerHub
`YYYY-MM-DD` tag that shares a release tag's digest), because the local image has no release record. **A major
version that differs from step 18's cache is flagged in `_models.tsv` and the model is used (user decision
2026-12-08);** on 2026-12-08 this is `eos7ye0` (v3 installed, v2 in the cache).
A local image older than every DockerHub tag (13 models on 2026-12-08: built 2026-11-18, rebuilt and re-pushed
2026-12-06) gets only its major, and only when all DockerHub releases share it; it is flagged `older_build` (used).
**run:** each model is served once, runs the compounds it has not scored yet in chunks of `--chunk-size`
(default 1,000; one `ersilia run` per chunk, all under the one serve), and is closed; models are never deleted.
Each checked chunk is appended to `preds/<model>.csv` (`compound_id, input, outputs`) at once, so an interruption
loses at most one chunk and a re-run scores only what is missing. Timed on the full trial (1–3 compounds): serve
median 4 s, run plus close median 14 s (eos4an7 the slowest, 65 s); with few compounds the run time is mostly a
fixed cost per call, so each extra chunk adds up to about 14 s. The chunk size is not a data decision: it only sets how much a failed call loses.
**Parallel workers (2026-12-08):** `--workers N` serves and runs N models at the same time, each worker in its own
Ersilia session (`ERSILIA_SESSION=step32_w<k>`, released in Ersilia v0.1.63; named sessions are skipped by Ersilia's
orphan cleanup). Serves are started one at a time under a lock (two serves at the same moment could pick the same free
port); runs overlap. Each worker writes only its own models' files. Default 1 (the terminal's session, as before).
**A run grows (2026-12-08):** a later input with the same `--run` adds its new compounds to
`inputs/compounds.csv`; each model is then served once for just those, and the map stage redraws every compound
of the run. A compound id or SMILES already in the run must come with the same values, or the step stops.
**SMILES run as given, with no stereo flattening (user decision 2026-12-08)**, although the library stores flat
SMILES (step 27 saw scores move by up to 0.11 between the two forms). **No control molecules (user decision 2026-12-08).**
**map:** column percentile = mid-rank among the library's values (step 18 cache); tile percentile = the
compound's mean column percentile ranked among the library's tile scores (`tile_percentiles_from_values`,
same definition as step 21). Chemical space: live projections in the library's frame (`standard_frame_params`),
ranked against step 21's saved SOM cells. Missing values stay missing; a tile with no value is flat.
`32_column_check.csv` lists tile columns absent from a live output (flagged, the tile uses its other columns).
`--models ... --partial` is for trials only.
**Checked 2026-12-08:** the refactor of `library_tile_percentiles` gives identical step 21 values; for Ciprofloxacin
(library SMILES) the live values of version-matched models (`eos11sm`, `eos42ez`) equal the cache, and all
256 Chemical space values equal step 21's.
**Full trial 2026-12-08** (`trial_cipro_lolamicin`, 3 compounds, all 123 models, 44 min, no failures): all 720 tile
columns found, no flat tile. Ciprofloxacin (library SMILES) against its library values: 684 of 720 column percentiles
within 0.01; the other 36 come from 14 models (largest: `eos7m30` 0.20, `eos157v` 0.11; `eos7ye0` is the known v2/v3
difference). Tile percentiles: median difference 0, 2 of 487 tiles above 0.05, maximum 0.20.

## 33_atlas_circle_maps.py
Circle maps: a compound set on the atlas as one circle per tile on the white step 22 geography, coloured by the
set's mean value. Nothing is predicted or ranked: the input (`--input`, CSV or parquet, columns
`{model}_{vN}__{column}`) is already scaled over a larger library (user decision 2026-12-08). A circle's value is
the mean over compounds per column (missing skipped), then over the tile's columns in the table (one circle per
tile, user decision 2026-12-08). **Colour:** cool-warm (cobalt, white at 0.5, crimson) on a fixed 0–1 scale.
**Size (user decision 2026-12-08):** circle diameter proportional to the distance from 0.5 (area grows with its square, so the extremes stand out; it was area proportional until later that day), on a fixed scale (diameter
1.6 atlas cells at 0 or 1), so maps compare directly and typical tiles shrink to dots. **Columns are used only at the atlas version
of step 18's cache (user decision 2026-12-08);** `33_columns.csv` lists the rest. The geography call is shared with
step 22 (`atlas_geography.atlas_geography`; step 22's `22_geography.json` checked byte-identical after the move).
**Demo (2026-12-08):** `tools/molport_scaled_sample.py` scales every column of the condensed MolPort table
(`tmp/molport_condensed/`, 2026-12-07) to a mid-rank percentile over all 5,322,799 compounds and writes a random
10,000 (`RANDOM_SEED`) and the 4,821 step 26 recipe picks (19 recipes) to `tmp/33_demo/`. Only 74 of 579 columns
(60 tiles) are at the atlas version: the 15 ChEMBL models are v5/v6 there against v1 on the atlas. Random sample
tile means 0.494–0.508 (expected, MolPort over MolPort); recipe picks 0.28–0.79.

## 34_molport_pipeline.py
The step 26 selection tree drawn for the second half of the atlas figure (180 × 60 mm): seven blank 21.6 mm atlas maps
(countries solid, provinces dashed) joined by bands F1 to F6, and the model IDs of each step in the top-left corner. Steps
are labelled F1–F6, not a–f, so they are not confused with panel letters; dataset names keep their letters.
**Band width:** 1.3 mm per log10 of the compounds the step keeps (8.0 mm for F1 down to 2.6 mm for F6). A linear scale
cannot span 1.56 M to 109. No counts are printed. **Colour:** the atlas country of the step's models (F1 amber then
cobalt, drug-likeness and alerts then toxicity; F2 antiparasitic; F3, F5, F6 antibacterial; F4 antibiotic classes). The
model lists are a constant in `src/plots_molport_pipeline.py` that mirrors step 26.
**Dots (user decision 2026-12-08):** on each map, one dot per atlas tile holding a column the tree filters on (84
tiles), at the step 33 tile anchor. The 38 eos19mt antibiotic classes, one small tile each, share one dot at the mean
anchor of their tiles (user decision 2026-12-08), so 47 dots per map. Value: **enrichment over MolPort (user decision 2026-12-08)**, which replaced the mean percentile: a mean percentile
hid rare, strongly enriched features (after F3, β-lactam motifs are 132× and similarity to known antibiotics 108× more
common than in MolPort, but both stay under 1% of compounds). Per column, the share of the dataset in MolPort's top 10%
(`tail_share`) or, for binary filters (PAINS, Brenk, similar to known antibiotics, β-lactam motif, any AntibioticDB
neighbour, eos19mt classes), the flagged share (`flag_share`); its fold change over the same share in MolPort, as log2,
capped at 8× either way (±3; user decision 2026-12-08), maps to 0–1 with 0.5 at MolPort's level, and is averaged over the tile's pipeline
columns. **Only what the data supports (user decision 2026-12-15):** before the fold is taken, each share is moved
to the end of its 95% exact binomial (Clopper-Pearson) interval nearest MolPort's share, or to MolPort's share if
the interval includes it, so a fold the set is too small to support shrinks towards 1x; enrichment and depletion
are treated alike, and the large sets barely change (for the 217 narrow-spectrum compounds: CO-ADD PAO397
inhibition 0.60x -> 1x, EU-OS *A. baumannii* 0.14x -> 0.40x, GNEProp tolC 5.2x -> 4.5x). Chosen over six other
measures rendered side by side with `--metrics` (`METRICS` in `src/plots_molport_pipeline.py`: plain top-10% fold,
odds ratio, mean percentile with and without binary folds, share above the median, net tail shift); step 26 records
`median_share` and `bottom_share` for those. **No direction is applied (user decision 2026-12-15):** green means higher than MolPort, red lower,
whatever the step favours; turning values by each step's direction made the filters themselves read as findings. The class dot uses the share where any class fires
(the step d rule), not a mean over classes. All columns are on the atlas at the version step 26 reads, so no name
matching across versions is needed. **Size:** 0.3 mm across at 0.5, growing linearly with the log2 fold change
to 2.5 mm at 8× (user, 2026-12-15; it grew with the square from 2026-12-08, which shrank 2× to 5× enrichments,
such as the Gram-negative tiles after F5, to under 1 mm). The colour key is a straight wedge. **Colour:** crimson
(8× lower), white (MolPort), lime (8× higher).
**Mixed tiles (user, 2026-12-15):** six pipeline tiles also hold columns of another province (eos18ie, eos8lcw
and CO-ADD *S. aureus* in Gram-negative tiles; nsps, molecular weight and logP in Protozoa, Mycobacteria and
Entry and efflux tiles). A column whose province is not its tile's gets its own dot in its own province, at the
point of that province nearest to the tile, 2.3 cells inside the border and 4.4 cells clear of the other moved
dots (layout constants `SPLIT_INSET`, `SPLIT_GAP`), so 49 dots per map. The geometry cache now also stores the
province keys and raster resolution. **Drawing order (user, 2026-12-15):** on each map, the dots of the step that leads to it and of the steps that
leave it (columns those steps filter on; step 26's `steps` column, such as `e;f`; `NEXT_STEPS`) are drawn in front;
all other dots sit behind. Every dot has the same solid outline (a dashed one was tried and dropped the same day). Within each group the biggest dots go furthest back. Dots may cross a map's frame. Provinces are filled with four very light greys (stylia silver), neighbours never
the same. The colour key (80 mm, centred under the pipeline; the main row was raised to 28 mm
to make room) has a flat bottom and a height at each value equal to the dot diameter (now a straight wedge), true to scale; ticks at each doubling, labelled 8×, 4×, 2×, 1× (MolPort), 2×, 4×, 8×, and Lower and Higher at its ends. Top left: one
line per step (F1 to F6, text only) and a band-width key under it, left-aligned (stubs for 10², 10⁴, 10⁶, "compounds" beside them at mid-height). Under each band, its first three model IDs, then "+n" for the rest. All text is stylia's `FONTSIZE_SMALL` (5 pt in the print format). The atlas geometry is cached in `output/34_molport_pipeline/cache/`, keyed on step 20's layout and
tiles files, so a re-render takes seconds instead of a minute.

## 36_eosquality_examples.py
Extended Data Fig. 5 (`SupFigEosquality`): similarity of five compound libraries (1,000 molecules each: reference
library sample, drugs, natural products, synthetic, inert) to the training sets of eos4e40, eos3804, eos42ez and
eos7m30. a: Tanimoto similarity, raw and percentile; b: physchem similarity, raw and percentile.
**Made in eosquality, not here (user decision 2026-12-27):** the figure is eosquality's `training` figure
(`scripts/figures/score_distributions.py`, added in eosquality commit `c529de4`), drawn from eosquality's example scores
(`scripts/run_all_scores.sh` there). This step runs that script from a local eosquality clone (`../eosquality`, or
`EOSQUALITY_REPO`) and copies the PNG and PDF to `output/36_eosquality_examples/{png,pdf}/`, with the eosquality commit
in `source.json`. The scores are fetched once inside the clone (`eosvc download --path data/examples/scores`, about
40 MB); this repo downloads nothing. The figure keeps eosquality's own style (slide format, with panel letters),
not this repo's figure conventions (user decision 2026-12-27).
Not the same data as step 17: step 17 scores 10,000 library molecules against every Figure-3 model, and the
manuscript's main-text ranges (median 5-NN Tanimoto 0.16–0.38 for the library, 0.37–0.77 within training sets)
come from step 17.

## 29_literature_novelty_gradient.py
Compares Hub recognition across the `gradient` tiers. **Primary readout, fixed before the
gradient results existed:** each compound's percentile on the Ersilia ChEMBL model(s) of its own
pathogen (`config/literature_own_models.csv`, averaged when there is more than one). The
gradient run's own-pathogen mapping was written before its predictions were seen. Compounds with
no own model (IID432 and DMU371 for *T. cruzi*, EDI048 for *Cryptosporidium*) get no primary
readout. **Butyrolactol A** uses *C. albicans* as a proxy: its paper tested *C. neoformans* and
*C. auris*.
**Specificity** = own-pathogen percentile minus the mean over the other ChEMBL pathogen models,
judged against the same residual over the 1.36 M library compounds. This separates
pathogen-specific signal from compounds that score high on every model.
**Tier contrast:** a one-sided Mann-Whitney U test (seen > new_class), reported as descriptive
only: there are 4 seen compounds, and no significance threshold is applied.

## 35_molport_selection_table.py
Supplementary Information Table 2: the 494 MolPort compounds selected at the end of a branch of the step 26 tree (168 malaria, 109
broad spectrum, 217 narrow spectrum; no overlap), with the raw values of the 107 model outputs that any step filters on
and one 0/1 column per branch. Writes `output/35_molport_selection_table/supplementary_information_table_2.csv`.
**MolPort IDs:** step 26 has no ID for 25 compounds, in chunks where standardization dropped molecules and shifted the
rows. Each is recovered by structure (largest fragment, neutralized, canonical SMILES) among the catalogue rows it can
come from; exactly one must match. All 494 IDs are then checked the same way against the catalogue.
**Version labels:** the Model Hub reset 87 models to v1 (`config/model_version_reset_20261217.csv`) without changing
their outputs. Eight are in the table (74 columns); step 35 writes them as v1 even if step 26 has the earlier label.
**Repeated structures:** five pairs share a standardized SMILES under two MolPort IDs; both entries are kept.

## 37_figure4_composition.py
Puts Figure 4 together from its three vector panels: a, the endpoint atlas legend (step 23); b, the 15 compound level maps (step 24); c, the MolPort pipeline (step 34). The panels stay vector (the level maps' colour field and contours are raster inside, at 600 dpi). Writes `pdf/Figure4.pdf`, an identical `pdf/Figure4.ai` and a 600 dpi `png/Figure4.png`.
**Letters:** bold lowercase Arial at 8 pt (Nature style), in a 4 mm band above each row so none sits on a map; the page is 180 × 158 mm (user decision 2026-12-27). This is the one figure lettered in code rather than in Illustrator. **Dependency:** PyMuPDF (AGPL licence; user choice 2026-12-27). Run it after steps 23, 24 and 34.

## x01_chembl_data_curation.py
Reproduces the ChEMBL data-curation story (upstream step 27 of `chembl-antimicrobial-tasks`) as 15
individual panels, rebuilt **entirely from the staged summary CSVs** in `data/raw/chembl_curation/`
— no molecule-level data needed. Outputs to `output/x01_chembl_data_curation/`.
**Snapshot:** ChEMBL `chembl_36` (read from `general/27_chembl_space.json`).
**Caveat:** the staged summaries' numeric `discard_step` codes do not match the upstream
`STEP_LABELS` constant, so the curation-outcome figures key on the `discard_reason` **text**, not the
step number (otherwise the largest bucket, `≤5 molecules`, is mislabelled and dropped).
**Not reproduced (by design):** chemical-space overlap heatmaps, binarisation agreement, embeddings,
and molecule-level panels — their values are not written to the summary CSVs.

## x02_pathogen_model_summary_table.py
Supplementary table: one row per retained ChEMBL/PubChem sub-model of the 15 pathogen models (193 rows): training
compounds before and after added negatives, actives, ratios, cross-validation AUROC (random and scaffold split), and the
public output column of each sub-model, mapped through the model's `reports.csv` (stage 4 of step 00). Reads only
staged files; writes `output/x02_pathogen_model_summary_table/pathogen_model_summary_table.csv` and an
identical copy named as in the paper, `supplementary_information_table_1.csv`.

## x03_lazyqsar_benchmark.py
Supplementary figure on LazyQSAR, in three panels. **a:** the method scheme in the look of the Ersilia Model Hub
infographic: light grey tiles, one stylia npg colour per step with a numbered square and an underlined title, italic
names on thin tree lines, and the flow (training data, Fit, Packed model, Predict, compound library) drawn as coloured
pipes ending in a funnel of selected compounds. Its content (fit: describe, select, learn, combine; predict: score) and
the RDKit molecule drawing come from `make_figure.py` in `dante:/aloy/home/acomajuncosa/Ersilia/lazy-qsar/figure/`;
it was restyled on 2026-12-07/09 and the original drawing was dropped. **b, c:** LazyQSAR v3.9.0 on 13 TDC benchmarks
(AUROC, AUPR) against the best Polaris leaderboard score of each benchmark's official metric. Reads
`data/raw/lazyqsar_benchmark/all_results.csv` and `polaris_reference.csv` (both staged by step 00); writes
`Figure_SX.svg`, `.pdf` and `.png` to `output/x03_lazyqsar_benchmark/`.
**Colours:** each step in a has its own npg colour (data lime, describe turquoise, select amber, learn cobalt, combine
orchid, model tangerine, score crimson). b and c use the npg colours a does not (RF silver, LazyQSAR fast periwinkle,
slow fuchsia), softened to 70% colour so the bars sit back from the scheme.
**Layout:** the scheme and the matplotlib panels are both 180 mm wide; they are stacked as SVG and converted with
`rsvg-convert` (conda-forge `librsvg`), so the PDF stays vector. The scheme is scaled so its content spans the plot
frames of b and c (10.3–178.2 mm); b+c are as tall as a (61.8 mm), and the figure is 180 × 130.6 mm. It needs
`Arial.ttf` and `Arial Bold.ttf` in `~/.fonts` or `~/.local/share/fonts` (not in the repo). Panel letters and the
combined layout depart from `docs/figure_conventions.md` on purpose.
**Version:** `LAZYQSAR_VERSION` in `src/default.py` sets the results folder step 00 downloads
(`ersilia-ml-benchmark/output/lazyqsar/{version}/` in `eosvc-public`). It is `v3.9.0`, the run on
the Polaris data (`data_source = polaris`), published on 2026-12-07; it replaced `v3.4.2` on the same day. The
`v3.9.0-eosbench` run (same benchmarks, `data_source = eosbench`) is not used. The Polaris reference lines are unchanged:
the pinned `defaults.py` best scores equal the rank-1 scores of v3.9.0's `leaderboard_reference.csv`.


## x06_representation_neighbours.py
For a fixed sample of reference-library compounds, finds each Representation model's nearest neighbours over the full
library (1,355,109 compounds), streaming the precalculations from Isaura without writing them to disk. Feeds x07.
**Sample:** 10,000 query compounds (`X06_N_QUERIES`), drawn once with `RANDOM_SEED` (42) and shared by every model; the
query itself is never its own neighbour.
**Depth:** the top 10,000 neighbours are stored per query (`X06_K_NEIGHBOURS`), so x07 can compare models at 10, 100,
1,000 and 10,000 without rerunning x06.
**Distance:** set per model in `config/representation_metrics.csv`: Tanimoto for fingerprints and counts, cosine for
learned embeddings, and Euclidean distance on z-scored values (`euclidean_z`) for descriptors on mixed scales. The
z-scaling is fitted on the query sample. For count and float fingerprints (e.g. eos24ci, eos5guo, eos7jur) Tanimoto is
the continuous form q·x / (|q|² + |x|² − q·x), equal to the usual Tanimoto on bits. Reviewed on 2026-12-11 (user
decision): Tanimoto kept for these, cosine kept for the wide-range embeddings (eos4ex3, eos6tg8, eos80k1, eos817d),
and z-scaling kept for eos8a4x, although one of its RDKit columns reaches 1.9e11: an extreme query value shrinks that
column, and library compounds with extreme values end up far from every query.
**Missing values:** a library compound with any non-finite output is never a neighbour; a query with one gets an empty
list. Both are counted in the model's QC file, not dropped.
**Known gap:** eos59rr fails because Isaura stores its columns with mixed types; left for later.

## x07_representation_overlap.py
Compares Representation models by how many of each query's nearest neighbours (from x06) they share, and draws the
supplementary figure. **a:** pairwise heatmap of the average shared neighbours; **b:** each model's spread of a's
values; **c:** per-query shared neighbours between the binary Morgan fingerprint (eos4wt0) and every other model;
**d:** t-SNE map of the models.
**Models:** Representation > Featurization only (`SUBTASKS`; 47 models). The 7 Projection models stay in the cached
pair table but are left out of the figure.
**Depth:** the figure uses the top 1,000 neighbours (`FIG_K`; user decision 2026-12-11, was 10,000). The exploratory
per-k panels (`X07_K_LEVELS`) are drawn only with `--exploratory`.
**Row order of a and b:** average-linkage clustering on -log10(shared fraction) with optimal leaf ordering, then
ladderised (smaller branch first) so the outliers sit at the top.
**Map:** t-SNE on the same distance, perplexity 10 (`TSNE_PERPLEXITY`), seed 42; chosen on 2026-12-11 over MDS and
other methods and seeds. The four Biology signal levels are merged into one colour in the figure only; the config keeps
them. Shaded regions (3D, physicochemistry, Chemical Checker) and the ID call-outs were chosen by the user.
## x04_endpoint_analysis.py
Supplementary endpoint-analysis figure (work in progress). Panel a spans the full width in the top half; on its left is the Figure 1 b subtask waffle, drawn by the same class (`TaskSubtaskWafflePlot`) at the same size from step 01's `subtask_counts.csv`, with its legend shifted left to line up with the grid (x04 only). Just right of the waffle, a column as tall as the grid shows 2 Activity prediction, 2 Property prediction and 2 Projection squares (the subtasks step 18 covers), evenly spaced, with a vertical ellipsis between groups for the models not drawn. Each column square is linked by a thin line to an outlined waffle square of the same subtask (the first two of each in fill order), to show the models come from the waffle. The rest of panel a is blank for now. Panel a ends where its content ends; below it, panels b–i form a 2 x 4 grid of equal cells. **b:** models with 1, 2–10 and more than 10 endpoints (bins chosen by the user); **c:** endpoints by declared type (run_columns `integer` / `float`); both stacked by subtask (Activity prediction, Property prediction, Projection) over step 18's endpoints marked `use` (2,159 endpoints of 136 models). **d:** endpoints by share of unique values among the compounds they score (>99, 90–99, 1–90, <1%); **e:** endpoints by share of empty values over the 1,355,109-compound library (none, or some: 0 and >0%); both stacked by subtask, bins chosen by the user. **f:** distribution of Spearman over all 2.29M endpoint pairs of step 19, split into pairs within one model (purple line) and across models (pale fill), each as a share of its own pairs, shown from −0.5 to 1 (user choice), cached in `x04_correlation_histogram.csv`. **g:** Spearman against Pearson for every pair, 2D histogram (80 x 80 bins, log colour), cached in `x04_spearman_pearson_2d.csv`; the two rank-correlate at 0.96 (shown as ρ on the panel). The small panels are 60% of the height they could fill, and the saved figure is cropped under the last row (210 × 114.2 mm); the frames of b and f start at the waffle's left edge, and every letter sits as far left of its frame as "a" does of the waffle. **h:** distribution of the top-1k hit overlap, split into same-model and different-model pairs (each as a share of its pairs, log scale), with a dashed line labelled "Chance" at the overlap expected by chance (1,000 / 1,355,109 ≈ 0.0007), (step 19's share of one endpoint's top-1,000 compounds also in the other's top 1,000) over the same pairs, x from 0 to 1 and counts on a log scale; cached in `x04_overlap_histogram.csv`. **i:** Spearman against top-1k hit overlap for every pair, as a 2D histogram (log colour scale) on a split y axis: overlap 0–0.1 takes the lower half, 0.1–0.5 and 0.5–1 a quarter each (user choice), with finer bins below 0.1; cached in `x04_spearman_overlap_2d.csv`. Over all pairs the two measures rank-correlate at 0.42 (shown as ρ on the panel). Panels f–i have a light grid under the data, as b–e. **Atlas:** at panel a's right edge, step 22's atlas coloured as on its base map in Figure 4 (each province's category colour from step 20's layout, faded with `plots_atlas_terrain.pale`), country borders black and province borders grey, a square as tall as the embedding rows; four country names (Antibacterial, ADMET, Antiparasitic, Chemical space) in plain 6 pt Arial (as the rest of panel a), at the centre of each country (they may cross into neighbours); no markers or caption for now. Between the two curves and the atlas, an abstract, roughly square hexagon map (one grey hexagon per endpoint; the edge between neighbours is purple by an illustrative hit overlap, darkest for the marked pairs and drawn on top) where each marked pair sits on two neighbouring outlined hexagons, with a small arrow right above each icon pointing at its partner, and with "Endpoints whose top hits overlap end up close together" under it (the atlas places tiles by top-10,000 hit overlap, not by correlation); a curved arrow leads from the Hit overlap plot onto the hexagons and a straight one from the map to the atlas. The atlas has no caption. Requires step 01. **Size:** A4 width × half A4 height (210 × 148.5 mm). Panel letters are lowercase bold Arial; like x03, it is a composite figure with letters, a departure from `docs/figure_conventions.md`. **Correlations:** right of the embedding rows, a half matrix turned 45° and attached to the rows, from a pale purple tint (0) to purple (1). Its values are illustrative (the rows are placeholders): 15% of pairs high (0.7–1), the rest low (0–0.12), seeded; four endpoints are marked with symbols just right of their strips (A2-ep1 star, Pj2-ep1 circle, A1-ep2 plus, P1-ep3 cross; chosen for looks), and their two pairs (star–circle, plus–cross) get the deepest values; both pairs' cells are outlined in black, labelled * (star–circle) and ** (plus–cross), and reached by thin dashed diagonal guide lines from their two rows. The same symbol pairs sit side by side on the hexagon map and on the atlas. Right of it, two small placeholder curves titled "Correlation" and "Hit overlap" (no axes but the baseline); two dashed lines on each, labelled * and **, mark where the two pairs fall (illustrative positions). Requires step 18.

## x05_endpoint_analysis.py
Supplementary figure (A4 width, about 182 × 151 mm): how molecular weight and logP relate to the ChEMBL antimicrobial models' scores (a, b) and to every Model Hub annotation model (c, d). Reads step 18's endpoint cache and step 19's `endpoint_pairs_slim.csv.gz`, writes three small summaries (`x05_property_bins.csv`, `x05_library_histograms.csv`, `x05_model_correlations.csv`) once and draws only from them; `--refresh` recomputes them. MW is eos3b5e `mol_weight`; logP is eos7m30 `logp` (RDKit Crippen).
**a, b:** one panel per ChEMBL pathogen model (2 × 8, alphabetical), plus the reference-library distribution in the top-right slot. Per score bin, median (dot, area by compounds on a log scale, 10³–10⁶) and 5th–95th percentile (line); ρ is the Spearman of score and property over all 1,355,109 compounds. **Score bins:** the LazyQSAR rank markers 0.25, 0.5, 0.65 (decision cutoff, beats 99% of the 50K reference) and 0.75 (user choice, scheme B). The 12 models with a consensus score use it; the three without (*Campylobacter*, *H. pylori*, *N. gonorrhoeae*) use their only column, `chembl_dose_response_0` (asterisk).
**c, d:** each model's strongest Spearman with MW (c) or logP (d), the column with the largest |ρ|, sign kept (the signed maximum hid strong negative models); dark grey line = mean over its columns; bars coloured by subtask, sorted; dashed grey lines at |ρ| = 0.5 (user choice); circles mark the ChEMBL models. **Models (user decisions):** projection models left out; the ChEMBL models count as single-column (consensus only, as in a, b); the owner of the panel's reference column is left out (c: eos3b5e; d: eos7m30) and the other reference owner is kept with that column only (c: eos7m30 as logP; d: eos3b5e as MW), so no bar is an artificial ρ = 1 self-match. 128 models in each panel. Labelled bars are set in `HIGHLIGHTS`.

## x08_reference_tsne_grid.py
Extended Data Fig. 3: the eos1klk t-SNE map of the reference library repeated in a 2 x 4 grid (`X08_GRID`; 2 x 5 until synthetic accessibility and hERG were dropped, user decision 2026-12-15), in the style of step 13's projection grids (no frame or axes). Only t-SNE is drawn (`X08_METHODS`; user decision 2026-12-15). Square panels, 2.5 mm apart horizontally (reduced from 10 mm, then 5 mm, on 2026-12-15 to make the figure more compact), with a 6.5 mm band above each row for its two-line titles (model id, then what is shown; user decision 2026-12-15); page laid out by hand at 180 mm wide.
**Background:** 25,000 compounds (`X08_N_COMPOUNDS`; user decision 2026-12-15) drawn at random with `RANDOM_SEED` (42) from the 1,355,109-compound library (`projection_sample.csv`; `--refresh` redraws it and the highlights), in silver. Dot size follows local density (Gaussian KDE on the 2D coordinates, Scott's bandwidth; 0.3 to 2.5 pt², bigger where denser).
**Highlights (`X08_HIGHLIGHTS`):** every panel shows a subset of the **full library** on top of the background, at a fixed 4 pt² (`HIGHLIGHT_SIZE`; step 13 uses 2.5). Subsets of the six density panels are coloured by their own relative density exactly as step 13 draws its top compounds (`density_scatter`, densest on top), with a small vertical "Relative density" key where the first two columns of both rows meet (user decisions 2026-12-15). **Top row:** the top 1,000 library compounds (highest values) by eos3b5e MW (`mol_weight`), eos7m30 LogP (`logp`) and eos11sm antibiotic-likeness (`abx_score`), then three eos19mt antibiotic class groups (`X08_CLASS_GROUPS`), each in its own house hue (sulfonamides green, β-lactams orange, macrolactones gold; `X08_CLASS_HUES`) shaded by the group's own relative density, light tint to darkened hue (darker = denser), each labelled in the panel with a curved line to its densest point (`X08_CLASS_LABEL_XY`): groups that make up dense areas of the eos11sm top 1,000 (user decision 2026-12-15). **Bottom row:** the top 1,000 by eos42ez `cytotoxicity_hepg2`, eos7ye0 `promiscuous` (frequent hitter) and eos7m30 QED (`qed`), then a plain map with six example compounds marked with black dots and named (`X08_EXAMPLES`): Linezolid (QED 0.89, 95.7th percentile, inside the dense QED area), Sulfamethoxazole (in the eos11sm top 1,000, inside the sulfonamide area), Imipenem (eos19mt β-lactam, at the densest point of that group, a penicillin and carbapenem cluster), Brefeldin A (eos19mt macrolactone, near that group's densest point; chosen over 6-deoxyerythronolide B and Latrunculin B), Bosutinib (in the eos42ez top 1,000, at the densest HepG2 cytotoxicity point, a kinase inhibitor cluster) and Thiram (eos7ye0 promiscuous 1.000, in the drawn top 1,000, a textbook reactive nuisance compound, though outside the densest frequent-hitter area; chosen over Sotrastaurin, which sits in that area but is a selective PKC inhibitor), matched to DrugBank by InChIKey connectivity (panel order revised 2026-12-15). The same map outlines, with a faint fill, where the eos42ez top 1,000 (crimson, "Cyt."), the eos7m30 QED top 1,000 (turquoise, "QED"), the sulfonamides (green, "Sulf."), the β-lactams (orange, "β-Lact.") and the macrolactones (gold, "Macrol.") are densest: the contour at 35% of each subset's peak Gaussian KDE density (`X08_OUTLINE_LEVEL`, `X08_OUTLINES`; the β-lactam KDE uses 1.5 × Scott's bandwidth so its two dense spots form one region; user decision 2026-12-15 after previews at 10, 25 and 50%). **Class groups:** every library compound flagged `b_lactams_all` (733) and `ansamycins_rifamycins_macrolides` (582; the same compounds as `polyketides_type_1`), labelled "Macrolactones": the library stops at 700 Da, so it holds no clinical macrolide antibiotic (erythromycin, azithromycin, clarithromycin, rifamycins); 571 of the 582 have a macrocyclic lactone (12+ atom ring), 5 more a lactone and a lactam, 74 a desosamine-like sugar (user decision 2026-12-15); quinolones were dropped (user decision 2026-12-15); sulfonamides are too many to draw (76,518), so 1,000 are drawn at random (`RANDOM_SEED`). No compound is in two groups. **Ties:** a top-N keeps every compound above the N-th score and fills the remaining places at random (`RANDOM_SEED`) from the tie at that score (`n_tied` in `highlights.csv`). eos7ye0 reports 3 decimals and 2,705 library compounds score 1.000, so its 1,000 are a random draw from those 2,705; eos3b5e has 3 compounds tied at the 1,000th MW; the other panels have no tie at the boundary.
**Coordinates:** precalculated `tsne_x` / `tsne_y` of eos1klk, Isaura version v3 (`X08_MODEL`, `X08_VERSION`); no projection is refitted. Window [-1.1, 1.1] on both axes (narrowed from [-1.15, 1.15] on 2026-12-15 to make the maps bigger; step 13 uses [-1, 1], which would hide sampled t-SNE points; the sample and every highlighted compound lie within ±1.085).

## x09_atlas_layout_audit.py
Read-only audit of the step 20 atlas layout: which columns shared a tile and how strongly they agreed, pure copies
within a model, every factor behind a tile's size, neighbour affinity against two shuffle nulls (all tiles, and tiles
within their province), decay of affinity with distance, robustness to ±5% noise and to |Spearman| as the affinity,
agreement across province borders, and columns whose top partners sit in another province.
**Use:** it produced the pure-copies list signed off on 2026-12-15 (`config/atlas_dropped_copies.csv`) and the numbers in
`docs/2026-12-15_atlas_layout_audit.md`. On the current layout: neighbouring tiles agree at 0.32 (0.13 for all pairs,
0.24 shuffled within provinces); 425 columns agree more with another province than with their own, mostly biology
against chemistry (helminth whole-organism assays pick cytotoxic compounds), not curation errors. The misplacement
list (`x09_misplaced.csv`) is for a person to read; nothing is moved automatically.
**Run:** `python x09_atlas_layout_audit.py --out-name <name>` (about 40 minutes; reruns the layout several times).

# ChEMBL antimicrobial models v1: pipeline update (5–7 December 2026)

What changed in this repository when the 15 ChEMBL antimicrobial models were re-released as v1 with a new
consensus score, and the decisions taken along the way.

## Models and consensus

- The 15 models (eos21dr, eos2e3s, eos43d6, eos4an7, eos5eya, eos5q52, eos5qya, eos6wb7, eos7iak, eos81zy,
  eos8jx6, eos8lcw, eos8v1a, eos9bpi, eos9eyo) are v1 in the Airtable snapshot of 2026-12-06.
- v1 changes only `consensus_score`. It is the weighted mean of the submodels' rank scores,
  `sum(w × r) / sum(w)` with `w = AUPRC lift × log10(1 + n) × √r` (n = training compounds, r = the
  submodel's rank score), recalibrated with LazyQSAR on the reference library. The submodel columns are
  unchanged. The formula lives in `chembl-antimicrobial-models`.
- eos5qya, eos7iak and eos9eyo have a single submodel and no consensus column.

## Inputs

- **Airtable snapshot** `config/airtable_metadata_20261206.csv` replaces the 2026-11-30 one. Other version
  changes: eos26a4 v2 → v3 (atlas), minor releases of eos8bpb, eos1ltv, eos9q2i and eos4tcc.
- **Isaura reference-library predictions** of the 15 models and eos26a4 v3 are downloaded from Isaura
  (step 00).
- **eosquality artifacts** of the 15 models are v1 (eosquality 0.4.1). Same training columns, sizes and
  leave-one-out distances as before; step 17 moves only `trn_physchem_pct`, for at most 115 of 10,000
  molecules per group (max 0.0018).
- **ChEMBL model predictions** on EU-OPENSCREEN (106,290 compounds), CO-ADD (100,005) and MolPort
  (5,322,799) were computed on the AI2050 cluster. They now live only in this repo's eosvc, in
  `data/raw/chembl_predictions/{euopenscreen,coadd,molport}/{eosid}_v1.csv`, with the input SMILES in
  `inputs/`. No script downloads them (`eosvc download --path data/raw/chembl_predictions`). In MolPort, two
  ferrocene complexes have no consensus score because a submodel value is missing.

## Pipeline structure

- **Step 14 (pathogen endpoint matrix) retired** (6 Dec). Its E. coli matrix was identical to the E. coli
  endpoint map's, nothing downstream read it, and only the map is in Figure 3.
- **Steps 05–06 (cluster predictions) removed** (7 Dec). Their outputs moved to `data/raw/chembl_predictions/`.
- **Numbering now:** 00 inputs · Figure 1: 01–02 · Figure 2: 03–06 (05 EU-OPENSCREEN, 06 CO-ADD) ·
  Figure 3: 07–17 · Figure 4: 18–22 · Supplementary: x01–x03. The steps of the companion repos keep their
  own numbers.

## Figures and results

- **Step 05, exclusive-hit model rank:** each bar now has a dashed chance mark, the mean count per rank over
  1,000 shuffles of the own-pathogen labels (`CHANCE_PERMUTATIONS`, seed 42). Chance per rank 1–7:
  63.4 / 54.2 / 51.0 / 47.9 / 38.7 / 34.6 / 32.3. Observed: 95 / 62 / 41 / 47 / 34 / 27 / 16.
- **Steps 06–17** were rerun on v1 from scratch. The caches built before v1 were deleted first.
- **Step 12, E. coli endpoint map:** legends kept at 6 pt and re-laid out; the map is rotated 45°.
- **Endpoints atlas (steps 18–22):** the endpoint cache and all 2,329,561 endpoint pairs were recomputed
  locally (67 min, 24 workers). Only pairs with a v1 consensus or an eos26a4 v3 column change; the other
  pairs of the 15 models move slightly in the top-10,000 enrichment (median 0.01) because tied values are
  ordered by a seed that includes the cache folder name. The atlas has 470 tiles (was 475); 459 keep the
  same members, 16 tiles with ChEMBL-model columns regrouped into 11.

## Open items

- Step 15 warns that step 14 draws a `nucleosides` class with no motif in the scaffold list.
- The endpoint cache folders and their table are rebuilt by step 18; nothing else depends on the old v5/v6
  names.

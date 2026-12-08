# Realistic endpoints atlas: decision log (2026-12-01)

Decisions taken with the user while moving the atlas from 164 hand-picked endpoints on a 15 x 15 grid to the full
Model Hub endpoint matrix (2,159 endpoints, 136 models). Implementation: steps 14 to 16 (`scripts/README.md`).

## Taxonomy
- Countries: Antibacterial, Antifungal, Antiparasitic, Bacterial permeability and accumulation, ADMET, Drug-likeness and
  synthesis, plus Chemical space (in the middle, 100 grid cells of area, one province per reference space, each an 8 x 8 SOM lattice drawn in smaller cells: natural products `eos26a4`, Ersilia
  reference library `eos1klk`, Enamine Hit Locator `eos45di`, medicinal chemistry/ChEMBL `eos19dk`, each its own SOM; equal cells).
- Removed from the map: Human targets, ChEMBL targets (`eos1vms`), Antiviral, ToxCast (`eos481p`), 140 of the 162
  substructure flags of `eos7dg4` (ntd-rule) and `eos2egp` (chelating-groups). The 22 flag columns with at least
  10,000 flagged compounds stay as tier 3 tiles in "Chemotypes and alerts": below that the top-10,000 tail is mostly ties and
  the columns match nothing else.
- Kept: Protozoa and Helminths as two provinces. SIDER goes to Toxicity. PhaKinPro (`eos39dp`) is split by column across the
  ADMET provinces (Hub metadata: renal clearance and half-life columns go to Metabolism and clearance, Caco-2 and oral
  bioavailability to Absorption, BBB, CNS and plasma protein binding to Distribution).
- Editorial merges made while writing the config (not signed off one by one): Antifungal has no provinces (as before);
  antibiotic resemblance, gut microbiome and the one broad-spectrum tile are one province, "Broad-spectrum".
- Why the data supports this: models behave as units (same-model endpoint affinity 0.26 to 0.39, cross-model 0.08), so
  every test used cross-model pairs only. Pathogen countries cohere clearly; ADMET and Drug-likeness cohere at province level
  but not as countries; Human targets and Antiviral showed no structure.

## Tiers and weights
Tier 1, 2, 3 per column (`config/atlas_tiers.csv`), weights 4 / 2 / 1. Consensus and derived columns are tier 3 (the matrix
supports it: a consensus sits between its components), individual Ersilia models and peer-reviewed pathogen-specific models
are tier 1, internal ADMET columns stay tier 1. Rules and the per-column table: step 14 in `scripts/README.md`.

## Redundancy
Columns whose top-tail affinity averages at least 0.7 inside a cluster share one tile (average linkage, across all columns);
a column's weight is its tier weight over its cluster size. Cut chosen by the user from 0.7 / 0.6 / 0.5.

## Tiles
The map covers the whole square: the grid is filled exactly (no sea; user decision).
One tile per cluster (user decision; 686 columns, 475 tiles); value = mean percentile of its columns; area proportional to
weight, drawn as an area-weighted Voronoi region inside its province (user suggestion: tiles need not be squares).

## Open items
- The five models that had no local prediction file (`eos2b6f`, `eos531m`, `eos7eos`, `eos7s53`, `eos8bpb`) were fetched from Isaura on 2026-12-01; no tile is flat.
- Twelve Annotation models were not in the matrix on 2026-12-01. Since 2026-12-08, seven of them are cached and paired:
  `eos7ye0` (provisionally v2), `eos4tcc` and `eos8g50` are on the atlas; `eos3mk2`, `eos3xhm`, `eos48ue` and `eos4cxk`
  are not (user decision). Still missing: `eos2srx`, `eos3wzy`, `eos9bll` (not in Isaura), `eos6tpo`, `eos8a5g` (text outputs).
- **Provisional (2026-12-08):** ChemFH (`eos7ye0`) is in the atlas at v2, not the snapshot's v3, because v3 has no
  reference-library precalculation in Isaura yet. When it does, remove `eos7ye0` from `REFLIB_VERSION_OVERRIDES`
  (`src/default.py`) and re-run steps 00 (Isaura stage), 18, 19 and 20 to 24. See `scripts/README.md`, step 18.
- `*_rank` columns are read from the matching score column of the local file (monotone-transform assumption, not checked).
- The pair matrix is not yet in an eosvc bucket; step 00 documents it as a manual input.

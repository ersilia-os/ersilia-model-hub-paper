# Atlas trials: what sets tile size, and a richer Chemical space (2026-12-03)

Working note on branch `atlas-terrain`, AI-generated, for the user to review. Everything below is a **trial**: it
writes only to `tmp/19_trials/` and changes no config, no output of steps 17 to 19 and nothing in eosvc. All constants
are proposals. Tools: `tools/atlas_weight_evidence.py`, `atlas_weight_schemes.py`, `atlas_trial_basemaps.py`,
`chem_b1_values.py`, `chem_b2_neighbours.py`, `chem_b2b_som.py`; step 19 gained `--out`, `--molecule-dir` and a
`--border` trial option (defaults unchanged).

## A. Tile size

**Today.** Area is proportional to weight = tier weight (4/2/1) / cluster size, summed per tile. The tier is a hand rule
on provenance (268 of 286 tier-1 columns qualify only as "built by Ersilia"). The consequence is that a model's area
follows its number of sub-endpoint columns, not its importance in the paper: `eos43d6` (35 columns) and `eos4an7`
(52) take about 9% of the map each, the 15 largest tiles are single ChEMBL dose-response sub-assays, while
`eos11sm` (antibiotic resemblance, named in 4 analysis steps) gets 0.03% and `eos3dys` (CO-ADD, 6 steps) 3.3%.

**Evidence from the paper that could set size** (coverage of the 686 tiered columns): step 09 cross-endpoint AUROC 222;
step 16 library similarity to the training set 230; scaffold-split CV AUROC 205 (15 models); CO-ADD AUROC 95 (7 models);
training size 344; priority-pathogen models 205; curated lists 288 / 53 / 22; footprint = number of analysis steps that
name the model (`eos` ids in outputs of steps 05, 06, 09, 10, 12-16): 42 of 116 models. Not available: usage or
citation counts, WHO priority level. Quality is measured for only about a third of the columns, so any scheme needs a
fallback for the rest.

**Schemes** (`tools/atlas_weight_schemes.py`; S0 reproduces the stored 475 tiles and cells exactly):
S1 quality multiplier from step 09, S2 headline boost (x1.5 for priority-pathogen models and the abx / cytotoxicity
lists), S3 = S1 x step-16 coverage multiplier, S4 model-aware (a model's weight grows with columns**(1-0.5), times
1 + 0.25 x footprint steps). Share of the endpoint area, in %:

| model | cols | steps | S0 now | S1 | S2 | S3 | S4 |
|---|---|---|---|---|---|---|---|
| eos43d6 | 35 | 4 | 9.0 | 6.3 | 10.5 | 5.9 | 5.4 |
| eos4an7 | 52 | 5 | 9.2 | 11.1 | 10.7 | 9.7 | 5.1 |
| eos8jx6 | 18 | 5 | 4.8 | 2.9 | 5.6 | 3.0 | 4.5 |
| eos3dys | 22 | 6 | 3.3 | 3.5 | 2.8 | 3.2 | 3.1 |
| eos21dr | 10 | 5 | 2.6 | 2.7 | 3.1 | 3.1 | 3.3 |
| eos9eyo / eos7iak / eos5qya | 1 | 4 | 0.31 | 0.34 | 0.37 | 0.3 | 1.1 |
| eos11sm | 1 | 4 | 0.03 | 0.03 | 0.03 | 0.02 | 0.09 |

Priority-pathogen models hold 48.5% (S0), 44.8, 56.4, 45.5, 47.2%; the five biggest models hold 34.8, 33.5, 39.2, 32.0,
23.4%. S1 moves 140 cells and S4 about 260 of 1,344. Maps with tile outlines: `tmp/19_trials/A_weights/<scheme>/png/`
(same 38 x 38 grid for all). **Caveats.** S1 and S3 reorder sub-assays inside a model on a noisy per-column AUROC. S4 gives
a single-column model a 15-cell tile (about 1% of the map) and flattens the big pathogen models; a per-tile cap or a
smaller damping (0.25 gives 7-9 cells) would temper it. The step-09 AUROC measures agreement between endpoints of the
same organism, not accuracy against ground truth. Model-level cell counts carry about 0.5 cell per tile of rounding noise
(equal-weight tiles round together), so compare area shares, not cells.

**Decision needed.** Which importance signal(s) to use (quality, paper footprint, headline lists), how much to damp the
column count, a cap on tile area, and whether `eos11sm` and the CO-ADD / EU-OPENSCREEN models should be headline by
decision. No scheme is applied.

## B. Chemical space

**Why it looked flat.** A cell's value is the share of the 1.355 M library farther from the cell weight than the molecule,
so a molecule outside a reference space is about 0 in all 64 cells (miltefosine, rifamycin, artesunate in COCONUT space:
63 to 64 cells below 0.05), and the terrain turns a uniform low value into one pit (V0 re-derived from the stored SOMs,
difference to `18_percentiles.csv` 5e-5). My blend towards neutral by a domain score (V3) flattens almost everything,
because the domain score is near 0 in the ChEMBL province even for ciprofloxacin; a relative-proximity value (V1) gives
one hot spot.

**Neighbour landscapes (B2a, `chem_b2_neighbours.py`).** Cell value from the K nearest library neighbours by Morgan
(r2, 2048 bits) Tanimoto: lift = neighbour share / library share in the cell, value = lift / (1 + lift), clipped at 0.5 (no
neighbours = neutral ground; unclipped, the empty cells form pits that swamp the hills in the terrain). Result: several
hills per province and never flat (K = 200: between 2 and 43 cells hold neighbours). Artesunate's neighbours sit in 2
cells of the natural-product map; ciprofloxacin's in 37. Median cells holding neighbours by K (50 / 200 / 1000):
Enamine 11 / 28 / 50, natural products 9 / 20 / 42, reference library 6 / 12 / 43, ChEMBL 3 / 8 / 39. K is a trade-off between
locality and richness. Terrains with it: `tmp/19_trials/B3_terrain/out_B2a_clip/png/`. Side effect: Chemical space no
longer stands out from its surroundings.

**SOM on chemistry (B2b, `chem_b2b_som.py`).** Coherence = mean Tanimoto of random pairs in the same cell minus random pairs
(0.114): current four 2D-projection SOMs 0.013 to 0.028; SOM on 50 fingerprint components (keeping 34% of the variance)
0.042 (8 x 8), 0.062 (16 x 16), 0.074 (24 x 24); topographic error 5%, 8%, 8%. The ChEMBL (MolCompass) layout puts
almost all neighbours of ciprofloxacin and fluconazole in 1 to 3 cells, i.e. it is too coarse. Switching to a
fingerprint SOM changes the meaning of the four provinces (they are four reference-space maps), so that is a design
decision, not a drop-in.

**Stability and shrinkage (B2e, `chem_b2e_stability.py`).** The lift of a rare cell rests on one or two neighbours, so
it is noisy. Test: split each molecule's neighbours in two halves (ranks 1-100 vs 101-200, and 1-500 vs 501-1000),
compute the landscape from each and take the Spearman correlation over cells (mean over the 214 molecules). Shrinkage
adds alpha pseudo-neighbours drawn from the library's own cell shares, pulling rare cells towards lift 1 (value 0.5).
Mean rho, 100 vs 100 neighbours:

| map | alpha 0 | 2 | 5 | 10 | 20 |
|---|---|---|---|---|---|
| Natural products | 0.64 | 0.64 | 0.70 | 0.70 | 0.70 |
| Ersilia reference library | 0.65 | 0.69 | 0.74 | 0.73 | 0.76 |
| Enamine Hit Locator | 0.60 | 0.62 | 0.65 | 0.65 | 0.63 |
| Medicinal chemistry (ChEMBL) | 0.58 | 0.69 | 0.75 | 0.73 | 0.75 |
| fingerprint SOM 16x16 | 0.53 | 0.64 | 0.79 | 0.78 | 0.79 |

With 500 vs 500 neighbours the plain landscape is already stable (0.67 to 0.72 for the four current maps, 0.62 for the
fingerprint SOM) and shrinkage changes little (fingerprint SOM 0.62 to 0.69 at alpha 5), so the problem is specific to
small K. Gains saturate at alpha of about 5; larger alphas add nothing. The fingerprint SOM benefits most because its 256
cells are the sparsest. The artifact exposes alpha 0 and 5 only. **Caveat:** this measures reproducibility of the
landscape, not whether it is chemically right; the two halves share the same library and fingerprint. Alpha = 5 is a
proposal, not a chosen value.

**Decision needed.** (1) Cell value: neighbour lift (K, clip, shrinkage alpha) vs the current percentile. (2) Keep four provinces on
2D-projection SOMs (larger lattice) or move to a fingerprint SOM. (3) Whether Chemical space should have its own
palette or border emphasis to stay distinct. Literature leads (abstract level only, to verify before citing): GTM
(Kireeva et al., Mol. Inform. 2012, 10.1002/minf.201100163), TMAP (Probst and Reymond, J. Cheminf. 2020), SOM on
drug property space (Mol. Divers. 2021, 10.1007/s11030-021-10343-y).

## C. Chemical space with 2D projections only (second round, same day)

Brief from the user: no fingerprint-based map; use every projection except PCA. Tools: `tools/chem_c1_projection_nn.py`
to `chem_c6_inputs.py`; outputs in `tmp/19_trials/C*`.

**Fine scale vs cell scale.** Nearest neighbours in a projection (K = 5 to 1000) are chemically random by Morgan
Tanimoto for PCA, UMAP and t-SNE (0.11 to 0.13 vs 0.114 for random pairs), informative for TMAP (0.19 to 0.32 at K = 200)
and MolCompass (0.24). Physchem (8 RDKit descriptors, mean |z| to neighbours relative to random pairs, reference-library
projections): PCA 0.54, TMAP 0.66, UMAP 0.84, t-SNE 0.86. But the question the map answers is coarse: which cells does
the molecule sit near. Ground truth built only for scoring: per molecule and cell, mean Tanimoto to 150 sampled members.
Spearman of -distance(molecule, cell weight) over the 64 cells (median over 214 molecules), subsets of the joined space:
t-SNE alone 0.47 / 0.55 / 0.61 (natural products / reference library / Enamine), UMAP 0.34 / 0.24 / 0.43, TMAP 0.07 / 0.09 /
0.19, PCA 0.19 / 0.06 / 0.14, all four 0.41 / 0.43 / 0.60, UMAP + t-SNE + TMAP 0.35 / 0.41 / 0.58; MolCompass (ChEMBL)
0.77. So the stored percentile ordered cells well (0.26 to 0.68); only its absolute scale was flat.

**Findings.** (1) The SOM is not the problem. (2) PCA adds nothing at cell scale; a no-PCA SOM (UMAP + t-SNE + TMAP, 8x8)
scores the same as the current one (0.37 / 0.43 / 0.64 / 0.77 vs 0.41 / 0.42 / 0.60 / 0.77); larger lattices do not
improve it. (3) Voting by each projection's K nearest compounds is worse than distance in the joined space (0.08 to 0.47).
(4) A SOM on one projection gives no better cells (coherence 0.009 to 0.036). **Proposal:** no-PCA 8x8 SOMs, cell value =
closeness rank of the cell among the province's 64 cells per molecule (always full relief). Terrains:
`tmp/19_trials/C6_terrain/out_rank/png/`. Caveat: rank always fills the range, so a molecule far from every library
compound still shows hills; they show relative position, not closeness.

## D. Helminths
At S0 the Helminths province is a one-cell-wide strip (19 cells over the map height). Model-aware weights (S4) give it
27 cells and a compact block; S1 to S3 give 25, 21, 23. Strongest argument so far for S4-type weights.

## E. Decisions applied to steps 17 and 18 (2026-12-03)

**Applied.** Tile weight: damping 0.5, paper-footprint gain 0.25, cap 0.5% of the area per tile (scheme S6;
`ATLAS_MODEL_DAMPING`, `ATLAS_FOOTPRINT_GAIN`, `ATLAS_TILE_CAP`, `config/atlas_model_footprint.csv`). S5 (damping 0.25) was
rejected: the five biggest models held 31.7% against 25.8% for S6, above the 30% criterion. Helminths: 19-cell strip to 28 cells in a
compact block; grid stays 38 x 38. Chemical space: 8 x 8 SOMs on UMAP + t-SNE + TMAP (MolCompass for ChEMBL), no PCA, cell value =
closeness rank among the province's 64 cells. Step 18 also stopped truncating SMILES at `#` (read with `skiprows=1`).

**Audit (see the audit artifact).** Tools: `tools/audit_models.py`, `audit_refine.py`, `audit_chem_critical.py`.
- Tile AUROC against the known therapeutic group, 261 audited tiles: tier 1 median 0.65, tier 2 0.50, tier 3 0.67. The tier 2 median comes from
  `eos19mt` (38 class-specific tiles); other tier 2 tiles score 0.56 to 0.99. No evidence to change tiers. Split-half correlation of tile AUROC 0.86.
- 30 tiles (118 cells, 13.7% of audited weight) have AUROC below 0.5 in at least 80% of half-splits. Held-out: P(below 0.5 on half B | below on
  half A) = 0.73, against 0.06 for other tiles. Mostly `eos81zy`, `eos8jx6`, `eos6wb7`, `eos21dr`, `eos3dys`.
- **Not applied (needs sign-off):** halving the weight of those tiles (about 60 cells). Reason: the audit tests agreement with known labels on
  approved drugs, many in the training data of ChEMBL-based models, and a species-specific tile can fail a group-level test legitimately. No up-weighting
  is proposed, because the same leakage inflates good tiles (`eos6ojg` 0.91).
- Chemical space limits: 30% (natural products), 26% (ChEMBL), 10% (reference library) and 3% (Enamine) of the example molecules lie beyond
  the library's 95th-percentile distance to the nearest cell. The rank value then shows relative position, not closeness. A different SOM seed gives the
  same landscape structure (rank correlation 1.00), a weak test. Not yet tested: disagreement between projections; toxicity direction of each column;
  negative controls.

## F. Per-endpoint importance factors (decided 2026-12-03, applied in step 17)

The therapeutic-group audit (section E) is **not** used to set weights: its example molecules are partly in the training data of the models.
Weights now also follow evidence from the paper itself, one factor per endpoint (`config/atlas_endpoint_factors.csv`, built by
`tools/build_atlas_endpoint_factors.py`, read by `build_tiles(endpoint_factor=...)`; the factor is applied before the area-neutral
renormalisation, so the grid stays 38 x 38). Factors multiply, clipped to 0.25-2.5:

| Evidence | Factor | Columns |
|---|---|---|
| Consensus column (headline readout of steps 09, 10, 12, 15, 16) | x2.0 | 12 |
| In the paper's curated selection lists (step 08 / abx / cytotoxicity) | x1.5 | 269 |
| Considered and left out of those lists | x0.7 | 77 |
| Named in 2 or more analysis scripts (unique column names) | x1.25 | 42 |
| Training rows below 350 (bottom decile) / below 700 (bottom quartile), step 16 | x0.5 / x0.75 | 14 / 23 |
| Median AUROC against same-organism peers (step 09) below 0.5 / 0.6 | x0.5 / x0.75 | 8 / 34 |

Thresholds are mine, taken on the distributions of each measure; they are in constants at the top of the builder and easy to revise.
Raw token counts of a column name in outputs were not used: they follow table width, not importance. Effect on the share of the map:
`eos4an7` 5.6 to 6.5%, `eos3dys` 3.4 to 4.4%, `eos2e3s` 4.3 to 5.1%, `eos7kpb` 1.9 to 1.3%; the five largest models hold 27.4% (was 25.6%);
no tile above the 0.5% cap. Side effect to watch: `eos19mt` (class-level, not curated) rose 2.8 to 3.7% because others were penalised.
Consensus columns sit in small tiles (3 to 6 cells) because they cluster with their component models, so x2.0 moves little.

## G. Provinces: what the small areas were, and what the correlations say (2026-12-03)

**Problem.** The map had 21 provinces plus Chemical space; 12 had no name on the map (too small for the label rule), and the
border noise cut pieces off several provinces (Solubility had 5 pieces, Cardiotoxicity and Metabolism 3 each), which read as unknown small
areas.

**Do the curated provinces match the endpoint correlations?** `tools/audit_provinces.py`: mean top-tail affinity (k = 10,000) between
tile pairs inside each province against the affinity to every other province (cell-weighted).
- Supported (inside affinity well above the best other province): Cardiotoxicity 0.40 (best other 0.21), Helminths 0.38 (0.30),
  Protozoa 0.31, Gram-negative 0.32 (Gram-positive 0.26), Antifungal 0.21, Mycobacteria 0.22. Cardiotoxicity, Toxicity, Helminths and
  Protozoa also correlate with each other (0.17 to 0.21), as expected if general cytotoxicity drives parasite readouts.
- Not supported: most ADMET and Drug-likeness provinces (inside affinity 0.08 to 0.15, below the affinity to a sibling), Broad-spectrum
  (0.14 against 0.19 to Gram-negative), Entry and efflux (0.08 against 0.16 to Gram-negative) and Antibiotic classes (0.008: its 37 tiles
  do not correlate with each other or with anything; they are one class-level model).
- A tile-level check (tile closer to another province than to its own) fails for most tiles of the big heterogeneous provinces because
  it compares a tight small province with a diluted large one; I do not use it.

**Decision: merge only where it is supported and the result reads.** `config/atlas_province_merges.csv`, applied in step 17:
Natural-product likeness + Quantum properties + Basic physchem to **Molecular properties** (17 cells; the first two are 5 cells each);
Absorption + Distribution + Solubility to **Absorption, solubility and distribution** (69 cells; Distribution to Solubility 0.20 against 0.15
inside). Not merged although unsupported: Broad-spectrum, Entry and efflux, Metabolism and clearance, Antibiotic classes (each is a readable,
named region and a different kind of question; the weak correlation is reported instead). Result: 17 provinces plus Chemical space, none under 11 cells.

**Drawing.** Each province is now one region (pieces cut off by the border noise go to the neighbour); every province has a name (letterspaced
italic, plain, or two lines, never under 3.2 pt); province names are placed first and the country name moves clear of them, or the
province name moves clear of the country name.

**Limits.** Provinces remain curated categories: the audit shows that correlations support about half of them. A data-driven
province structure (clustering tiles on affinity) was not tried; it would change what the countries mean.

# Atlas layout audit: merges, tile sizes, arrangement (2026-12-15)

AI-generated note for the user to review. It covers the current step 20 layout (2026-12-08: 720 columns, 487 tiles,
38 x 38 grid). The numbers come from `scripts/x09_atlas_layout_audit.py`, and the tables are in
`output/x09_atlas_layout_audit/current/`. Nothing in the layout was changed.

## a) Why some endpoints share a tile

Step 20 clusters columns whose top-10,000 compounds overlap strongly. It uses average linkage on the top-tail
affinity and merges columns while their mean affinity is at least 0.7 (`ATLAS_REDUNDANCY_AFFINITY`). The goal was
that near-duplicate columns (one model's sub-endpoints, `_norm` copies) count as one area on the map.

- 319 of the 720 columns sit in the 86 tiles that hold more than one column. The largest tile holds all 42 columns of
  `eos6m2k`.
- Inside a merged tile, the mean affinity is 0.80 and the lowest pair is 0.51 (medians 0.78 and 0.75).
- **13 tiles mix provinces.** A mixed tile goes to the province holding most of its weight, so **25 columns are drawn
  outside their curated province**. Examples:
  - `eos18ie` (*S. aureus*) is in Gram-negative, merged with `eos69jj` (affinity 0.74).
  - Three `eos3dys` and four `eos8lcw` Gram-positive columns are in Gram-negative.
  - `eos74km:gram_negative` is in Chemotypes and alerts.
  - `eos7m30:logp` is in Entry and efflux.
  - `eos12x7` SA scores, `eos8ioa` NP-likeness and `eos69p9:nr_ar` are in Protozoa, merged with
    `eos60mw:leishmania_rf` (mean 0.78).
- The last example shows the limit of top-tail agreement: two endpoints can pick the same compounds for a chemical
  reason (large, complex molecules) without any biological link.

Conclusion: merging fails at the one thing the map must get right, which is putting each endpoint in its province.
"One endpoint, one tile" removes the problem by construction (user decision, 2026-12-15).

## b) What sets the size of a tile

A column's weight is the product of six terms. The tile's area is the sum over its columns, with at least one grid
cell.

| Term | What it is | Range | Share of the variation in size |
|---|---|---|---|
| Tier | 4 / 2 / 1 (`config/atlas_tiers.csv`, curated by hand) | 1 to 4 | 22% |
| Model damping | (columns of the model)^-0.5, so a 52-column model does not take 9% of the map | 0.14 to 1 | 16% |
| Paper footprint | 1 + 0.25 x the analysis steps that name the model (`config/atlas_model_footprint.csv`) | 1 to 2.5 | 6% |
| Endpoint factor | evidence from the paper per column (curated lists, consensus, few training rows, low AUROC; `config/atlas_endpoint_factors.csv`) | 0.375 to 2.5 | 2% |
| Cluster divisor | 1 / (columns in the tile) | 1 to 1/42 | **56%** |
| Normaliser and cap | keeps the grid at 38 x 38; caps a tile at 0.5% of the map (hit by 54 tiles, 67 columns) | | about -2% |

- The term that moves size most is the cluster divisor, which is a by-product of the merging in (a).
- 189 tiles are at the minimum of one cell, and the largest tile has 7 cells.
- 34 columns have no endpoint factor (they count as 1). These include the three models added on 2026-12-08, because
  the evidence behind the factors (`tmp/19_trials`) is not on this machine.
- Curation and revision so far:
  - tiers were set by hand on 2026-12-01;
  - damping, footprint and cap were set on 2026-12-03 (trial S6 in `docs/2026-12-03_atlas_tile_size_and_chemical_space_trials.md`);
  - endpoint factors were added on 2026-12-03 (section F of that note);
  - the values are proposals that have not been reviewed since.

## c) Is the arrangement convincing and robust?

Agreement between tiles that touch on the map:

| Layout | Mean affinity of touching tiles |
|---|---|
| All tiles shuffled at random | 0.081 (95th percentile 0.087) |
| Tiles shuffled only inside their own province | 0.161 (95th percentile 0.168) |
| **Atlas as drawn** | **0.231** |

- Grouping by province alone doubles agreement (0.08 to 0.16): the curated categories carry real signal.
- The arrangement inside provinces adds about as much again (0.16 to 0.23). That is 18 standard deviations above the
  within-province shuffle.
- Affinity falls with distance on the map: 0.18 for tiles 1 cell apart, 0.15 at 3, 0.12 at 4, and 0.09 from 9 cells on.

**Robustness:**
- Country positions are stable: across reruns their centres move by less than one cell.
- Tile neighbourhoods are only partly stable:
  - A plain rerun shares 66% of each tile's neighbours with the saved layout. The likely cause is that the
    assignment and repair steps react to tiny numerical differences; I have not confirmed it.
  - Reruns with ±5% noise on the affinities share 65 to 96%.
  - A layout built on |Spearman| instead of top-tail agreement shares only 10% of neighbours. It still scores 0.20 on
    top-tail agreement, so many different arrangements are almost as good.
- The big picture is robust; the exact neighbours of a given tile are not, and should not be read into.

## Borders between provinces

- Of 33 pairs of provinces that touch, 12 have touching tiles that agree more than the two provinces do on average.
  The best are Cardiotoxicity–Toxicity (+0.12), ADME–Metabolism (+0.09) and Entry and efflux–Gram-negative (+0.08).
- The worst is Antifungal–Protozoa (-0.12): the two provinces are similar overall (0.14), but the tiles placed along
  their border are not.
- For 9 of 17 provinces, the most similar province touches it. Some most-similar pairs that do not touch:
  - Molecular properties and ADME;
  - Metabolism and Cardiotoxicity;
  - Synthetic accessibility and Protozoa;
  - Toxicity and Helminths.
- The layout places countries first and provinces inside them, so a province can only sit next to provinces of
  another country where the two countries touch.

## Is each tile in the right province?

- **Layout errors** (a tile drawn in a province other than its curated one): these are exactly the 25 columns moved
  by merging in (a). There are no others: the layout always puts a tile inside its assigned province.
- **Curation against the data:** for each column, I compared its agreement with every province (leaving out its own
  model, and correcting for provinces that agree with everything). 499 columns agree more with another province than
  with their own, 225 of them by a clear margin (> 0.1). This is mostly biology against chemistry, not a mistake:
  - Toxicity, Mycobacteria and Protozoa columns lean to **Helminths**. Whole-organism helminth assays pick cytotoxic
    compounds, as do the cytotoxicity models (`eos42ez`, `eos3le9`, `eos3dys:cytotoxicity_ic50`).
  - Broad-spectrum and Gram-negative lean to each other.
  - Some Tox21 receptor columns (`eos69p9:nr_ar`, `nr_aromatase`) and `eos60mw:leishmania_rf` lean to Synthetic
    accessibility and Molecular properties.
- The curated provinces say what an endpoint measures; the affinity says which compounds it picks. The map should
  keep the curated provinces, and the list (`x09_misplaced.csv`) is a check for real curation errors, to be read by
  a person.

## Pure copies (sign-off needed before one tile per endpoint)

24 pairs of columns in one model have |Spearman| ≥ 0.999 or top-tail affinity ≥ 0.99 (`x09_pure_copies.csv`).

**Proposed to drop (21 columns), each keeping its base column:**
- `eos7kpb`: the 14 `_norm` columns (keep `aq_sol`, `caco_2`, `cho` and the others).
- `eos8bpb`: the 5 `_percentile` columns (keep the `_score` columns).
- `eos531m:pred_log10_half_life` (keep `pred_half_life_min`).
- `eos526j:number_of_precursors_in_stock` (keep `number_of_precursors`; the two are identical on the library).

**Proposed to keep (Spearman of 1.0 with almost no top-tail overlap):**
- `eos19mt` ansamycins and polyketides;
- `eos2lqb` applicability at 20% and 50%;
- `eos526j` number of steps and top score.

These look like columns that are nearly constant across the library, not transforms of each other.

## After the change: one tile per endpoint (2026-12-15)

The new rules, signed off by the user:
- One tile per column. The 21 pure copies are dropped (`config/atlas_dropped_copies.csv`), which leaves 699 tiles.
- Summary columns (consensus, aggregate) are sized at 3 times their model's largest other column.
- There is no merge divisor and no tile cap.
- Step 20 lays the tiles out on 2 x 2 sub-cells per cell (a 76 x 76 grid), so only 81 tiles sit at the minimum size
  (464 would on 38 x 38).

Results (`output/x09_atlas_layout_audit/one_per_tile/`):

| | Before (merged tiles) | Now (one per column) |
|---|---|---|
| Tiles | 487 | 699 |
| Tiles mixing provinces | 13 | 0 |
| Columns drawn outside their province | 25 | 0 |
| Touching tiles, mean affinity | 0.231 | 0.327 |
| Same, tiles shuffled inside provinces | 0.161 | 0.244 |
| Same, all tiles shuffled | 0.081 | 0.114 |
| Province pairs whose border agrees more than average | 12 of 33 | 13 of 34 |

- Affinities are now between columns rather than averages over merged columns, so the two columns are not directly
  comparable. In both layouts the arrangement adds about as much again over the within-province shuffle.
- `eos18ie` is now in Gram-positive.
- The largest tiles are consensus scores (`eos8v1a`, `eos9bpi`, `eos5q52`; about 1.2% of the map each).
- The top 5 models take 26% of the map.

Country areas moved:

| Country | Before | Now |
|---|---|---|
| Antibacterial | 41.6% | 49.2% |
| Antiparasitic | 11.8% | 16.0% |
| ADMET | 17.9% | 12.4% |
| Antifungal | 7.1% | 5.9% |
| Bacterial permeability | 5.8% | 3.8% |
| Drug-likeness | 5.6% | 3.6% |
| Antibiotic classes | 3.3% | 2.2% |

The shift comes from the merge divisor: it used to shrink the many correlated pathogen columns, and it is gone now.

## Column audit (2026-12-15, later)

Every column on the map was reviewed against its description (`data/raw/run_columns`), its values on the reference
library (1,355,109 compounds; `data/processed/isaura_endpoint_cache/endpoints_all.csv`) and its affinities. All
removals were signed off by the user and are listed with a reason in `config/atlas_dropped_copies.csv` (77 rows).

**Dropped after the pure copies:**
- *Copies across models or exact reverses* (|Spearman| ≥ 0.997): `eos7m30:molecular_weight` (= `eos3b5e:mol_weight`),
  `eos92sw:sa_score` (reverse of `eos9ei3:sa_score`), `eos6fza:fda_approved` (= 1 − `ct_tox`), `eos7ye0` `ntd_rule`
  and `chelator_rule` (= `eos7dg4:n_hits`, `eos2egp:n_hits`).
- *Derived columns*: the `eos8bpb` cut-off calls (`*_cut`, `activity_call`), `eos74km:inactive`, the 12 `eos7s53`
  weighted variants, 5 `eos7m30` descriptors repeated by Basic physchem, and 10 `eos6ojg` similarity counts.
  `eos7m30:qed` and `eos6ojg:num_sim_0_3_all` stay: the pipeline filters on them.
- *Same quantity, other method*: `eos3xip` cam and pbe0 versions of e1, e2, f1 and f2 (cc2 kept).
- *Constant*: four `eos19mt` classes are 0 for every compound (arsenic compounds, β-lactamase inhibitors,
  polypeptides, lipopeptides).
- *Not a property of the compound*: `eos531m` `pred_std` and `sdc`, `eos2b6f:pka_stddev`, `eos8ioa:confidence`.
  `eos4tcc` `alea` and `epis` stay (user decision, 2026-12-08).

**Moved:** `eos8bpb:activity_score` from Entry and efflux to Gram-negative: it predicts *E. coli* growth inhibition,
and its affinity is +0.22 to Gram-negative against +0.10 to Entry and efflux.

**Placement check:** no Gram-positive column leans to Gram-negative or the other way round. Of 218 antibacterial
columns, 52 lean more to another antibacterial province; 45 of them lean to Broad-spectrum, which agrees with every
antibacterial province. The data-driven check across countries mostly reflects cytotoxicity (section above).

**Rare columns kept, re-scored:** 34 columns have fewer than 10,000 compounds above their minimum (most `eos19mt`
classes and the `eos2xeq` motifs; from 1 compound for glycopeptides to 5,199). Their top-10,000 set was mostly tied
compounds drawn at random, so their tiles were placed on noise (best partner of fluoroquinolones: 0.06). Step 20 now
scores these columns on their positive compounds only (`sparse_tail_affinity` in `src/eval_atlas_layout.py`), with a
pseudocount of 1 (`ATLAS_SPARSE_PSEUDOCOUNT`) so that a handful of positives cannot reach full affinity. After the
change: fluoroquinolones sit with the *P. aeruginosa* and *K. pneumoniae* assays (0.49), penicillins with
*S. aureus* (0.69), the β-lactam motif with `eos19mt:b_lactams_all` (0.92), and glycopeptides (one compound) stay
weak (0.14).

**Flagged, kept:** `eos5nqn:tolc_activity` matches off-map t-SNE and ToxCast columns more than the *E. coli* models;
`eos526j:top_score` has only 6 distinct values (0.956 to 0.998).

## Tile size, final rule (user decision, 2026-12-15)

The 4 / 2 / 1 tiers and the per-column endpoint factors no longer set the size. A column's weight is:

    weight = (model's columns)^-0.5 x (1 + 0.25 x paper steps that use the model) x emphasis

- **Model term:** a model's total area grows with the square root of its number of columns, split evenly over them.
- **Paper use:** `config/atlas_model_footprint.csv`, unchanged.
- **Emphasis:** x2 for models built by Ersilia (32 models); x0.5 for substructure flags and chemical-class motifs
  (columns with role `flag`, and all of `eos19mt` and `eos2xeq`).
- **Summary columns** (consensus, aggregate) are 3 x their model's largest other column.

Expected areas: Antibacterial 49.5%, ADMET 18.2%, Antiparasitic 15.4%, Antifungal 6.4%, Bacterial permeability 4.7%,
Drug-likeness 4.6%, Antibiotic classes 1.1%. The top 5 models take 24% of the map (`eos4an7` 6.6%), and the largest
tile is 48 times the smallest. Every input can be traced: column counts, paper steps, and two lists.

## Layout and drawing, restored (2026-12-15, evening)

**Stale tile values (a bug, now guarded).** After the move to one tile per column, step 21 was not re-run. Its table
was keyed by the old tile names (487 tiles), and step 22 read it by name on the new 643 tiles, so most tiles showed
another column's value. Tile names are reused by every step 20 run, so nothing caught it. Step 21 (and step 32) now
write `21_layout_fingerprint.json`, a SHA-256 of the step 20 tile tables; step 22 stops if the values it reads were
built for another layout, and step 24 stops if a terrain export was drawn for another layout.

**Organisation.** The one-tile layout moved countries (Drug-likeness to the top right, Antifungal to the bottom) and
let a Mycobacteria spike reach under Chemical space. Countries and provinces are now grown from their cells on the
14 December map (`config/atlas_territory_reference.csv`): each takes its current area from the cells nearest its old
region, so only borders move; Chemical space keeps its old cells. Inside a province, the data still place the tiles.
Neighbouring tiles agree at 0.34 against 0.13 for all pairs; every country and province is one piece.

**Drawing.** With one column per tile, high and low tiles side by side cancel on the terrain (fluconazole's
Antifungal tiles at the 100th percentile were drawn at the 55th to 83rd). Two fixes were tried and rejected: letting
peaks win over dips (34% of every map turned white), and only for tiles at the 90th percentile (still a third white).
The drawn value is now the library percentile of a local consensus: the Gaussian-weighted mean (1.5 cells) of the
column percentiles of the tile and its neighbours in the same province, ranked among the same scores of the whole
library. This is the rule the merged tiles had, applied around each tile instead of inside fixed clusters.

| Score over 11 anti-infective drugs | 14 Dec map | Plain, restored layout | Consensus 1.5 |
|---|---|---|---|
| Own region minus rest of map | 0.18 | 0.18 | 0.27 |
| Own region above the 75th percentile | 46% | 53% | 78% |
| Map above the 90th percentile | 6% | 9% | 20% |
| Map below the 25th percentile | 8% | 8% | 14% |

The own region is Antifungal for fluconazole, Gram-positive for linezolid and cloxacillin, Gram-negative for
ciprofloxacin and piperacillin, Mycobacteria for pretomanid, Helminths for triclabendazole, and Protozoa for
chloroquine, artesunate, miltefosine and emetine. Miltefosine is the one drug that does not light up its region
(0.02 to 0.06 in every version). A consensus of 2.5 cells scored the same and blurred the detail.

## Size rule and panel examples (2026-12-16)

**Size rule (user decision).** A column's weight is

    w = 1 / sqrt(n) x 2 (model built by Ersilia) x 2 (anti-infective country) x 0.5 (substructure flag or motif)

where n is the number of columns its model puts on the atlas; a model's consensus or aggregate column weighs 3 times
its largest other column. Area on the map is proportional to w. The anti-infective factor replaces the paper-use factor
(1 + 0.25 x analysis steps of this paper that name the model), which depended on our own analyses. Country areas barely
moved:

| Country | Paper-use rule | New rule |
|---|---|---|
| Antibacterial | 49.5% | 50.6% |
| ADMET | 18.2% | 16.4% |
| Antiparasitic | 15.4% | 16.2% |
| Antifungal | 6.4% | 6.3% |
| Bacterial permeability | 4.7% | 5.0% |
| Drug-likeness and synthesis | 4.6% | 4.8% |
| Antibiotic classes | 1.1% | 0.7% |

No model takes more than 6.2% of the map (eos4an7, 52 columns); the five largest take 23%. 26 tiles sit at the
one-sub-cell minimum. Neighbouring tiles agree at 0.336 against 0.127 for all pairs.

**Panel review.** For each anti-infective in the library, the area-weighted mean drawn percentile of each
anti-infective region (Broad-spectrum, Gram-negative, Gram-positive, Mycobacteria, Antifungal, Helminths, Protozoa);
a drug reads well when its own region is clearly above the others.

| Drug (old panel) | Own region | Highest other region | Verdict |
|---|---|---|---|
| Fluconazole | Antifungal 82 | Broad-spectrum 68 | kept |
| Linezolid | Gram-positive 90 | Antifungal 36 | kept |
| Pretomanid | Mycobacteria 96 | Gram-positive 84 | kept |
| Chloroquine | Protozoa 94 | Helminths 81 | kept |
| Ciprofloxacin | Broad-spectrum 100, Gram-negative 96 | Antifungal 58 | kept |
| Emetine | Protozoa 88 | Helminths 81 | kept (also cardiotoxicity) |
| Miltefosine | Protozoa 56 | Antifungal 95 | kept, as a drug whose map points beyond its label |
| Triclabendazole | Helminths 83 | Broad-spectrum 99 | replaced by Praziquantel (Helminths 86, others at most 26) |
| Cloxacillin, Piperacillin | Broad-spectrum 100 (Piperacillin: Gram-positive above Gram-negative) | | replaced by Penicillin G (one beta-lactam) |
| Artesunate | Protozoa 74 | Gram-negative 82 | replaced by Primaquine (Protozoa 82, others at most 64) |
| LEI-800 (new) | Gram-negative 48 | Protozoa 89 | dropped for an approved drug |

Added: Nalidixic acid (Gram-negative 86, Gram-positive 39: the Gram-negative-only quinolone next to Ciprofloxacin)
and Ciclopirox (Antifungal 84, others at most 63). The three remaining new compounds read less cleanly than the
approved drugs (DN1: Gram-positive 84, Gram-negative 90; NG1: all antibacterial regions 85 to 97; Butyrolactol A:
Antifungal 70, Broad-spectrum 83). Approved drugs, or close analogues, are likely in the training data of many of the
models, so new chemistry is the harder test.

Panel order (user): row 1 antibacterials in map order (Linezolid, Nalidixic acid, Ciprofloxacin, Penicillin G,
Pretomanid); row 2 antifungals and antiparasitics (Fluconazole, Ciclopirox, Praziquantel, Chloroquine, Primaquine);
row 3 Emetine and Miltefosine, then the new compounds (Butyrolactol A, DN1, NG1).

**Tie bug in the drawn values (found and fixed 2026-12-16).** A check that the drawing reproduces each tile's own
percentile when the averaging width is near zero failed on 12% of molecule-tile values, all in columns with large
blocks of tied scores (eos19mt classes, eos2xeq motifs, other flags). The library scores were held in float32 and the
molecules' in float64, so a molecule tied with thousands of library compounds fell just above or just below the
whole block: 0 or 100 instead of about 50. Now library compounds and molecules are scored in one float64 matrix
by the same arithmetic, library percentiles use the same function as the molecules', and step 21 passes the
percentiles read from the step 18 cache. The check now gives zero differences for library drugs and new compounds.
Antibiotic classes and Chemotypes and alerts were the regions most affected in the 2026-12-15 maps.

## Leishmania examples (2026-12-16, later)
The Protozoa province holds 68 tiles: 65 are malaria models and 3 are Leishmania (eos60mw: random forest, MLP and
ChemBERTa; 0.73% of the map, a small patch at rows 31-37, columns 11-15). The earlier panel review averaged over the
whole province, so Miltefosine looked weak there (56). On its own Leishmania columns it scores 87 (83 drawn), against
51 on the malaria columns: it does recover its indication.

Emetine was replaced by **Clotrimazole** (user decision). Among the 217 library drugs, the azole antifungals rank at
the top of the Leishmania columns (clotrimazole 96, miconazole 94, tioconazole 94). Clotrimazole is reported active
against *L. donovani* in vitro, and the effect is reversed by ergosterol supplementation (Acta Tropica, 2024; PubMed
38307362). Azoles inhibit Leishmania CYP51 (table in PMC11528044). Reported potency is modest (EC50 of about 5 to 36 uM,
depending on the assay). These sources were seen only as search summaries: read the papers before citing them.

Among the 63 non-anti-infective drugs, only carprofen (a veterinary NSAID) scores high and specifically on the
Leishmania columns (87; malaria 49, Schistosoma 12). One search found no published antileishmanial data for it. It was
not used.

**Update (same day): Voriconazole replaces Clotrimazole.** Clotrimazole lit up nearly every anti-infective region
(Broad-spectrum 100, malaria 94, Helminths 88, drawn). The Schistosoma model (eos2l0q) correlates with logP at 0.63
over the 217 library drugs, and lipophilic imidazoles rank near the top. Voriconazole: Leishmania 80, Antifungal 86,
malaria 49, Helminths 31 (drawn). Its literature is mixed (seen as search summaries, to be read before citing):
active in vitro and in mice against *L. major* (PubMed 23392902; Asian Pac J Trop Med 2018), inactive against
*L. infantum* intracellular amastigotes (Nat Commun 2024, s41467-024-53790-5) and of low potency against
*L. (V.) panamensis* ex vivo (AAC.01425-21). Posaconazole and itraconazole, the azoles with the strongest reported
activity, are not among the 217 drugs of step 21.

## Broad-spectrum split (2026-12-16, user decision)
The Broad-spectrum province held 46 columns from 4 models. 77% of its area was MolE (eos6m2k): growth inhibition of
about 40 human gut commensal strains (23 Gram-positive, 19 Gram-negative) and three AP-score summaries. That is broad
across Gram types, but the strains are commensals, not pathogens. The other three models (eos11sm `abx_score`, eos6ojg
`num_sim_0_3_all`, eos2xeq `is_sim_known_ab`) score antibiotic-likeness or similarity to known antibiotics, not
activity. Changes in `config/atlas_categories.csv`:
- eos11sm, eos6ojg and eos2xeq `is_sim_known_ab` move to Antibiotic classes.
- eos6m2k strains go to Gram-positive or Gram-negative by the Gram type in `config/endpoint_selection.csv`, with
  `apscore_gpositive` and `apscore_gnegative` next to them.
- eos6m2k `apscore_total` (overall summary across Gram types) is excluded: no region fits it.
The Broad-spectrum province no longer exists. `ATLAS_CENTRED_PROVINCES` and the eos74km model-default row still name
it, but neither has an effect (the territory reference path skips the centring, and every eos74km column has its own row).

## Territory reference v2 (2026-12-16, user decision)
After the Broad-spectrum split, the map grown from the 2026-12-14 reference still had an Antifungal needle reaching
Chemical space and a pinched Metabolism and clearance under it, and Mycobacteria was in two pieces (province contiguity
0.984). The cause: the 2026-12-14 areas no longer matched the size rule (Antibacterial +73 cells, Helminths 28 to 62,
Antifungal 102 to 82), and growth from old regions only moves borders. Tried and rejected (scratch): a stronger pull to
the region centre during growth, local border smoothing at exact areas (moved 40 cells, needle stayed), and local edits
to the old reference (the extra Antibacterial area leaked into a Mycobacteria spike).

Adopted: `tools/build_atlas_territory_reference.py` builds `config/atlas_territory_reference_v2.csv` from province
anchors (`config/atlas_province_anchors.csv`) placed as on the 2026-12-14 map: a capacity-constrained Voronoi partition
at today's areas, 8 damped re-centrings, Chemical space unchanged. 413 of 1,444 cells changed owner. Step 20 on v2:
contiguity 1.000 for countries and provinces, neighbour affinity 0.324 (0.331 on the old reference, 0.127 for all
pairs); the layout differs from the reference in 12 of 5,776 sub-cells (rounding).

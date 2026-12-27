# Ersilia Model Hub figures and analyses

![Status](https://img.shields.io/badge/status-in%20progress-orange)

Code, data, and figures for the Ersilia Model Hub paper (INSERT LINK OF PUBLICATION). Several analyses are based on the [Ersilia reference set of compounds](https://github.com/ersilia-os/ersilia-model-hub-maintained-inputs), and precalculated model outputs are retrieved from [Isaura](https://github.com/ersilia-os/isaura), Ersilia's precalculation store.

## Tracking

- **Git** (this repository): `scripts/`, `src/`, `tools/`, `config/`, `docs/`, `assets/`
- **eosvc** (S3, not in Git): `data/`, `output/`; access rules in `access.json`. See the [eosvc repository](https://github.com/ersilia-os/eosvc).

## Getting started

**Environment (Python 3.12):**
```bash
conda create -n paper python=3.12 -y
conda activate paper
pip install -r requirements.txt
pip install --no-deps isaura==2.4.1  # its exact pandas pin conflicts with pandas 3; see requirements.txt
eosquality setup                     # reference library for step 17, into ~/.eosquality/
```

**Inputs:** every input is pinned (dated Airtable snapshot in `config/`, release tags, eosvc files, Isaura model versions) and staged by one script; the ChEMBL model predictions made on the cluster and the endpoint-pair matrix (step 19) come from this repo's eosvc.
```bash
python scripts/00_download_data.py               # all inputs; skip-if-exists, safe to re-run
eosvc download --path data/raw/chembl_predictions
eosvc download --path output/19_endpoint_pairs
```

**Run:** scripts run in numerical order, `python scripts/NN_<name>.py`. Step 02 uses the stored GitHub activity snapshot; `python scripts/02_community_stats.py --refresh` collects a new one (public repositories only).

## Steps and figures

| Figure | Steps |
|---|---|
| 1 | 01 model metadata, 02 hub timeline |
| 2 | 03 ChEMBL model performance, 04 pathogen circles, 05 EU-OPENSCREEN, 06 CO-ADD |
| 3 | 07–10 score matrices and endpoint analyses, 11 confounders, 12 E. coli endpoint map, 13–16 projections, 17 eosquality |
| 4 | 18–19 endpoint cache and pairs, 20–22 endpoints atlas, 23 new compounds (models run live), 24–25 MolPort selection tree; panels 26 (a, legend), 27 (b, compounds), 28 (c, MolPort pipeline); 29 Figure 4 page |
| Supplementary Information Table 2 | 30 MolPort selection |
| Extended Data Fig. 5 | 31 eosquality training similarity (made in [eosquality](https://github.com/ersilia-os/eosquality)) |
| Other supplementary | x01 ChEMBL curation, x02 model summary table, x03 LazyQSAR benchmark, x04–x09 |

Details per script, with the decisions behind them: [`scripts/README.md`](scripts/README.md). Figure format and layout rules: [`docs/figure_conventions.md`](docs/figure_conventions.md). Outputs land in `output/NN_<name>/` (tables, plus `png/` and `pdf/` figures).

## MolPort compound selection (steps 24–25)

Steps 24 and 25 screen the 5.3M-compound MolPort library with Model Hub predictions. Step 25 narrows it in six filters (F1 to F6) into three selections: malaria, broad-spectrum and narrow-spectrum antibacterial candidates. The per-model predictions and the catalogue IDs are in this repo's eosvc:

```bash
eosvc download --path data/raw/molport                    # predictions and catalogue IDs
eosvc download --path data/raw/chembl_predictions/molport  # the 15 ChEMBL models
python scripts/24_molport_condense.py                      # -> tmp/molport_condensed/
python scripts/25_molport_selection_tree.py                # -> output/25_molport_selection_tree/
```

`config/molport_endpoints.csv` decides which model columns step 24 condenses. Step 28 draws the tree (Fig. 4c) and step 30 writes the selected compounds (Supplementary Information Table 2).

## About the Ersilia Open Source Initiative

The [Ersilia Open Source Initiative](https://ersilia.io) is a non-profit organisation fuelling sustainable research in the Global South. Its main asset is the [Ersilia Model Hub](https://github.com/ersilia-os/ersilia), an open-source repository of AI/ML models for antimicrobial drug discovery.

![Ersilia Logo](assets/Ersilia_Brand.png)

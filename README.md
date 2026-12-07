# Ersilia Model Hub figures and analyses

Code, data, and figures for the Ersilia Model Hub paper.

## Project motivation and goal

This repository contains the data, analyses, and figures used for the Ersilia Model Hub paper (INSERT LINK OF PUBLICATION). Several analyses are based on the [Ersilia reference set of compounds](https://github.com/ersilia-os/ersilia-model-hub-maintained-inputs), and precalculated model outputs are stored and retrieved via [Isaura](https://github.com/ersilia-os/isaura), Ersilia's precalculation store built on top of S3-compatible object storage.

## Tracking details

- **Git** (this GitHub repository): `src/`, `scripts/`, `notebooks/`, `assets/`, `docs/`, `tools/`
- **eosvc** (S3 storage, not tracked by Git): `data/`, `output/`

Access rules for [eosvc](https://github.com/ersilia-os/eosvc) are defined in `access.json` at the repo root.

## 🚀 Getting Started

Make sure you have all requirements installed in a conda environment, the latest code pulled from Git and the data and outputs syced from S3 with `eosvc`. For further details see the [eosvc repository](https://github.com/ersilia-os/eosvc).

**Download data:**
```bash
eosvc download --path data/
eosvc download --path output/
```

## MolPort compound selection (steps 22–23)

Steps 22 and 23 select candidate compounds out of the 5.3M-compound MolPort screen run on the
AI2050 cluster, using **fourteen antibacterial "recipes"** — declarative combinations of Model Hub
endpoints, each with a stated purpose. Unlike everything else here, they read a **private S3 bucket
in a second AWS account**, so they need an `ai2050` profile:

```bash
aws configure --profile ai2050              # account 240359167062
python scripts/00_download_data.py          # Section 5 stages the MolPort catalogue IDs
AWS_PROFILE=ai2050 python scripts/22_molport_condense.py
python scripts/23_molport_recipes.py        # -> output/23_molport_recipes/
```

Design note and per-recipe rationale: [`docs/2026-12-05_molport_recipes.md`](docs/2026-12-05_molport_recipes.md).
Mechanics: [`scripts/README.md`](scripts/README.md). The recipes themselves are config, not code —
`config/23_molport_recipe_blocks.csv` (what each scores) and `config/23_molport_recipe_stories.csv`
(what each is for), with `config/22_molport_endpoints.csv` deciding only what gets downloaded.

## About the Ersilia Open Source Initiative

The [Ersilia Open Source Initiative](https://ersilia.io) is a tech-nonprofit organization fueling sustainable research in the Global South. Ersilia's main asset is the [Ersilia Model Hub](https://github.com/ersilia-os/ersilia), an open-source repository of AI/ML models for antimicrobial drug discovery.

![Ersilia Logo](assets/Ersilia_Brand.png)

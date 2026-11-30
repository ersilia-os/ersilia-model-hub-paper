"""Step 17 — endpoints atlas: lay every endpoint out on a square grid from how strongly it agrees with the others.

Each endpoint (a Model Hub output column) gets one grid cell; endpoints that agree across the
reference library are placed close together, and endpoints of the same category (the atlas
'countries', with provinces inside them) are grouped into contiguous territories. This is the layout
a molecule's percentile profile is drawn on in step 18.

**Affinity (sign-off 2026-11-30).** The atlas is built on top-tail agreement: the symmetrised log
enrichment of the top-10,000 compounds of one endpoint inside the top-10,000 of the other
(``tail_k10000``), because in practice only the highest-scoring compounds matter and global
|Spearman| tracks tail agreement poorly (rank correlation ~0.1 between them). |Spearman| and the
top-1,000 / top-100,000 versions are written too, as comparison layouts and for the diagnostics.

Which endpoints enter the atlas is still open, so the script writes a coverage table. Countries and
provinces come from the curated ``config/atlas_categories.csv``; antivirals, chemical-space
projections and PCA components are excluded for now but stay in the categories table. Layouts are
deterministic (classical MDS + Hungarian assignment), so no random seed is involved.

Models: none run here; inputs are precomputed pair statistics between Model Hub endpoints.

    python 17_molecule_atlas_map.py

Outputs (output/17_molecule_atlas_maps/)
    17_endpoint_categories.csv   endpoint, model_id, kind, country, province, source (all endpoints)
    17_endpoint_coverage.csv     per-endpoint coverage (strongest |rho| to another model)
    17_layout_<affinity>_<arrangement>.csv   endpoint, country, province, row, col
    17_layout_diagnostics.csv    per layout: rho_* and tail_* neighbour affinity, Mantel, contiguity
    png/, pdf/, figure_cells.json   category maps, key and affinity decay (src/plots_atlas.py)
"""

import math
import os
import sys

import numpy as np
import pandas as pd

root = os.path.dirname(os.path.abspath(__file__))
sys.path.append(os.path.join(root, "..", "src"))

from default import (  # noqa: E402
    ATLAS_CATEGORIES_FILE,
    ATLAS_CORRELATIONS_FILE,
    ATLAS_DECAY_MAX_DIST,
    ATLAS_EXCLUDED_COUNTRY,
    ATLAS_EXCLUDED_KINDS,
    ATLAS_AFFINITIES,
    ATLAS_FREE_AFFINITIES,
    ATLAS_PRIMARY_AFFINITY,
)
from eval_atlas_layout import (  # noqa: E402
    assign_categories,
    coverage_summary,
    embed,
    contiguity_diagnostics,
    correlation_layout,
    layout_diagnostics,
    load_rho,
    load_tail_affinity,
    territory_layout,
)
from plots_atlas import save_atlas_figures  # noqa: E402

config_dir = os.path.join(root, "..", "config")
data_dir = os.path.join(root, "..", "data", "raw")
output_dir = os.path.join(root, "..", "output", "17_molecule_atlas_maps")
os.makedirs(data_dir, exist_ok=True)
os.makedirs(output_dir, exist_ok=True)


def affinity_matrix(name):
    """Endpoint x endpoint affinity by name: ``spearman`` or ``tail_k<K>``."""
    path = os.path.join(data_dir, ATLAS_CORRELATIONS_FILE)
    if name == "spearman":
        return load_rho(path)[0]
    return load_tail_affinity(path, int(name.split("_k")[1]))[0]


def main():
    rho, info = load_rho(os.path.join(data_dir, ATLAS_CORRELATIONS_FILE))
    mapping = pd.read_csv(os.path.join(config_dir, ATLAS_CATEGORIES_FILE))
    cats = assign_categories(info, mapping)
    info.join(cats).to_csv(os.path.join(output_dir, "17_endpoint_categories.csv"))

    # Excluded endpoints stay in the categories table above; only the layout leaves them out.
    keep = (
        (cats["country"] != ATLAS_EXCLUDED_COUNTRY)
        & ~info["kind"].isin(ATLAS_EXCLUDED_KINDS)
    ).to_numpy()
    print(
        f"{len(rho)} endpoints in the file; {(~keep).sum()} excluded; {keep.sum()} on the atlas"
    )
    info, cats = info[keep], cats[keep]
    grid = math.ceil(math.sqrt(len(info)))
    print(f"grid {grid}x{grid} = {grid * grid} cells")
    print(cats.groupby(["country", "province"]).size().to_string())

    aff = {name: affinity_matrix(name).loc[keep, keep] for name in ATLAS_AFFINITIES}
    for name, mat in aff.items():
        iu = np.triu_indices(len(mat), 1)
        v = mat.to_numpy()[iu]
        print(
            f"{name}: missing {int(np.isnan(v).sum())}, median {np.nanmedian(v):.3f}, p95 {np.nanpercentile(v, 95):.3f}"
        )
    coverage_summary(aff["spearman"], info).to_csv(
        os.path.join(output_dir, "17_endpoint_coverage.csv")
    )

    layouts, rows = {}, []
    for name in ATLAS_AFFINITIES:
        xy = embed(aff[name])
        arrangements = {
            "territories": territory_layout(xy, cats["country"], cats["province"], grid)
        }
        if name in ATLAS_FREE_AFFINITIES:
            arrangements["free"] = correlation_layout(xy, grid)
        for arr, pos in arrangements.items():
            lname = f"{name}_{arr}"
            df = pd.DataFrame(
                {
                    "endpoint": info.index,
                    "country": cats["country"].to_numpy(),
                    "province": cats["province"].to_numpy(),
                    "row": pos[:, 0],
                    "col": pos[:, 1],
                }
            )
            df.to_csv(os.path.join(output_dir, f"17_layout_{lname}.csv"), index=False)
            layouts[lname] = df
            args = (pos, cats["country"], cats["province"], ATLAS_DECAY_MAX_DIST)
            rows.append(
                {
                    "layout": lname,
                    **layout_diagnostics(aff["spearman"], *args, prefix="rho_"),
                    **layout_diagnostics(
                        aff[ATLAS_PRIMARY_AFFINITY], *args, prefix="tail_"
                    ),
                    **contiguity_diagnostics(pos, cats["country"], cats["province"]),
                }
            )
    diag = pd.DataFrame(rows)
    diag.to_csv(os.path.join(output_dir, "17_layout_diagnostics.csv"), index=False)
    cols = [
        "layout",
        "rho_baseline",
        "rho_nb_all",
        "rho_mantel",
        "tail_baseline",
        "tail_nb_all",
        "tail_nb_within",
        "tail_nb_across",
        "tail_mantel",
        "contig_country",
        "contig_province",
    ]
    print(diag[cols].round(3).to_string(index=False))

    save_atlas_figures(layouts, diag, grid, output_dir)


if __name__ == "__main__":
    main()

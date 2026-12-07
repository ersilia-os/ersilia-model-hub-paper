"""Part B1 (trial) — why Chemical space renders flat, and graded alternatives for a molecule's value per cell.

Uses the SOMs already stored by step 18 (``21_som_cells_<model>.csv``), so the cells are unchanged; only the
value a molecule takes in each cell is varied:

    V0  current: share of the library farther from the cell weight than the molecule (percentile).
        Re-derived here and checked against ``21_percentiles.csv``.
    V1  relative proximity: exp(-(d_j^2 - d_min^2) / (2 h^2)), the Gaussian posterior over cells with the
        scale h = median distance between neighbouring cell weights (set by the map itself, no free
        parameter). Peak 1 at the best cell, always graded, blind to how far the molecule is.
    G   domain score: share of the library whose own nearest-cell distance exceeds the molecule's
        (1 = deep inside the reference space, 0 = farther out than almost everything).
    V3  V1 pulled towards the neutral value 0.5 by (1 - G): 0.5 + G * (V1 - 0.5). A molecule outside the space
        becomes flat neutral ground (no signal), one inside it keeps full relief.

Writes CSVs and lattice figures to ``tmp/19_trials/B1_values/``. Nothing canonical changes.

    python tools/chem_b1_values.py
"""

import os
import sys

import numpy as np
import pandas as pd
import stylia
from scipy.spatial import cKDTree

root = os.path.dirname(os.path.abspath(__file__))
sys.path.append(os.path.join(root, "..", "src"))

from atlas_som import closeness, joint_frame  # noqa: E402
from default import ATLAS_CHEM_LATTICE, ATLAS_CHEM_MODELS, ATLAS_CHEM_PROVINCES  # noqa: E402
from eval_projection import load_chem_blocks  # noqa: E402

# Format: print | Style: article (paper figure) - change with stylia.set_format() / stylia.set_style()
stylia.set_format("print")
stylia.set_style("article")

processed_dir = os.path.join(root, "..", "data", "processed")
atlas_dir = os.path.join(root, "..", "output", "21_molecule_atlas_maps")
out_dir = os.path.join(root, "..", "tmp", "19_trials", "B1_values")
os.makedirs(out_dir, exist_ok=True)

NAMES = ["MILTEFOSINE", "CIPROFLOXACIN", "ALBENDAZOLE", "FLUCONAZOLE", "RIFAMYCIN", "ARTESUNATE"]
SIDE = ATLAS_CHEM_LATTICE


def neighbour_scale(weights):
    """Median distance between lattice-neighbouring cell weights (the map's own length scale)."""
    w = weights.reshape(SIDE, SIDE, -1)
    d = np.concatenate([np.linalg.norm(w[1:] - w[:-1], axis=-1).ravel(), np.linalg.norm(w[:, 1:] - w[:, :-1], axis=-1).ravel()])
    return float(np.median(d))


def draw_lattice(ax, values, cmap):
    """One 8 x 8 lattice as coloured squares."""
    rgb = np.asarray(cmap.transform(values.ravel()))[:, :3].reshape(SIDE, SIDE, 3)
    ax.imshow(rgb, interpolation="nearest")
    ax.set_xticks([])
    ax.set_yticks([])
    stylia.label(ax, xlabel="", ylabel="")


def main():
    mols = pd.read_csv(os.path.join(atlas_dir, "21_molecules.csv")).set_index("name").loc[NAMES]
    stored = pd.read_csv(os.path.join(atlas_dir, "21_percentiles.csv"), index_col=0)
    rows, tables = [], {}
    for province, model in ATLAS_CHEM_PROVINCES:
        library, blocks = load_chem_blocks(processed_dir, {model: ATLAS_CHEM_MODELS[model]})
        xy = joint_frame([library[[x, y]].to_numpy(float) for _, x, y in blocks])
        cells = pd.read_csv(os.path.join(atlas_dir, f"21_som_cells_{model}.csv"))
        weights = cells[[c for c in cells.columns if c.startswith("weight_")]].to_numpy(float)
        pos = pd.Series(range(len(library)), index=library["key"])
        mxy = xy[pos.loc[list(mols["key"])].to_numpy()]
        dist, pct = closeness(weights, xy, mxy)
        names = [f"chem:{model}:{i}" for i in range(len(weights))]
        err = np.abs(pct - stored.loc[list(mols["key"]), names].to_numpy()).max()
        h = neighbour_scale(weights)
        lib_near = cKDTree(weights).query(xy)[0]
        d2 = dist**2
        v1 = np.exp(-(d2 - d2.min(axis=1, keepdims=True)) / (2 * h * h))
        dmin = dist.min(axis=1)
        g = np.array([(lib_near > d).mean() for d in dmin])
        v3 = 0.5 + g[:, None] * (v1 - 0.5)
        print(f"{province} ({model}): V0 re-derived, max |diff| vs stored {err:.2g}; h = {h:.3f}; library nearest-cell distance median {np.median(lib_near):.3f}")
        for i, n in enumerate(NAMES):
            rows.append(
                {
                    "province": province,
                    "molecule": n,
                    "nearest_cell_distance": dmin[i],
                    "domain_score_G": g[i],
                    "V0_min": pct[i].min(),
                    "V0_max": pct[i].max(),
                    "V0_cells_below_0.05": int((pct[i] < 0.05).sum()),
                    "V1_cells_above_0.5": int((v1[i] > 0.5).sum()),
                    "V3_min": v3[i].min(),
                    "V3_max": v3[i].max(),
                }
            )
        tables[province] = {"V0": pct, "V1": v1, "V3": v3, "G": g}
    summary = pd.DataFrame(rows)
    summary.to_csv(os.path.join(out_dir, "B1_summary.csv"), index=False)
    print()
    print(summary.round(3).to_string(index=False))

    # Lattice figure: rows = molecules, columns = provinces; one figure per value definition.
    for v in ("V0", "V1", "V3"):
        fig, axs = stylia.create_figure(len(NAMES), len(ATLAS_CHEM_PROVINCES))
        cm = stylia.FadingColormap("plum")
        cm.fit(np.array([0.0, 1.0]))
        for i in range(len(NAMES)):
            for province, _ in ATLAS_CHEM_PROVINCES:
                ax = axs.next()
                draw_lattice(ax, tables[province][v][i], cm)
        stylia.save_figure(os.path.join(out_dir, f"B1_lattices_{v}.png"))


if __name__ == "__main__":
    main()

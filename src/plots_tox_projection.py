"""Step 16 figures — reference-library projection coloured by predicted toxicity.

Reads ONLY the two small summary CSVs written by :func:`eval_tox_projection.run_all` — never the
step-08 property matrix or the eos1klk coordinate table. One :class:`GridPlot` small-multiples
figure: one panel per selected toxicity endpoint, silver background = full-library density,
overlay = that endpoint's ``PROJECTION_TOP_N`` most toxic compounds (a rank cutoff, never a score
threshold), coloured by their own density on step 13's scale (2026-12-07, user-directed) with step
15's vertical density key to the right of the grid, all on the same :data:`default.TOX_PROJECTION_METHOD` layout used by step 13's
pathogen figures, so the two are directly comparable.
"""

import os

import matplotlib.colors as mcolors
import numpy as np
import pandas as pd
import stylia as st

from default import PROJECTION_TOP_N, TOX_PROJECTION_METHOD
from plotting_base import GridPlot
from plotting_utils import merge_figure_cells, sequential_cmap
from plots_projection import _grid_extent, _pivot, density_scatter, place_density_key

BACKGROUND_CMAP = sequential_cmap("silver")
POINT_SIZE = 4

#: 24 endpoints over 6 columns → a 4x6-cell footprint, i.e. the full 180 mm print width at the
#: same ~30x30 mm panel size as step 13's pathogen grid.
GRID_COLS = 6


class ToxicityProjectionGridPlot(GridPlot):
    """One panel per endpoint, all sharing one projection layout and background.

    Every panel carries the same silver full-library density — step 13's grid, reused by steps 14,
    13 and 14 — so panels are comparable across all four families at a glance. The overlay is the
    endpoint's top-N points only, never a continuous score, so no colour scale is needed, just the
    one marker key.

    Despite the name this class is **family-agnostic** and is also used by step 11's physchem
    panels; ``name`` and ``legend_label`` are the only things that differ between callers.
    """

    def __init__(self, method, background, top_n_table, endpoints, top_n=PROJECTION_TOP_N,
                 cols=GRID_COLS, name=None, legend_label=None):
        n_bins = int(max(background["bin_i"].max(), background["bin_j"].max()) + 1) \
            if len(background) else 0
        self.bg_arr = _pivot(background, "n_compounds", n_bins) if n_bins else None
        self._bg_extent = _grid_extent(background) if n_bins else None
        bg_vmax = float(np.nanpercentile(self.bg_arr, 99)) if self.bg_arr is not None else 1.0
        self._bg_norm = mcolors.Normalize(vmin=0.0, vmax=bg_vmax or 1.0)

        items = []
        for r in endpoints.itertuples():
            g = top_n_table[top_n_table["endpoint"] == r.endpoint] \
                if len(top_n_table) else top_n_table
            items.append({
                "column_name": r.column_name, "model_id": r.model_id,
                "x": g[f"{method}_x"].to_numpy() if len(g) else np.array([]),
                "y": g[f"{method}_y"].to_numpy() if len(g) else np.array([]),
            })

        self.build_grid(items, cols=cols,
                        name=name or f"16_{method}_top{top_n}_toxicity",
                        panel_fn=self._panel, edge_xlabel=f"{method.upper()} 1",
                        edge_ylabel=f"{method.upper()} 2")
        if self.is_available:
            # The grid is full (24 endpoints over 6 columns), so the key goes beside it, to the
            # right, centred on the grid's height; the page is that much wider.
            self.fig.tight_layout()  # the grid as saved, so the key is placed against it
            grid = [a.get_position() for a in self.fig.axes]
            w_in, h_in = self.fig.get_size_inches()
            left_in = max(b.x1 for b in grid) * w_in + 0.1
            centre_in = (min(b.y0 for b in grid) + max(b.y1 for b in grid)) / 2 * h_in
            place_density_key(self.fig, left_in, centre_in,
                              caption=legend_label or f"Top {top_n}\nmost toxic")

    def _panel(self, ax, item, color, xlabel, ylabel):
        if self.bg_arr is not None:
            ax.imshow(self.bg_arr.T, origin="lower", cmap=BACKGROUND_CMAP, norm=self._bg_norm,
                      extent=self._bg_extent, aspect="auto")
        density_scatter(ax, item["x"], item["y"], size=POINT_SIZE)
        ax.set_xticks([])
        ax.set_yticks([])
        # Endpoint name over its model ID: several endpoints measure overlapping biology from
        # different models (two HepG2 readouts, three cytotoxicity readouts), so the panel is only
        # unambiguous with the provenance shown.
        ax.text(0.03, 0.95, item["column_name"], transform=ax.transAxes,
                ha="left", va="top", fontsize=st.FONTSIZE_SMALL)
        ax.text(0.03, 0.82, item["model_id"], transform=ax.transAxes,
                ha="left", va="top", fontsize=st.FONTSIZE_SMALL, alpha=0.6)
        st.label(ax, xlabel=xlabel, ylabel=ylabel)


# --------------------------------------------------------------------------- #
# Entry point                                                                  #
# --------------------------------------------------------------------------- #
def _read(output_dir, fname, **kw):
    path = os.path.join(output_dir, fname)
    return pd.read_csv(path, **kw) if os.path.exists(path) else pd.DataFrame()


def save_tox_projection_figures(output_dir, endpoints, background_path,
                                method=TOX_PROJECTION_METHOD, top_n=PROJECTION_TOP_N):
    """Build the step-16 toxicity figure and record its footprint in ``figure_cells.json``.

    ``background_path`` is step 13's ``13_{method}_background.csv`` — the same full-library density
    grid the pathogen (step 13) and abx (step 14) panels sit on, reused rather than recomputed so all
    three families are directly comparable.
    """
    background = pd.read_csv(background_path) if os.path.exists(background_path) else pd.DataFrame()
    top_n_table = _read(output_dir, f"16_top{top_n}_per_endpoint.csv")
    footprints = {}
    plot = ToxicityProjectionGridPlot(method, background, top_n_table, endpoints, top_n=top_n)
    if plot.is_available:
        plot.save(output_dir)
        footprints[plot.name] = list(plot.cells)
        print(f"  figure: {plot.name}")
    else:
        print(f"  [skip figure] 16_{method}_top{top_n}_toxicity: insufficient data")
    merge_figure_cells(output_dir, footprints)

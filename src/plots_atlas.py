"""Step 17 figures — the endpoints atlas: category map per layout, key, and |rho| decay.

Reads only the small summary tables written by ``scripts/17_molecule_atlas_map.py``
(``17_layout_*.csv`` and ``17_layout_diagnostics.csv``), never the 105k-row correlations file.
"""

import os

import numpy as np
import pandas as pd
import stylia as st

from default import ATLAS_DECAY_MAX_DIST
from plotting_base import BasePlot
from plotting_colors import _CATEGORICAL_HUES as HUES
from plotting_colors import REFERENCE_LINE, hue, shades
from plotting_utils import merge_figure_cells

#: Colour of cells that hold no endpoint (the grid has a few spare cells).
EMPTY_CELL = (1.0, 1.0, 1.0)


#: Fixed hue per country, so adding a country never shifts the hues of the others.
COUNTRY_HUES = {
    "ADMET": "cobalt",
    "Antibacterial": "crimson",
    "Antifungal": "lime",
    "Antiparasitic": "tangerine",
    "Bacterial permeability and accumulation": "turquoise",
    "Chemical space": "periwinkle",
    "Drug-likeness and synthesis": "amber",
    "Antibiotic classes": "fuchsia",
}


def category_colors(layout):
    """Colour per ``(country, province)``: one hue per country, a lighter shade per province.

    ``Unassigned`` is grey. Known countries keep their hue from ``COUNTRY_HUES``; any new country
    takes the next unused hue, so colours are stable across every map.
    """
    countries = sorted(set(layout["country"]) - {"Unassigned"})
    spare = iter(h for h in HUES if h not in COUNTRY_HUES.values())
    out = {}
    for country in countries:
        hue_name = COUNTRY_HUES.get(country) or next(spare)
        provs = sorted(
            set(layout.loc[layout["country"] == country, "province"].fillna(""))
        )
        for prov, col in zip(provs, shades(hue_name, len(provs))):
            out[(country, prov)] = col
    for prov in set(
        layout.loc[layout["country"] == "Unassigned", "province"].fillna("")
    ):
        out[("Unassigned", prov)] = REFERENCE_LINE
    return out


class CategoryMapPlot(BasePlot):
    """Grid of endpoints coloured by category (the 'countries' of the atlas)."""

    def __init__(self, layout, colors, name, grid, ax=None, cells=(3, 3)):
        BasePlot.__init__(self, ax=ax, cells=cells)
        self.name = f"17_category_map_{name}"
        self.is_available = len(layout) > 0
        img = np.ones((grid, grid, 3))
        from matplotlib.colors import to_rgb

        for r, c, k in zip(
            layout["row"],
            layout["col"],
            zip(layout["country"], layout["province"].fillna("")),
        ):
            img[r, c] = to_rgb(colors[k])
        self.ax.imshow(img, interpolation="nearest")
        self.ax.set_xticks([])
        self.ax.set_yticks([])
        self.label(xlabel="", ylabel="")


class CategoryKeyPlot(BasePlot):
    """Key for the category map: one swatch per category with its endpoint count."""

    def __init__(self, counts, colors, ax=None, cells=(4, 3)):
        BasePlot.__init__(self, ax=ax, cells=cells)
        self.name = "17_category_key"
        self.is_available = len(counts) > 0
        self.ax.set_axis_off()
        labels = {
            (f"{c}: {p}" if p else c) + f" ({v})": colors[(c, p)]
            for (c, p), v in counts.items()
        }
        self.legend(labels, loc="center left")


class DecayPlot(BasePlot):
    """|rho| lift over background versus grid distance, one line per layout."""

    def __init__(self, diagnostics, ax=None, cells=(2, 3)):
        BasePlot.__init__(self, ax=ax, cells=cells)
        self.name = "17_layout_decay"
        self.is_available = len(diagnostics) > 0
        dists = np.arange(1, ATLAS_DECAY_MAX_DIST + 1)
        ws = list(diagnostics["layout"])
        tones = [hue("cobalt", lighten=t) for t in np.linspace(1.0, 0.45, len(ws))]
        for (_, row), col in zip(diagnostics.iterrows(), tones):
            self.ax.plot(
                dists,
                [row[f"tail_lift_d{d}"] for d in dists],
                color=col,
                label=row["layout"],
            )
        self.ref_line(1.0, axis="y")
        self.ax.legend(fontsize=st.FONTSIZE_SMALL, frameon=False)
        self.label(xlabel="Grid distance (cells)", ylabel="Tail affinity / background")


def save_atlas_figures(layouts, diagnostics, grid, output_dir):
    """Save the atlas figures (PNG + PDF) and merge their footprints into ``figure_cells.json``.

    Parameters
    ----------
    layouts : dict
        ``{layout name: DataFrame(endpoint, country, province, row, col)}``.
    diagnostics : pandas.DataFrame
        One row per layout, with ``layout`` and ``lift_d1..lift_dN``.
    grid : int
        Grid side.
    output_dir : str
        Destination folder (``png/`` and ``pdf/`` created inside).
    """
    first = next(iter(layouts.values()))
    colors = category_colors(first)
    keys = zip(first["country"], first["province"].fillna(""))
    counts = dict(sorted(pd.Series(list(keys)).value_counts().items()))
    plots = [CategoryMapPlot(df, colors, name, grid) for name, df in layouts.items()]
    plots += [CategoryKeyPlot(counts, colors)]
    if len(diagnostics):
        plots.append(DecayPlot(diagnostics))
    footprints = {}
    for p in plots:
        if p.is_available:
            p.save(output_dir)
            footprints[p.name] = list(p.cells)
    os.makedirs(output_dir, exist_ok=True)
    merge_figure_cells(output_dir, footprints)

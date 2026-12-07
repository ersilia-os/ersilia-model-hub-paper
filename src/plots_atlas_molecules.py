"""Step 21 figures — one molecule drawn on the endpoints atlas, cells coloured by percentile.

Reads only the small tables written by ``scripts/21_molecule_atlas_maps.py`` (the territory layout
and the molecule x endpoint percentile table), never the 1.35M-row score matrix.

Colour: blue = low percentile, white = median, red = high, as in the earlier molecular maps. Cells
with no value (endpoints not in the score matrix, PCA components) are light grey.
"""

import numpy as np
from matplotlib.colors import LinearSegmentedColormap, to_rgb

from plotting_base import BasePlot
from plotting_colors import ATLAS_NO_VALUE, hue

#: Percentile colour ramp (diverging), built from the project palette.
PERCENTILE_CMAP = LinearSegmentedColormap.from_list(
    "percentile", [hue("cobalt"), "white", hue("crimson")]
)
NO_VALUE = to_rgb(ATLAS_NO_VALUE)


def percentile_image(layout, pct, grid):
    """RGB image (grid x grid) of the atlas: percentile colour per endpoint, grey if no value."""
    img = np.ones((grid, grid, 3))
    for r, c, e in zip(layout["row"], layout["col"], layout["endpoint"]):
        v = pct.get(e, np.nan)
        img[r, c] = NO_VALUE if np.isnan(v) else PERCENTILE_CMAP(v)[:3]
    return img


class MoleculeMapPlot(BasePlot):
    """The atlas coloured by one molecule's percentiles."""

    def __init__(self, layout, pct, name, grid, ax=None, cells=(3, 3)):
        BasePlot.__init__(self, ax=ax, cells=cells)
        self.name = name
        self.is_available = len(layout) > 0
        self.ax.imshow(percentile_image(layout, pct, grid), interpolation="nearest")
        self.ax.set_xticks([])
        self.ax.set_yticks([])
        self.label(xlabel="", ylabel="")


class PercentileKeyPlot(BasePlot):
    """Colour key: the percentile ramp plus the 'no value' swatch."""

    def __init__(self, ax=None, cells=(1, 3)):
        BasePlot.__init__(self, ax=ax, cells=cells)
        self.name = "21_percentile_key"
        ramp = PERCENTILE_CMAP(np.linspace(0, 1, 256))[None, :, :3]
        self.ax.imshow(ramp, aspect="auto", extent=(0, 100, 0, 1))
        self.ax.set_yticks([])
        self.ax.set_xticks([0, 50, 100])
        self.label(xlabel="Percentile against the reference library", ylabel="")

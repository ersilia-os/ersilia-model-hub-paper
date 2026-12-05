"""Step 12b figures — one antibiotic-class scaffold motif per file.

The drawing follows the molecule-auditing skill's ``svg_for()`` recipe (ersilia-skills,
``skills/molecule-auditing/scripts/make_visualizer.py``): CoordGen 2D coordinates,
``bondLineWidth = 1``, ``clearBackground = False`` and ``PrepareAndDrawMolecule``. The only
additions, both user-directed: all atoms black (``useBWAtomPalette``), and R-group dummies
(``[*:n]``) labelled ``R<sub>n</sub>``.

Every motif is drawn at ONE shared scale (pixels per 2D-coordinate unit), so bonds and atom labels
have the same size in every file. The scale is the largest one at which every motif still fits its
panel, measured by letting RDKit fit each motif on its own first.

RDKit draws the motif as a raster image, which is placed in a :class:`plotting_base.BasePlot` axes
so the figure is saved like every other figure in the repo (PNG + PDF). The PDF therefore holds the
structure as a high-resolution raster, not as vector paths (user-directed: keeps the exact RDKit
look of the skill).
"""

import io
import math

import matplotlib.image as mpimg
from rdkit import Chem
from rdkit.Chem import rdCoordGen
from rdkit.Chem.Draw import rdMolDraw2D

from plotting_base import CELL_MM, BasePlot
from plotting_utils import merge_figure_cells

#: Footprint on the 3 cm grid: one cell (30 x 30 mm).
CELLS = (1, 1)
#: Resolution the RDKit image is rendered at; matches BasePlot.save's 600 dpi PNG.
DPI = 600
#: Panel width (px) at which the skill's ``bondLineWidth = 1`` is defined (``svg_for`` draws 250 x 180).
SKILL_PANEL_PX = 250
#: The skill's bond line width, in px at :data:`SKILL_PANEL_PX`.
SKILL_BOND_LINE_WIDTH = 1


def panel_px(cells=CELLS, dpi=DPI):
    """Pixel size ``(width, height)`` of a panel of ``cells = (rows, cols)`` at ``dpi``."""
    rows, cols = cells
    per_cell = CELL_MM / 25.4 * dpi
    return round(cols * per_cell), round(rows * per_cell)


def motif_mol(smiles):
    """Molecule for a motif SMILES, with R-group labels and CoordGen 2D coordinates.

    Parameters
    ----------
    smiles : str
        Motif SMILES; attachment points are numbered dummies (``[*:1]``, ``[*:2]``, ...).

    Returns
    -------
    rdkit.Chem.Mol
        Molecule with 2D coordinates; dummies carry an ``R<sub>n</sub>`` atom label.

    Raises
    ------
    ValueError
        If the SMILES cannot be parsed.
    """
    mol = Chem.MolFromSmiles(smiles)
    if mol is None:
        raise ValueError(f"Unparsable motif SMILES: {smiles}")
    for atom in mol.GetAtoms():
        if atom.GetAtomicNum() == 0:
            atom.SetProp("atomLabel", f"R<sub>{atom.GetAtomMapNum()}</sub>")
            atom.SetAtomMapNum(0)
    rdCoordGen.AddCoords(mol)
    return mol


def _drawer(width, height, px_per_unit=None):
    """Cairo drawer with the skill's options, scaled from its 250 px panel to ``width``."""
    d = rdMolDraw2D.MolDraw2DCairo(width, height)
    o = d.drawOptions()
    o.clearBackground = False
    o.bondLineWidth = SKILL_BOND_LINE_WIDTH * width / SKILL_PANEL_PX
    o.useBWAtomPalette()
    # Labels must grow with the drawing scale like they do at the skill's panel size; RDKit's
    # default 40 px cap would otherwise shrink them, relative to bonds, at 600 dpi.
    o.maxFontSize = -1
    if px_per_unit is not None:
        o.fixedBondLength = px_per_unit  # RDKit: pixels per 2D-coordinate unit
    return d


def _px_per_unit(mol, drawer):
    """Measured drawing scale (px per coordinate unit) of ``mol`` after it was drawn."""
    conf = mol.GetConformer()
    bond = mol.GetBondWithIdx(0)
    i, j = bond.GetBeginAtomIdx(), bond.GetEndAtomIdx()
    units = (conf.GetAtomPosition(i) - conf.GetAtomPosition(j)).Length()
    pi, pj = drawer.GetDrawCoords(i), drawer.GetDrawCoords(j)
    return math.hypot(pi.x - pj.x, pi.y - pj.y) / units


def draw_motif(mol, width, height, px_per_unit=None):
    """Draw ``mol`` with the skill recipe; return ``(RGB image array, measured px per unit)``.

    The transparent RDKit drawing (``clearBackground = False``) is flattened onto white.
    """
    d = _drawer(width, height, px_per_unit)
    rdMolDraw2D.PrepareAndDrawMolecule(d, mol)
    d.FinishDrawing()
    scale = _px_per_unit(mol, d)
    rgba = mpimg.imread(
        io.BytesIO(d.GetDrawingText()), format="png"
    )  # floats in [0, 1]
    alpha = rgba[..., 3:4]
    rgb = rgba[..., :3] * alpha + (1.0 - alpha)  # flatten onto white
    return rgb, scale


def shared_scale(mols, width, height):
    """Largest common scale (px per unit) at which every molecule fits a ``width x height`` panel.

    Each molecule is first fitted on its own by RDKit; the smallest of those fit scales is the one
    every molecule can share.
    """
    return min(draw_motif(m, width, height)[1] for m in mols)


class AbxClassMotifPlot(BasePlot):
    """One class motif as a standalone figure (no axes, no title, no legend).

    Parameters
    ----------
    image : numpy.ndarray
        RGB image of the motif (floats in [0, 1]), from :func:`draw_motif`.
    name : str
        File stem used by :meth:`BasePlot.save`.
    ax : matplotlib Axes or None
        See :class:`plotting_base.BasePlot`.
    cells : tuple(int, int)
        Footprint on the 3 cm grid.
    """

    def __init__(self, image, name, ax=None, cells=CELLS):
        super().__init__(ax=ax, cells=cells)
        self.name = name
        self.ax.imshow(image, interpolation="antialiased")
        self.ax.set_axis_off()


def save_motif_figures(output_dir, scaffolds, prefix, cells=CELLS):
    """Draw every class motif at one shared scale and save one figure per class.

    Parameters
    ----------
    output_dir : str
        Step output directory; figures go to its ``png/`` and ``pdf/`` subfolders.
    scaffolds : pandas.DataFrame
        Rows of ``config/abx_class_scaffolds.csv`` (needs ``class`` and ``smiles``).
    prefix : str
        File-name prefix, e.g. ``"12b"`` -> ``12b_<class>.png``.
    cells : tuple(int, int)
        Footprint of each figure.

    Returns
    -------
    tuple(float, pandas.DataFrame)
        The shared scale (px per unit at :data:`DPI`) and a per-class table with the measured scale
        of each drawing (equal to the shared scale when every motif fits).
    """
    import pandas as pd

    width, height = panel_px(cells)
    mols = [motif_mol(s) for s in scaffolds["smiles"]]
    scale = shared_scale(mols, width, height)
    footprints, rows = {}, []
    for cls, mol in zip(scaffolds["class"], mols):
        image, measured = draw_motif(mol, width, height, px_per_unit=scale)
        plot = AbxClassMotifPlot(image, name=f"{prefix}_{cls}", cells=cells)
        plot.save(output_dir)
        footprints[plot.name] = list(cells)
        rows.append({"class": cls, "px_per_unit": round(measured, 3)})
    merge_figure_cells(output_dir, footprints)
    return scale, pd.DataFrame(rows)

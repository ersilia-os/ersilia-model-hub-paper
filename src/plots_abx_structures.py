"""Step 15 figures — one antibiotic-class scaffold motif per file.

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
    """Draw ``mol`` with the skill recipe; return ``(RGBA image array, measured px per unit)``.

    The RDKit drawing keeps its transparent background (``clearBackground = False``; 2026-12-07,
    user-directed: step 15's files are saved transparent, no longer flattened onto white).
    """
    d = _drawer(width, height, px_per_unit)
    rdMolDraw2D.PrepareAndDrawMolecule(d, mol)
    d.FinishDrawing()
    scale = _px_per_unit(mol, d)
    rgba = mpimg.imread(
        io.BytesIO(d.GetDrawingText()), format="png"
    )  # floats in [0, 1]
    return rgba, scale


def shared_scale(mols, width, height):
    """Largest common scale (px per unit) at which every molecule fits a ``width x height`` panel.

    Each molecule is first fitted on its own by RDKit; the smallest of those fit scales is the one
    every molecule can share.
    """
    return min(draw_motif(m, width, height)[1] for m in mols)


#: White margin kept around a motif when its file is cropped to the drawing, mm.
CROP_MARGIN_MM = 0.5


def crop_to_drawing(image, margin_mm=CROP_MARGIN_MM, dpi=DPI):
    """``image`` cut to the drawn pixels plus ``margin_mm`` of white on every side.

    The drawing scale is untouched, so cropped motifs keep their relative sizes.
    """
    # Drawn pixels: opaque enough in an RGBA image, dark enough in an RGB one.
    ink = image[..., 3] > 0.02 if image.shape[2] == 4 else (image < 0.98).any(axis=2)
    rows, cols = ink.any(axis=1).nonzero()[0], ink.any(axis=0).nonzero()[0]
    if not len(rows):
        return image
    m = round(margin_mm / 25.4 * dpi)
    r0, r1 = max(rows[0] - m, 0), min(rows[-1] + m + 1, image.shape[0])
    c0, c1 = max(cols[0] - m, 0), min(cols[-1] + m + 1, image.shape[1])
    return image[r0:r1, c0:c1]


class AbxClassMotifPlot(BasePlot):
    """One class motif as a standalone figure (no axes, no title, no legend).

    The page is the image's own size at :data:`DPI` (2026-12-07, user-directed: the files are cropped
    to the drawing, not a fixed 30 x 30 mm panel), so one image pixel is one saved pixel.

    Parameters
    ----------
    image : numpy.ndarray
        RGBA image of the motif (floats in [0, 1]), from :func:`draw_motif`.
    name : str
        File stem used by :meth:`BasePlot.save`.
    ax : matplotlib Axes or None
        See :class:`plotting_base.BasePlot`.
    cells : tuple(int, int)
        Footprint on the 3 cm grid.
    """

    fixed_page = True
    transparent = True

    def __init__(self, image, name, ax=None, cells=CELLS):
        h_px, w_px = image.shape[:2]
        w_mm, h_mm = w_px / DPI * 25.4, h_px / DPI * 25.4
        super().__init__(ax=ax, cells=(h_mm / CELL_MM, w_mm / CELL_MM))
        self.name = name
        self.fig.set_layout_engine("none")
        self.fig.set_size_inches(w_px / DPI, h_px / DPI)
        self.ax.set_position([0, 0, 1, 1])
        self.ax.imshow(image, interpolation="none", aspect="auto")
        self.ax.set_axis_off()


def save_motif_figures(output_dir, scaffolds, prefix, cells=CELLS, numbers=None):
    """Draw every class motif at one shared scale and save one figure per class.

    Parameters
    ----------
    output_dir : str
        Step output directory; figures go to its ``png/`` and ``pdf/`` subfolders.
    scaffolds : pandas.DataFrame
        Rows of ``config/abx_class_scaffolds.csv`` (needs ``class`` and ``smiles``).
    prefix : str
        File-name prefix, e.g. ``"15"`` -> ``15_<class>.png``.
    cells : tuple(int, int)
        Footprint of each figure.
    numbers : dict or None
        Class -> number put in the file name, ``<prefix>_<NN>_<class>`` (2026-12-07, user-directed:
        step 14's row number, so the files sort in the bubble grid's order). ``None`` keeps
        ``<prefix>_<class>``.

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
        stem = f"{prefix}_{numbers[cls]:02d}_{cls}" if numbers else f"{prefix}_{cls}"
        plot = AbxClassMotifPlot(crop_to_drawing(image), name=stem)
        plot.save(output_dir)
        footprints[plot.name] = [round(v, 3) for v in plot.cells]
        rows.append({"class": cls, "px_per_unit": round(measured, 3)})
    merge_figure_cells(output_dir, footprints)
    return scale, pd.DataFrame(rows)


#: The row of motifs under step 14's bubble grid (2026-12-07, user-directed): at most 100 mm long and
#: 15 mm tall, the motifs in step 14's column order, each turned to whatever angle lets the whole row
#: be drawn largest. Atom labels stay upright (RDKit turns the coordinates, not the text).
ROW_MAX_MM = (100.0, 15.0)
#: Angles tried for each motif, degrees.
ROW_ANGLES = tuple(range(0, 180, 15))
#: Least gap between two motifs (on top of each one's own crop margin), mm.
ROW_MIN_GAP_MM = 1.0
#: Canvas each turned motif is drawn on before cropping, px; large enough that none is clipped.
ROW_CANVAS_PX = 1800


def turned_motif(mol, px_per_unit, angle):
    """``mol`` drawn at ``px_per_unit`` (as the single files) turned by ``angle`` degrees, cropped."""
    d = _drawer(ROW_CANVAS_PX, ROW_CANVAS_PX, px_per_unit)
    d.drawOptions().rotate = float(angle)
    rdMolDraw2D.PrepareAndDrawMolecule(d, mol)
    d.FinishDrawing()
    return crop_to_drawing(mpimg.imread(io.BytesIO(d.GetDrawingText()), format="png"))


def plan_row(candidates, max_mm=ROW_MAX_MM, min_gap_mm=ROW_MIN_GAP_MM):
    """Largest common scale and one angle per motif for the row.

    ``candidates[i]`` maps an angle to motif ``i``'s cropped ``(width, height)`` in mm at scale 1. At a
    given scale each motif takes its narrowest angle whose height fits; the scale is the largest (by
    bisection) at which the row, with ``min_gap_mm`` between motifs, fits ``max_mm``.

    Returns
    -------
    tuple(float, list)
        The scale and the chosen angle per motif.
    """
    W, H = max_mm
    budget = W - min_gap_mm * (len(candidates) - 1)

    def choose(scale):
        angles, total = [], 0.0
        for cand in candidates:
            fitting = [(w, a) for a, (w, h) in cand.items() if h * scale <= H]
            if not fitting:
                return None
            w, a = min(fitting)
            angles.append(a)
            total += w * scale
        return angles if total <= budget else None

    lo, hi = 0.01, 2.0
    for _ in range(50):
        mid = (lo + hi) / 2
        lo, hi = (mid, hi) if choose(mid) is not None else (lo, mid)
    return lo, choose(lo)


class AbxMotifRowPlot(BasePlot):
    """Motifs in one horizontal row on a fixed page (see :data:`ROW_MAX_MM`).

    The motifs keep one shared scale, centred on one horizontal line; the gaps between them are
    equal and the first and last touch the page's left and right edges. The page is as tall as the
    tallest motif.

    Parameters
    ----------
    images : list of numpy.ndarray
        Cropped motif images at :data:`DPI`, already turned, in row order.
    scale : float
        Factor applied to every image (from :func:`plan_row`).
    name : str
        File stem used by :meth:`BasePlot.save`.
    width_mm : float
        Page width.
    """

    fixed_page = True
    transparent = True

    def __init__(self, images, scale, name, width_mm=ROW_MAX_MM[0]):
        sizes = [(im.shape[1] / DPI * 25.4 * scale, im.shape[0] / DPI * 25.4 * scale)
                 for im in images]
        h_mm = max(h for _, h in sizes)
        super().__init__(cells=(h_mm / CELL_MM, width_mm / CELL_MM))
        self.name = name
        fig = self.fig
        fig.set_layout_engine("none")
        fig.set_size_inches(width_mm / 25.4, h_mm / 25.4)
        self.ax.remove()
        gap = (width_mm - sum(w for w, _ in sizes)) / max(len(sizes) - 1, 1)
        x = 0.0
        for im, (w, h) in zip(images, sizes):
            ax = fig.add_axes([x / width_mm, (h_mm - h) / 2 / h_mm, w / width_mm, h / h_mm])
            ax.imshow(im, interpolation="antialiased", aspect="auto")
            ax.set_axis_off()
            x += w + gap
        self.ax = fig.axes[0]
        self.page_mm, self.gap_mm = (width_mm, h_mm), gap


def draw_motif_row(scaffolds, classes, max_mm=ROW_MAX_MM):
    """Turned, cropped images of ``classes`` (in that order) for one row, and the row's scale.

    Returns ``(images, scale, angles)``: the images at :data:`DPI` and scale 1, the common factor to
    draw them at (from :func:`plan_row`), and the angle each motif was turned by.
    """
    width, height = panel_px(CELLS)
    smiles = scaffolds.set_index("class")["smiles"]
    all_mols = [motif_mol(s) for s in scaffolds["smiles"]]
    px_per_unit = shared_scale(all_mols, width, height)  # the single files' scale
    mols = [motif_mol(smiles[c]) for c in classes]
    drawn = [{a: turned_motif(m, px_per_unit, a) for a in ROW_ANGLES} for m in mols]
    candidates = [{a: (im.shape[1] / DPI * 25.4, im.shape[0] / DPI * 25.4) for a, im in d.items()}
                  for d in drawn]
    scale, angles = plan_row(candidates, max_mm)
    images = [d[a] for d, a in zip(drawn, angles)]
    return images, scale, dict(zip(classes, angles))


def save_motif_row(output_dir, scaffolds, classes, name, max_mm=ROW_MAX_MM):
    """Draw ``classes`` (in that order) as one row and save it.

    Returns ``(plot, angles)``: the saved plot and the angle each motif was turned by.
    """
    images, scale, angles = draw_motif_row(scaffolds, classes, max_mm)
    plot = AbxMotifRowPlot(images, scale, name, width_mm=max_mm[0])
    plot.save(output_dir)
    merge_figure_cells(output_dir, {plot.name: [round(v, 3) for v in plot.cells]})
    plot.scale = scale
    return plot, angles


#: Bubble grid with the motif row above it (2026-12-07, user-directed): step 14's bubble figure
#: unchanged, the row centred over the whole bubble page (so it overhangs both ends equally), each motif joined to the top
#: of its class column by figure 19's leader line (thin silver S-curve). Height of the band the lines
#: cross between the row and the grid, mm (8 until 2026-12-07, user-directed: shorter lines).
LINK_BAND_MM = 4.0


def save_bubbles_with_motifs(output_dir, odds_ratio, p_value, pathogens, scaffolds, classes, name,
                             max_mm=ROW_MAX_MM, band_mm=LINK_BAND_MM):
    """Step 14's bubble figure with the motif row for ``classes`` above it, linked to their columns.

    ``odds_ratio`` / ``p_value`` / ``pathogens`` are what step 14 passes to
    :func:`plots_abx_enrichment.save_enrichment_bubble_figure`; ``classes`` must be among the
    odds-ratio rows and are placed in that order. Returns the saved plot.
    """
    from matplotlib.patches import PathPatch
    from matplotlib.path import Path

    from plots_abx_enrichment import AbxEnrichmentBubblePlot
    from plots_eosquality_training import LEADER_WIDTH
    from plotting_colors import REFERENCE_LINE

    order = [c for c in odds_ratio.index if c in classes]
    images, scale, _ = draw_motif_row(scaffolds, order, max_mm)

    plot = AbxEnrichmentBubblePlot(odds_ratio, p_value, pathogens, name=name)
    plot._fix_frame()  # the bubble page exactly as step 14 saves it
    fig, ax = plot.fig, plot.ax
    w_in, h_in = fig.get_size_inches()
    # The bubble figure's ink, from a 600 dpi render made while its axes still follow their layout:
    # matplotlib's tight box carries padding round some text that does not print (~0.8 mm off).
    buf = io.BytesIO()
    fig.savefig(buf, format="png", dpi=DPI)
    drawn = mpimg.imread(io.BytesIO(buf.getvalue()))
    ink_cols = ((drawn[..., :3] < 0.9).any(axis=2) & (drawn[..., 3] > 0.5)).any(axis=0).nonzero()[0]
    boxes = {a: a.get_position() for a in fig.axes}
    for a in fig.axes:
        a.set_axes_locator(None)  # positions are set by hand from here on
    frame = boxes[ax]
    frame_x0, frame_x1 = frame.x0 * w_in, frame.x1 * w_in
    frame_top = frame.y1 * h_in
    col_x = [frame_x0 + (j + 0.5) / odds_ratio.shape[0] * (frame_x1 - frame_x0)
             for j in range(odds_ratio.shape[0])]  # pathogens are rows: classes are the columns

    mm = 1 / 25.4
    sizes = [(im.shape[1] / DPI * scale, im.shape[0] / DPI * scale) for im in images]  # inches
    row_w, row_h = max_mm[0] * mm, max(h for _, h in sizes)
    # Centred on everything the bubble figure draws (pathogen names to colour-bar label; the ink
    # measured above), not on the grid or the page, so the row overhangs the names on the left as far
    # as the colour-bar label on the right (2026-12-07, user-directed).
    row_x0 = (ink_cols[0] + ink_cols[-1] + 1) / 2 / DPI - row_w / 2
    left = min(0.0, row_x0)
    new_w = max(w_in, row_x0 + row_w) - left
    row_y0 = frame_top + band_mm * mm  # bottom of the row band, inches from the page bottom
    new_h = max(h_in, row_y0 + row_h)
    fig.set_size_inches(new_w, new_h)
    for a, b in boxes.items():
        a.set_position([(b.x0 * w_in - left) / new_w, b.y0 * h_in / new_h,
                        b.width * w_in / new_w, b.height * h_in / new_h])

    gap = (row_w - sum(w for w, _ in sizes)) / max(len(sizes) - 1, 1)
    x = row_x0 - left
    for cls, im, (w, h) in zip(order, images, sizes):
        y0 = row_y0  # bottom-aligned on the band (not centred, as in the standalone row): short lines
        mol_ax = fig.add_axes([x / new_w, y0 / new_h, w / new_w, h / new_h])
        mol_ax.imshow(im, interpolation="antialiased", aspect="auto")
        mol_ax.set_axis_off()
        # Leader from the motif's bottom centre to the top of its column: an S-curve that leaves
        # and arrives vertically, as figure 19's leaders leave and reach horizontally.
        x_mol, y_mol = x + w / 2, y0
        x_col, y_col = col_x[list(odds_ratio.index).index(cls)] - left, frame_top
        ym = (y_mol + y_col) / 2
        fig.add_artist(PathPatch(
            Path([(x_mol / new_w, y_mol / new_h), (x_mol / new_w, ym / new_h),
                  (x_col / new_w, ym / new_h), (x_col / new_w, y_col / new_h)],
                 [Path.MOVETO, Path.CURVE4, Path.CURVE4, Path.CURVE4]),
            transform=fig.transFigure, facecolor="none", edgecolor=REFERENCE_LINE,
            linewidth=LEADER_WIDTH, capstyle="butt"))
        x += w + gap

    plot.fixed_page = True
    plot.save(output_dir)
    plot.page_mm = (new_w * 25.4, new_h * 25.4)
    plot.scale = scale
    return plot

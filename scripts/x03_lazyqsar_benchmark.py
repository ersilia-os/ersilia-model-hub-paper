"""LazyQSAR figure: the method scheme (a) above the benchmark results (b AUROC, c AUPR).

Panel a is drawn in the look of the Ersilia Model Hub infographic: light grey tiles, a coloured
square and underlined title per step (one stylia npg colour per step), italic names on thin tree
lines, and the flow drawn as coloured pipes ending in a funnel of selected compounds. Its content
(training data; fit: describe, select, learn, combine; predict: score) and the RDKit molecule
drawing come from make_figure.py in dante:/aloy/home/acomajuncosa/Ersilia/lazy-qsar/figure/.

Panels b and c plot the LazyQSAR benchmark results on 13 TDC benchmarks (AUROC / AUPR) against the
Polaris LeaderBoard Best, as in the plot built in merge_plot_results.py of the
ersilia-ml-benchmark companion repo, without its title and with npg colours that panel a does not
use (silver, periwinkle, fuchsia, softened to 70%). The LazyQSAR release is
set by LAZYQSAR_VERSION in src/default.py, which picks the results 00_download_data.py stages
(currently v3.9.0, polaris data source).

The two parts are joined as SVG (both 180 mm wide, stylia's print width) and converted to PDF and PNG
with rsvg-convert, so the whole figure stays vector.

Requires data/raw/lazyqsar_benchmark/all_results.csv and
data/raw/lazyqsar_benchmark/polaris_reference.csv (Polaris leaderboard best score and official metric
per benchmark, parsed from ersilia-ml-benchmark's src/common/defaults.py at a pinned commit). Both are
staged by 00_download_data.py; no companion repo is read.

Also requires `rsvg-convert` on the PATH (conda-forge `librsvg`, installed in the ersiliapaper env) and
the Arial fonts `Arial.ttf` and `Arial Bold.ttf` in ~/.fonts or ~/.local/share/fonts (not in the repo:
Arial is not an open font).

Output
------
    output/x03_lazyqsar_benchmark/Figure_SX.svg
    output/x03_lazyqsar_benchmark/Figure_SX.pdf
    output/x03_lazyqsar_benchmark/Figure_SX.png
"""

from __future__ import annotations

import io
import os
import re
import shutil
import subprocess

import matplotlib
import numpy as np
import pandas as pd
import stylia
from matplotlib.colors import to_hex
from matplotlib.lines import Line2D
from matplotlib.patches import Patch
from PIL import ImageFont
from rdkit import Chem
from rdkit.Chem.Draw import rdMolDraw2D

root = os.path.dirname(os.path.abspath(__file__))
repo_root = os.path.abspath(os.path.join(root, ".."))
data_csv = os.path.join(repo_root, "data", "raw", "lazyqsar_benchmark", "all_results.csv")
reference_csv = os.path.join(repo_root, "data", "raw", "lazyqsar_benchmark", "polaris_reference.csv")
output_dir = os.path.join(repo_root, "output", "x03_lazyqsar_benchmark")
os.makedirs(output_dir, exist_ok=True)
OUT_SVG = os.path.join(output_dir, "Figure_SX.svg")
OUT_PDF = os.path.join(output_dir, "Figure_SX.pdf")
OUT_PNG = os.path.join(output_dir, "Figure_SX.png")

for path in (data_csv, reference_csv):
    if not os.path.exists(path):
        raise FileNotFoundError(f"{path} not found — run 00_download_data.py first.")
if shutil.which("rsvg-convert") is None:
    raise RuntimeError("rsvg-convert not found: install librsvg (conda install -c conda-forge librsvg).")

FONT_DIRS = [os.path.expanduser("~/.fonts"), os.path.expanduser("~/.local/share/fonts")]


def find_font(file_name: str) -> str:
    """Return the path of a font file in FONT_DIRS; the scheme measures text with it."""
    for folder in FONT_DIRS:
        path = os.path.join(folder, file_name)
        if os.path.exists(path):
            return path
    raise FileNotFoundError(f"{file_name} not found in {' or '.join(FONT_DIRS)}.")


ARIAL_TTF = find_font("Arial.ttf")  # RDKit atom labels, text widths
ARIAL_BOLD_TTF = find_font("Arial Bold.ttf")

# =============================================================================
# Panel a: LazyQSAR scheme in the Ersilia infographic style
# =============================================================================


W, H = 1600, 542  # canvas px
PAGE_W_MM = 180  # stylia print width (Nature two-column); height follows the aspect ratio

# --------------------------------------------------------------------------- style
FONT = "Arial"

# Font sizes follow stylia's print format (stylia/vars.py): 5 / 6 / 8 pt, converted to canvas px.
# The px-per-pt factor depends on how much the scheme is scaled on the page, which is only known
# once panels b and c have been drawn (the scheme is fitted to their plot frames), so main() calls
# set_text_scale() before drawing the scheme. The values here, for a scheme exactly PAGE_W_MM wide,
# are only a starting point.
PX_PER_PT = W / (PAGE_W_MM / 25.4 * 72)
FS_SMALL = 5 * PX_PER_PT   # FONTSIZE_SMALL: captions, chips, small labels
FS_BODY = 6 * PX_PER_PT    # FONTSIZE: row names, box text, axis labels
FS_BIG = 8 * PX_PER_PT     # FONTSIZE_BIG: title, fit / predict, tile headers

# stylia "npg" palette (stylia/colors/colors.py, _NPG)
NPG = {
    "crimson": "#E63946", "tangerine": "#F4845F", "amber": "#FCBF49", "lime": "#6BBF59",
    "turquoise": "#2EC4B6", "cobalt": "#457B9D", "periwinkle": "#6C5CE7",
    "orchid": "#B05CC8", "fuchsia": "#E91E8C", "silver": "#A0A0A0",
}


def tint(hex_color: str, amount: float) -> str:
    """Mix a colour with white; amount = share of the colour kept."""
    r, g, b = (int(hex_color[i:i + 2], 16) for i in (1, 3, 5))
    mix = lambda c: round(255 - (255 - c) * amount)
    return f"#{mix(r):02x}{mix(g):02x}{mix(b):02x}"


INK = "#2C3E50"  # stylia off-black
LINE = "#8a93a0"
GREY = "#c9ced6"

# --------------------------------------------------------------------------- molecules
# Distinct scaffolds; indices are used below.
MOLECULES = [
    "CC1CCCCC1",                      # 0  methylcyclohexane
    "C1CCC2CCCCC2C1",                 # 1  decalin
    "C1CCC(C1)C1CCCCC1",              # 2  cyclopentyl-cyclohexane
    "CC(C)CC1CCCC1",                  # 3  isobutyl-cyclopentane
    "C1CCC(CC1)CCC1CCCC1",            # 4  cyclohexyl-ethyl-cyclopentane
    "C1CCC2(CC1)CCCC2",               # 5  spiro[4.5]decane
    "C1CCC2C(C1)CCC1CCCCC21",         # 6  perhydrophenanthrene
    "CC1CCC(C)C1",                    # 7  dimethylcyclopentane
    "CCC1CCCCCC1",                    # 8  ethylcycloheptane
    "C(C1CCCCC1)C1CCCC1",             # 9  cyclohexyl-methyl-cyclopentane
    "CC1CCC2CCCC2C1",                 # 10 methyl-hydrindane
    "CCCCC1CCCCC1",                   # 11 butylcyclohexane
    "CC1CCCCCC1",                     # 12 methylcycloheptane
    "CC1CCC(C)CC1",                   # 13 1,4-dimethylcyclohexane
    "C1CCC2(CC1)CCCCC2",              # 14 spiro[5.5]undecane
    "CCC1CCCCC1",                     # 15 ethylcyclohexane
    "C1CCC(C1)C1CCCC1",               # 16 bicyclopentyl
    "CC1CCC2CCCCC2C1",                # 17 methyldecalin
    "C1CCC(CC1)C1CCCCC1",             # 18 bicyclohexyl
    "CC(C)C1CCCC1",                   # 19 isopropylcyclopentane
    "CCCC1CCCC1",                     # 20 propylcyclopentane
    "C1CCC2CCCCCC2C1",                # 21 bicyclo[5.4.0]undecane
]

# (molecule, label), actives first
TRAIN = [(1, 1), (6, 1), (5, 1),
         (0, 0), (3, 0), (4, 0), (7, 0), (8, 0), (10, 0), (11, 0), (2, 0), (9, 0)]
BOND = 3.2          # bond length (px) for every structure in the figure
# scored compounds: none of them is in the training set (checked below)
RANKED = [(17, 0.94, True), (14, 0.86, True), (18, 0.62, False), (12, 0.48, False),
          (16, 0.36, False), (21, 0.28, False)]
assert not {m for m, _ in TRAIN} & {m for m, _, _ in RANKED}, "train and score sets overlap"


_DRAWN: list = []   # (smiles, drawn / requested bond length) for the scale check


def horizontal(mol):
    """2D coordinates with the molecule's long axis along x."""
    import math

    from rdkit.Chem import rdDepictor
    rdDepictor.Compute2DCoords(mol, canonOrient=True)
    conf = mol.GetConformer()
    pts = [conf.GetAtomPosition(i) for i in range(mol.GetNumAtoms())]
    if len(pts) > 1:
        # principal axis from the 2x2 covariance of the atom positions
        mx = sum(p.x for p in pts) / len(pts)
        my = sum(p.y for p in pts) / len(pts)
        sxx = sum((p.x - mx) ** 2 for p in pts)
        syy = sum((p.y - my) ** 2 for p in pts)
        sxy = sum((p.x - mx) * (p.y - my) for p in pts)
        t = -0.5 * math.atan2(2 * sxy, sxx - syy)
        c, s_ = math.cos(t), math.sin(t)
        for i, p in enumerate(pts):
            dx, dy = p.x - mx, p.y - my
            conf.SetAtomPosition(i, (dx * c - dy * s_, dx * s_ + dy * c, 0))
    return mol


def mol_svg(smiles: str, x: float, y: float, w: float, h: float, bond: float = 11,
            opacity: float = 1.0, extent: bool = False, flat: bool = False):
    """An RDKit depiction placed at (x, y) in a w x h box, black and white."""
    mol = Chem.MolFromSmiles(smiles)
    if flat:
        horizontal(mol)
    d = rdMolDraw2D.MolDraw2DSVG(int(w * 4), int(h * 4))
    o = d.drawOptions()
    o.useBWAtomPalette()
    o.fontFile = ARIAL_TTF
    o.clearBackground = False
    o.fixedBondLength = bond * 4
    o.bondLineWidth = 5
    o.padding = 0.08
    o.additionalAtomLabelPadding = 0.1
    d.DrawMolecule(mol)
    d.FinishDrawing()
    xs = [d.GetDrawCoords(i).x / 4 + x for i in range(mol.GetNumAtoms())]
    if mol.GetNumBonds():
        b0 = mol.GetBondWithIdx(0)
        p1, p2 = d.GetDrawCoords(b0.GetBeginAtomIdx()), d.GetDrawCoords(b0.GetEndAtomIdx())
        drawn = ((p1.x - p2.x) ** 2 + (p1.y - p2.y) ** 2) ** 0.5 / 4
        _DRAWN.append((smiles, drawn / bond))
    svg = d.GetDrawingText()
    svg = re.sub(r"<\?xml[^>]*\?>", "", svg)
    svg = re.sub(r"<!--.*?-->", "", svg, flags=re.DOTALL)
    svg = re.sub(r"width='[^']*'\s+height='[^']*'",
                 f"x='{x:.1f}' y='{y:.1f}' width='{w:.1f}' height='{h:.1f}'", svg, count=1)
    if opacity < 1:
        svg = f"<g opacity='{opacity}'>{svg}</g>"
    return (svg, min(xs), max(xs)) if extent else svg


# --------------------------------------------------------------------------- primitives
_FONTS: dict = {}


def text_width(s: str, size: float, bold: bool = False) -> float:
    key = (size, bold)
    if key not in _FONTS:
        _FONTS[key] = ImageFont.truetype(ARIAL_BOLD_TTF if bold else ARIAL_TTF, size=100)
    return _FONTS[key].getlength(s) * size / 100


def text(x, y, s, size=None, weight=400, fill=INK, anchor="start", extra=""):
    size = FS_BODY if size is None else size  # read at call time: set_text_scale() may change it
    return (f'<text x="{x:.1f}" y="{y:.1f}" font-family="{FONT}" font-size="{size:.2f}" '
            f'font-weight="{weight}" fill="{fill}" text-anchor="{anchor}" {extra}>{s}</text>')


def rect(x, y, w, h, fill="none", stroke="none", sw=1, rx=0, extra=""):
    return (f'<rect x="{x:.1f}" y="{y:.1f}" width="{w:.1f}" height="{h:.1f}" rx="{rx}" '
            f'fill="{fill}" stroke="{stroke}" stroke-width="{sw}" {extra}/>')


def line(x1, y1, x2, y2, stroke=LINE, sw=2, extra=""):
    return (f'<line x1="{x1:.1f}" y1="{y1:.1f}" x2="{x2:.1f}" y2="{y2:.1f}" stroke="{stroke}" '
            f'stroke-width="{sw}" stroke-linecap="round" {extra}/>')






def box_icon(cx, cy, size, sw=1.3):
    """Thin-line isometric box, matching the Ersilia icon set (stroke only, no fill)."""
    h = size / 2
    q = size / 4
    top = [(cx, cy - h), (cx + h, cy - q), (cx, cy), (cx - h, cy - q)]
    pts = lambda P: " L".join(f"{a:.1f} {b:.1f}" for a, b in P)
    d = (f"M{pts(top)} Z "
         f"M{cx - h:.1f} {cy - q:.1f} L{cx - h:.1f} {cy + q:.1f} L{cx:.1f} {cy + h:.1f} "
         f"L{cx + h:.1f} {cy + q:.1f} L{cx + h:.1f} {cy - q:.1f} "
         f"M{cx:.1f} {cy:.1f} L{cx:.1f} {cy + h:.1f} "
         # tape across the lid
         f"M{cx - q:.1f} {cy - 3 * q / 2:.1f} L{cx + q:.1f} {cy - q / 2:.1f}")
    return (f'<path d="{d}" fill="none" stroke="{INK}" stroke-width="{sw}" '
            f'stroke-linejoin="miter" stroke-linecap="butt"/>')


def algo_icon(name, x, y, color, w=16, h=14, sw=1.0):
    """Tiny line icon for a learning algorithm, drawn in a w x h box at (x, y)."""
    out = []

    def dot(px_, py_, r=1.2, filled=True):
        fill = color if filled else "none"
        stroke = "" if filled else f' stroke="{color}" stroke-width="0.8"'
        out.append(f'<circle cx="{px_:.1f}" cy="{py_:.1f}" r="{r}" fill="{fill}"{stroke}/>')

    if name == "XGBoost":                # one decision tree, branching once more on the left
        root = (x + w * 0.55, y + 1.5)
        kids = [(x + w * 0.3, y + h * 0.5), (x + w * 0.8, y + h * 0.5)]
        leaves = [(x + w * 0.12, y + h - 1.5), (x + w * 0.48, y + h - 1.5)]
        for k in kids:
            out.append(line(*root, *k, color, sw))
        for l_ in leaves:
            out.append(line(*kids[0], *l_, color, sw))
        for pt in [root] + kids + leaves:
            dot(*pt)
    elif name == "RF":                   # forest: three conifers, the middle one raised
        for dx_, s_, lift in [(3.5, 6, 0), (12.5, 6, 0), (8, 7, 3)]:  # middle drawn last, on top
            bx, base = x + dx_, y + h - 2 - lift
            top_ = base - s_ * 1.3
            out.append(f'<path d="M{bx:.1f} {top_:.1f} L{bx + s_ / 2:.1f} {base:.1f} '
                       f'L{bx - s_ / 2:.1f} {base:.1f} Z" fill="#ffffff" stroke="{color}" '
                       f'stroke-width="{sw}" stroke-linejoin="round"/>')
            out.append(line(bx, base, bx, base + 2, color, sw))
    elif name == "Linear":               # points around a steep fitted line
        out.append(line(x + 3, y + h, x + w - 3, y, color, sw))
        for pt in [(x + 3.5, y + 8.5), (x + 8.5, y + 11), (x + 8, y + 3.5), (x + 13, y + 6)]:
            dot(*pt)
    elif name == "SVM":                  # steep separating line with dashed margins
        for off in (0, -3, 3):
            dash = 'stroke-dasharray="1.5 1.5"' if off else ""
            out.append(line(x + 4 + off, y + h, x + w - 4 + off, y, color,
                            sw * (1.2 if off == 0 else 0.9), extra=dash))
        for pt in [(x + 1.5, y + 2.5), (x + 1.5, y + 7)]:
            dot(*pt)
        for pt in [(x + w - 1.5, y + h - 2.5), (x + w - 1.5, y + h - 7)]:
            dot(*pt, filled=False)
    return "".join(out)



# --------------------------------------------------------------------------- infographic style
# Ersilia infographic look (the Model Hub figure): light grey tiles with square corners and no
# borders, a coloured square plus an underlined regular-weight title per section, italic names on
# thin "tree" lines in the section colour, thin line icons, and the flow drawn as thick coloured
# pipes with the step names in the gaps. One colour per step.
SCHEME_MARGIN = 64  # canvas px of white margin left and right of the scheme content
TILE_FILL = "#F0F0F0"
FUNNEL_GREY = "#BDBDBD"
STEP = {
    "data": NPG["lime"],
    "describe": NPG["turquoise"],
    "select": NPG["amber"],
    "learn": NPG["cobalt"],
    "combine": NPG["orchid"],
    "model": NPG["tangerine"],
    "score": NPG["crimson"],
}
FIT_STEPS = ["describe", "select", "learn", "combine"]
PIPE_W = 13
GUTTER = 14
X_LEFT, X_RIGHT = SCHEME_MARGIN, W - SCHEME_MARGIN
TILE_W = (X_RIGHT - X_LEFT - 4 * GUTTER) / 5
TILE_XS = [X_LEFT + i * (TILE_W + GUTTER) for i in range(5)]
TOP_Y0, TOP_Y1 = 20, 208  # training-data tile and funnel (TOP_Y1 + GUTTER = ROW_Y0)
ROW_Y0, ROW_Y1 = 222, 522  # the five step tiles
Y_PIPE = 110
# Header square: as tall as the title's capital letters, from the cap line down to the baseline, so it
# lines up exactly with the text (cap height measured from the Arial file at the title size).
_H_BBOX = ImageFont.truetype(ARIAL_TTF, size=1000).getbbox("H")
SQ = (_H_BBOX[3] - _H_BBOX[1]) / 1000 * FS_BIG


def set_text_scale(mm_per_px: float) -> None:
    """Set the canvas font sizes so text comes out at exactly 5 / 6 / 8 pt on the final page.

    Parameters
    ----------
    mm_per_px : float
        Millimetres per canvas pixel once the scheme is placed on the page.
    """
    global PX_PER_PT, FS_SMALL, FS_BODY, FS_BIG, SQ
    PX_PER_PT = (25.4 / 72) / mm_per_px
    FS_SMALL = stylia.FONTSIZE_SMALL * PX_PER_PT
    FS_BODY = stylia.FONTSIZE * PX_PER_PT
    FS_BIG = stylia.FONTSIZE_BIG * PX_PER_PT
    SQ = (_H_BBOX[3] - _H_BBOX[1]) / 1000 * FS_BIG
DIM = 'opacity="0.45"'  # descriptors and algorithms that are not kept


def italic(x, y, s, size=None, fill=INK, anchor="start"):
    size = FS_BODY if size is None else size
    return text(x, y, s, size=size, fill=fill, anchor=anchor, extra='font-style="italic"')


def header(x, y, title, color, number=None):
    """Coloured square (optionally numbered) and an underlined title, baseline at y."""
    out = rect(x, y - SQ, SQ, SQ, fill=color)
    if number is not None:
        out += text(x + SQ / 2, y - SQ / 2 + FS_SMALL * 0.36, str(number), size=FS_SMALL,
                    weight=700, fill="#ffffff", anchor="middle")
    tx = x + SQ + 10
    out += text(tx, y, title, size=FS_BIG)
    out += line(tx, y + 4, tx + text_width(title, FS_BIG), y + 4, INK, 1.2)
    return out


def tree(x, y_top, ys, color, reach=12, sw=1.3):
    """Vertical line from the header square down to the last item, a tick to each item."""
    out = [line(x, y_top, x, ys[-1], color, sw)]
    out += [line(x, y, x + reach, y, color, sw) for y in ys]
    return "".join(out)


def icon_arrow(x, y, color, size=14, sw=1.4):
    return (line(x, y, x + size, y, color, sw) + line(x + size - 5, y - 5, x + size, y, color, sw)
            + line(x + size - 5, y + 5, x + size, y, color, sw))


def icon_check(x, y, color, size=14, sw=1.4):
    return (f'<path d="M{x:.1f} {y:.1f} L{x + size * 0.35:.1f} {y + size * 0.35:.1f} '
            f'L{x + size:.1f} {y - size * 0.45:.1f}" fill="none" stroke="{color}" '
            f'stroke-width="{sw}" stroke-linecap="round" stroke-linejoin="round"/>')


def note(x, bottom, lines_, icon, color):
    """Icon plus one or two lines of plain text, last line on `bottom` (tile foot)."""
    lh = FS_BODY * 1.3
    top = bottom - lh * (len(lines_) - 1)
    out = [icon(x, top - FS_BODY * 0.33, color)]
    out += [text(x + 24, top + i * lh, s) for i, s in enumerate(lines_)]
    return "".join(out)


def pipe(x1, x2, y, color, w=PIPE_W, dash=None):
    extra = f' stroke-dasharray="{dash}"' if dash else ""
    return (f'<line x1="{x1:.1f}" y1="{y:.1f}" x2="{x2:.1f}" y2="{y:.1f}" stroke="{color}" '
            f'stroke-width="{w}" stroke-linecap="butt"{extra}/>')


def tile_rows(n, y0=ROW_Y0 + 80, step=34):
    return [y0 + i * step for i in range(n)]


DESCRIPTORS = ["Morgan", "RDKit", "CheMeleon", "CLAMP", "CDDD"]


def draw_training() -> str:
    x, y0, w = X_LEFT, TOP_Y0, TILE_W  # same width as the Describe tile below
    out = [rect(x, y0, w, TOP_Y1 - y0, fill=TILE_FILL), header(x + 16, y0 + 32, "Training data", STEP["data"])]
    rows, row = 6, 21
    cw = (w - 32) / 2  # two columns filling the tile between 16 px side margins
    for k, (m, yv) in enumerate(TRAIN):
        c, r = divmod(k, rows)
        x0 = x + 16 + c * cw
        cy = y0 + 60 + r * row  # last row leaves a grey margin like the sides
        lx = x0 + cw - 22
        svg, _, xmax = mol_svg(MOLECULES[m], x0, cy - row / 2, 50, row, bond=BOND, extent=True, flat=True)
        out.append(svg)
        out.append(line(xmax + 7, cy, lx - 15, cy, LINE, 0.8))
        on = yv == 1
        out.append(f'<circle cx="{lx:.1f}" cy="{cy:.1f}" r="9.5" fill="{INK if on else "#ffffff"}"/>')
        out.append(text(lx, cy + FS_SMALL * 0.36, str(yv), size=FS_SMALL, weight=700,
                        fill="#ffffff" if on else INK, anchor="middle"))
    return "".join(out)


def draw_funnel() -> tuple[str, float]:
    """Grey-line funnel from the library to the selected compounds; returns (svg, bar left x)."""
    fc = TILE_XS[4] + TILE_W / 2
    out = [text(fc, TOP_Y0 + 26, "Large compound library", anchor="middle")]
    widths = [240, 200, None, 100, 60, 26]
    bar_w = 150
    for i, wd in enumerate(widths):
        y = Y_PIPE + (i - 2) * 20
        if wd is None:
            out.append(pipe(fc - bar_w / 2, fc + bar_w / 2, y, STEP["score"], w=11))
        else:
            out.append(pipe(fc - wd / 2, fc + wd / 2, y, FUNNEL_GREY, w=3))
    out.append(text(fc, TOP_Y1 - 2, "Selected compounds", anchor="middle"))
    return "".join(out), fc - bar_w / 2


def draw_journey(bar_left: float) -> str:
    """Training data -> Fit -> (steps 1-4) -> Model -> Predict -> library, as coloured pipes."""
    out = []
    y, yb, gap = Y_PIPE, Y_PIPE + FS_BIG * 0.35, 12
    above = Y_PIPE - PIPE_W / 2 - 9
    x = X_LEFT + TILE_W + GUTTER

    def step_label(x, s):
        out.append(text(x, yb, s, size=FS_BIG))
        return x + text_width(s, FS_BIG) + gap

    def circled_label(x, s):
        # blank circle (black outline) whose left edge meets the incoming pipe; returns its right edge
        r = text_width("Predict", FS_BIG) / 2 + 10  # one size for both circles, set by the longer word
        cx = x + r
        out.append(f'<circle cx="{cx:.1f}" cy="{y:.1f}" r="{r:.1f}" fill="#ffffff" stroke="{INK}" '
                   f'stroke-width="1.5"/>')
        out.append(text(cx, yb, s, size=FS_BIG, anchor="middle"))
        return cx + r

    seg = 130
    out.append(pipe(x, x + seg, y, STEP["data"]))
    out.append(italic(x + seg / 2, above, "Data used to train", size=FS_SMALL, anchor="middle"))
    x = circled_label(x + seg, "Fit")
    sub = 60
    for k, name in enumerate(FIT_STEPS):
        out.append(pipe(x + k * sub, x + (k + 1) * sub, y, STEP[name]))
        out.append(text(x + (k + 0.5) * sub, above, str(k + 1), size=FS_SMALL, weight=700,
                        fill=STEP[name], anchor="middle"))
    x += 4 * sub
    # "Packed model" in a black-outlined box that the pipes run into, box icon on top
    w_model = text_width("Packed model", FS_BIG) + 2 * 12
    h_model = 52
    out.append(rect(x, y - h_model / 2, w_model, h_model, fill="#ffffff", stroke=INK, sw=1.5, rx=8))
    out.append(text(x + w_model / 2, yb, "Packed model", size=FS_BIG, anchor="middle"))
    out.append(box_icon(x + w_model / 2, y - h_model / 2 - 24, 30))
    x += w_model
    seg = 100
    out.append(pipe(x, x + seg, y, STEP["model"]))
    out.append(italic(x + seg / 2, above, "Used to", size=FS_SMALL, anchor="middle"))
    x = circled_label(x + seg, "Predict")
    out.append(pipe(x, bar_left - 8, y, STEP["score"], w=4, dash="9 6"))
    return "".join(out)


def draw_describe(x: float) -> str:
    color = STEP["describe"]
    out = [rect(x, ROW_Y0, TILE_W, ROW_Y1 - ROW_Y0, fill=TILE_FILL),
           header(x + 16, ROW_Y0 + 36, "Describe", color, 1)]
    ys = tile_rows(5)
    tx = x + 16 + SQ / 2
    out.append(tree(tx, ROW_Y0 + 42, [yy - FS_BODY * 0.33 for yy in ys], color))
    ix = tx + 20
    strip_x = ix + text_width("CheMeleon", FS_BODY) + 14
    pitch = 5
    n_feat = int((x + TILE_W - 16 - strip_x) // pitch)
    import random
    rng = random.Random(7)
    bits = [1 if rng.random() < 0.3 else 0 for _ in range(n_feat)]
    vals = [rng.uniform(3, 16) for _ in range(n_feat)]
    emb = [[rng.random() for _ in range(n_feat)] for _ in range(3)]
    kinds = ["bits", "vals", 0, 1, 2]
    for name, kind, base in zip(DESCRIPTORS, kinds, ys):
        out.append(italic(ix, base, name))
        for c in range(n_feat):
            cx = strip_x + c * pitch
            if kind == "bits":
                out.append(rect(cx, base - 14, pitch - 1, 16, fill=color if bits[c] else tint(color, 0.15)))
            elif kind == "vals":
                out.append(rect(cx, base + 2 - vals[c], pitch - 1, vals[c], fill=color))
            else:
                out.append(rect(cx, base - 14, pitch - 1, 16, fill=color,
                                extra=f'fill-opacity="{0.15 + 0.85 * emb[kind][c]:.2f}"'))
    out.append(note(x + 16, ROW_Y1 - 18, ["Fingerprints, descriptors", "and embeddings"], icon_arrow, color))
    return "".join(out)


def bar_rows(x, names, fracs, kept, color, bar_right) -> list[str]:
    """Italic names on a tree, each with a horizontal bar; names not kept are dimmed."""
    ys = tile_rows(len(names))
    tx = x + 16 + SQ / 2
    out = [tree(tx, ROW_Y0 + 42, [yy - FS_BODY * 0.33 for yy in ys], color)]
    ix = tx + 20
    strip_x = ix + text_width("CheMeleon", FS_BODY) + 14
    for name, frac, ok, base in zip(names, fracs, kept, ys):
        g = "" if ok else f" {DIM}"
        out.append(f"<g{g}>")
        out.append(italic(ix, base, name))
        out.append(rect(strip_x, base - 11, bar_right - strip_x, 12, fill="#ffffff", rx=3))
        if frac:
            out.append(rect(strip_x, base - 11, (bar_right - strip_x) * frac, 12,
                            fill=color if ok else GREY, rx=3))
        out.append("</g>")
    return out



def draw_select(x: float) -> str:
    color = STEP["select"]
    out = [rect(x, ROW_Y0, TILE_W, ROW_Y1 - ROW_Y0, fill=TILE_FILL),
           header(x + 16, ROW_Y0 + 36, "Select", color, 2)]
    out += bar_rows(x, DESCRIPTORS, [.70, .56, .86, .78, .48], [True, False, True, True, False],
                    color, x + TILE_W - 16)
    out.append(note(x + 16, ROW_Y1 - 18, ["Keep up to 3 that", "add signal"], icon_check, color))
    return "".join(out)


def draw_learn(x: float) -> str:
    color = STEP["learn"]
    out = [rect(x, ROW_Y0, TILE_W, ROW_Y1 - ROW_Y0, fill=TILE_FILL),
           header(x + 16, ROW_Y0 + 36, "Learn", color, 3)]
    algos = [("XGBoost", True), ("RF", True), ("Linear", False), ("SVM", False)]
    ys = tile_rows(6, step=30)
    mids = [yy - FS_BODY * 0.33 for yy in ys]
    tx = x + 16 + SQ / 2
    ix = tx + 20
    # First level: the processing steps before and after learning.
    out.append(tree(tx, ROW_Y0 + 42, [mids[0], mids[5]], color))
    out.append(text(ix, ys[0], "Impute, scale, filter"))
    out.append(text(ix, ys[5], "Calibrate + pool"))
    # Second level: the candidate algorithms, a branch off the main line, each with its icon
    # right after its name.
    sx = ix + 6
    out.append(line(tx, mids[1], sx, mids[1], color, 1.3))
    out.append(tree(sx, mids[1], mids[1:5], color))
    ax = sx + 20
    for (name, picked), base in zip(algos, ys[1:5]):
        g = "" if picked else f" {DIM}"
        out.append(f"<g{g}>")
        out.append(italic(ax, base, name))
        out.append(algo_icon(name, ax + text_width(name, FS_BODY) + 8, base - 12, color))
        out.append("</g>")
    out.append(note(x + 16, ROW_Y1 - 18, ["Algorithms picked", "from the data"], icon_check, color))
    return "".join(out)


def draw_combine(x: float) -> str:
    color = STEP["combine"]
    out = [rect(x, ROW_Y0, TILE_W, ROW_Y1 - ROW_Y0, fill=TILE_FILL),
           header(x + 16, ROW_Y0 + 36, "Combine", color, 4)]
    pr = 18
    trunk = x + TILE_W - 16 - pr
    kept = [True, False, True, True, False]
    out += bar_rows(x, DESCRIPTORS, [.18, 0, .82, .50, 0], kept, color, trunk - 24)
    cap = ROW_Y1 - 18
    pcy = tile_rows(5)[-1] - 5  # p centred on the CDDD bar (bars sit at base - 11, 12 px tall)
    rr = 7
    for base, ok in zip(tile_rows(5), kept):
        if not ok:
            continue
        mid = base - 5
        out.append(f'<path d="M{trunk - 19:.1f} {mid:.1f} H{trunk - rr:.1f} '
                   f'Q{trunk:.1f} {mid:.1f} {trunk:.1f} {mid + rr:.1f} V{pcy - pr:.1f}" fill="none" '
                   f'stroke="{tint(color, 0.65)}" stroke-width="1.2" stroke-linecap="round"/>')
    out.append(f'<circle cx="{trunk:.1f}" cy="{pcy:.1f}" r="{pr}" fill="{tint(color, 0.25)}" '
               f'stroke="{color}" stroke-width="1.6"/>')
    out.append(text(trunk, pcy + 7, "p", size=FS_BIG, weight=700, anchor="middle"))
    out.append(note(x + 16, cap, ["Weights per molecule,", "out-of-domain vetoed"], icon_arrow, color))
    return "".join(out)


def draw_score(x: float) -> str:
    import math
    color = STEP["score"]
    out = [rect(x, ROW_Y0, TILE_W, ROW_Y1 - ROW_Y0, fill=TILE_FILL),
           header(x + 16, ROW_Y0 + 36, "Score", color, 5)]
    bar_x, bar_w = x + 70, TILE_W - 70 - 16
    # the Ersilia reference as a bell curve on the bars' axis: p90 -> 0.50, p99 (hit cutoff) -> 0.65
    mu, sd = 0.317, 0.143
    cb, ch = ROW_Y0 + 104, 40
    gx = lambda u: bar_x + bar_w * u
    gy = lambda u: cb - ch * math.exp(-0.5 * ((u - mu) / sd) ** 2)
    us = [i / 200 for i in range(201)]

    def area(u0, u1, fill):
        pts = [u for u in us if u0 <= u <= u1] + [u1]
        d = f"M{gx(u0):.1f} {cb:.1f} " + " ".join(f"L{gx(u):.1f} {gy(u):.1f}" for u in pts)
        return f'<path d="{d} L{gx(u1):.1f} {cb:.1f} Z" fill="{fill}"/>'

    def outline(u0, u1, colour, sw_):
        pts = [u for u in us if u0 <= u <= u1] + [u1]
        return ('<path d="M' + " L".join(f"{gx(u):.1f} {gy(u):.1f}" for u in pts)
                + f'" fill="none" stroke="{colour}" stroke-width="{sw_}" stroke-linecap="round"/>')

    out += [area(0, 1, "#ffffff"), area(0.50, 1, tint(color, 0.3)), area(0.65, 1, color),
            outline(0, 0.50, GREY, 1.2), outline(0.50, 0.65, tint(color, 0.6), 1.6),
            outline(0.65, 1, color, 2.2), line(bar_x, cb, bar_x + bar_w, cb, GREY, 1)]
    lh = FS_SMALL * 1.35
    for i, w_ in enumerate(["Ersilia", "Ref."]):
        out.append(italic(x + 38, cb - ch / 2 + 2 + (i - 0.5) * lh, w_, size=FS_SMALL, anchor="middle"))
    y10, y1 = cb - ch + 2, cb - 15
    end = gx(1)
    out += [line(gx(0.50), cb, gx(0.50), y10, tint(color, 0.5), 1.2, extra='stroke-dasharray="3 2"'),
            line(gx(0.50), y10, end, y10, tint(color, 0.5), 1.2),
            text(end, y10 - 5, "top 10%", size=FS_SMALL, fill=tint(color, 0.6), anchor="end"),
            line(gx(0.65), y1, end, y1, color, 1.2),
            text(end, y1 - 5, "top 1%", size=FS_SMALL, weight=700, fill=color, anchor="end")]
    list_top = cb + 6
    row_h = (ROW_Y1 - 12 - list_top) / len(RANKED)
    for k, (m, frac, _) in enumerate(RANKED):
        cy = list_top + k * row_h + row_h / 2
        out.append(mol_svg(MOLECULES[m], x + 8, cy - 18, 60, 36, bond=BOND, flat=True))
        out.append(rect(bar_x, cy - 6, bar_w, 12, fill="#ffffff", rx=3))
        tone = color if frac >= 0.65 else tint(color, 0.4) if frac >= 0.50 else GREY
        out.append(rect(bar_x, cy - 6, bar_w * frac, 12, fill=tone, rx=3))
    out.append(line(gx(0.65), y1, gx(0.65), list_top + len(RANKED) * row_h, color, 1.2,
                    extra='stroke-dasharray="3 2"'))
    return "".join(out)


def build_scheme() -> str:
    funnel, bar_left = draw_funnel()
    parts = [draw_training(), funnel, draw_journey(bar_left),
             draw_describe(TILE_XS[0]), draw_select(TILE_XS[1]), draw_learn(TILE_XS[2]),
             draw_combine(TILE_XS[3]), draw_score(TILE_XS[4])]
    return (f'<svg xmlns="http://www.w3.org/2000/svg" width="{PAGE_W_MM}mm" '
            f'height="{PAGE_W_MM * H / W:.2f}mm" viewBox="0 0 {W} {H}">\n'
            f'<rect width="{W}" height="{H}" fill="#ffffff"/>\n' + "\n".join(parts) + "\n</svg>\n")


# =============================================================================
# Panels b and c: benchmark results
# =============================================================================

MODE_LABELS = {"none": "RF (ECFP)", "fast": "LazyQSAR (fast)", "slow": "LazyQSAR (slow)"}
LEGEND_PAD_MM = 0.5  # between the bottom of the legend and the top of panel b
PANEL_GAP = 3.5  # tight_layout h_pad between b and c (in font sizes); leaves room for the letter c


def build_bars(height_mm: float) -> tuple[str, float, float, float, tuple[float, float]]:
    """Draw the AUROC (b) and AUPR (c) panels with matplotlib and return them as SVG.

    Two stacked panels: AUROC on top, AUPR at the bottom. A benchmark only gets a Polaris
    LeaderBoard Best reference line on the panel matching its official metric (roc_auc XOR
    pr_auc, per defaults.metrics), drawn as a horizontal black line spanning that benchmark's bar
    group. The AUPR panel additionally shows, per benchmark, the "expected" AUPR of a no-skill
    classifier (the positive-class prevalence, i.e. ratio_test) as a dashed black line.

    Parameters
    ----------
    height_mm : float
        Height of the whole block (letter b, legend, both panels, x labels), in mm.

    Returns
    -------
    tuple of (str, float, float, float, (float, float))
        The SVG document, the figure width and height in mm, the x position (mm) of the panel
        letters, and the left and right edges (mm) of the plot frames, so panel a can be lettered
        and aligned in line with b and c.
    """
    reference = pd.read_csv(reference_csv)
    benchmarks = dict(zip(reference["benchmark"], reference["leaderboard_best"]))
    metrics = dict(zip(reference["benchmark"], reference["metric"]))
    df = pd.read_csv(data_csv)

    benchmark_names = sorted(benchmarks.keys())
    short_names = [b.split("/")[1].replace("-", "\n") for b in benchmark_names]
    modes = ["none", "fast", "slow"]
    panels = [
        ("auroc", "roc_auc", "AUROC", (0.5, 1.0), 0.1),
        ("aupr", "pr_auc", "AUPR", (0.1, 1.0), 0.2),
    ]
    expected_aupr = {b: df.loc[df["benchmark"] == b, "ratio_test"].iloc[0] for b in benchmark_names}

    stylia.set_format("print")
    stylia.set_style("article")
    # npg colours not used in panel a, so the bars do not read as pipeline steps
    # softened (70% colour, 30% white) so the bars sit back from the scheme
    mode_colors = {m: tint(NPG[c], 0.7) for m, c in [("none", "silver"), ("fast", "periwinkle"), ("slow", "fuchsia")]}

    fig, axs = stylia.create_figure(nrows=2, ncols=1, width=1.0, height=1.0)
    fig.set_size_inches(fig.get_size_inches()[0], height_mm / 25.4)

    n_modes = len(modes)
    bar_width = 0.8 / n_modes
    group_half_width = 0.8 / 2
    x = np.arange(len(benchmark_names))

    # Capture the real Axes objects once; re-indexing through stylia's
    # AxisManager (e.g. axs[0] again later) re-applies default axis styling
    # and would silently wipe out labels/ticks set below.
    panel_axes = [axs[panel_i] for panel_i in range(len(panels))]

    for panel_i, (score_col, metric_name, ylabel, ylim, ytick_step) in enumerate(panels):
        ax = panel_axes[panel_i]
        for i, mode in enumerate(modes):
            scores = [
                df.loc[(df["benchmark"] == b) & (df["lq_mode"] == mode), score_col].iloc[0]
                for b in benchmark_names
            ]
            offset = (i - (n_modes - 1) / 2) * bar_width
            ax.bar(x + offset, scores, width=bar_width, color=mode_colors[mode], zorder=3)

        for xi, b in zip(x, benchmark_names):
            if metrics[b] == metric_name:
                ax.hlines(
                    benchmarks[b],
                    xi - group_half_width,
                    xi + group_half_width,
                    color=INK,
                    linewidth=stylia.LINEWIDTH_THICK,
                    zorder=5,
                )

        if score_col == "aupr":
            for xi, b in zip(x, benchmark_names):
                ax.hlines(
                    expected_aupr[b],
                    xi - group_half_width,
                    xi + group_half_width,
                    color=INK,
                    linestyle="--",
                    linewidth=stylia.LINEWIDTH_THICK,
                    zorder=5,
                )

        ax.set_xticks(x)
        if panel_i == len(panels) - 1:
            ax.set_xticklabels(short_names, rotation=0, ha="center")
        else:
            ax.set_xticklabels([])
        ax.set_ylim(*ylim)
        ytick_start = np.ceil(ylim[0] / ytick_step) * ytick_step
        ax.set_yticks(np.round(np.arange(ytick_start, ylim[1] + 1e-9, ytick_step), 2))
        stylia.label(ax, xlabel="", ylabel=ylabel)

    legend_handles = [Patch(color=mode_colors[mode], label=MODE_LABELS[mode]) for mode in modes]
    legend_handles.append(
        Line2D([0], [0], color=INK, linewidth=stylia.LINEWIDTH_THICK,
               label="Polaris LeaderBoard Best")
    )
    legend_handles.append(
        Line2D([0], [0], color=INK, linewidth=stylia.LINEWIDTH_THICK, linestyle="--",
               label="Expected AUPR (prevalence)")
    )
    # The letter b heads the lower block (top of the figure); the legend starts just below it.
    letter_h = stylia.FONTSIZE_BIG / 72 / fig.get_size_inches()[1]  # letter height, figure fraction
    legend = fig.legend(
        handles=legend_handles,
        loc="upper center",
        bbox_to_anchor=(0.5, 1.0 - letter_h),
        borderaxespad=0.0,
        ncol=len(legend_handles),
        frameon=False,
    )

    # Panel letters are placed after our own tight_layout(), relative to each panel's top edge.
    # The figure is saved at its own size (no bbox_inches="tight") so that it stays 180 mm wide
    # and its text keeps stylia's point sizes once stacked under the scheme.
    label_kwargs = {"fontsize": stylia.FONTSIZE_BIG, "fontweight": "bold", "ha": "left",
                    "color": INK}
    label_b = fig.text(0.0, 1.0, "b", va="top", **label_kwargs)
    label_c = fig.text(0.0, 0.5, "c", va="bottom", **label_kwargs)
    fig.canvas.draw()
    legend_bottom = legend.get_window_extent().transformed(fig.transFigure.inverted()).y0
    panels_top = legend_bottom - LEGEND_PAD_MM / height_mm
    fig.tight_layout(h_pad=PANEL_GAP, rect=(0, 0, 1, panels_top))
    fig.canvas.draw()
    label_x = min(panel_axes[0].get_position().x0, panel_axes[1].get_position().x0) - 0.03
    label_b.set_position((label_x, 1.0))
    label_c.set_position((label_x, panel_axes[1].get_position().y1 + 0.03))

    # Keep text as <text> elements (matplotlib's default turns glyphs into paths), so the PDF
    # made by rsvg-convert has live, editable text in b and c, as in the scheme.
    buf = io.StringIO()
    with matplotlib.rc_context({"svg.fonttype": "none"}):
        fig.savefig(buf, format="svg", transparent=False, metadata={"Date": None})
    width_mm, height_mm = (float(v) * 25.4 for v in fig.get_size_inches())
    frame = panel_axes[0].get_position()
    return buf.getvalue(), width_mm, height_mm, label_x * width_mm, (frame.x0 * width_mm, frame.x1 * width_mm)


# =============================================================================
# Assembly: scheme on top, benchmark panels below, one SVG -> PDF and PNG
# =============================================================================

TOP_PAD_MM = 5.0  # room above the scheme for the letter a
GAP_MM = 2.0  # between the bottom of the scheme and the legend of panels b and c


def nested(svg: str, x: float, y: float, width: float, height: float) -> str:
    """Turn a standalone SVG document into a nested <svg> placed at (x, y), sized in mm."""
    svg = re.sub(r"<\?xml[^>]*\?>", "", svg)
    svg = re.sub(r"<!DOCTYPE[^>]*>", "", svg)
    svg = re.sub(r"<!--.*?-->", "", svg, flags=re.DOTALL)
    svg, n = re.subn(
        r'width="[^"]*"\s+height="[^"]*"',
        f'x="{x:.3f}" y="{y:.3f}" width="{width:.3f}" height="{height:.3f}"',
        svg,
        count=1,
    )
    assert n == 1, "SVG root has no width/height to replace"
    return svg.strip()


def main():
    # The scheme is scaled so that its content (inside SCHEME_MARGIN) spans the plot frames of b
    # and c exactly. The frame edges depend on the tick labels, not on the figure height, so a
    # first draw finds them and a second draws b+c as tall as the scaled scheme. The scale is known
    # before the scheme is drawn, so its text is sized to land on stylia's exact point sizes.
    _, _, _, _, (frame_x0, frame_x1) = build_bars(PAGE_W_MM * H / W)
    mm_per_px = (frame_x1 - frame_x0) / (W - 2 * SCHEME_MARGIN)
    set_text_scale(mm_per_px)
    scheme = build_scheme()
    ratios = [r for _, r in _DRAWN]
    shrunk = sorted({smi for smi, r in _DRAWN if r < 0.98 * max(ratios)})
    if shrunk:
        print("warning: drawn smaller than the common bond length:", ", ".join(shrunk))
    scheme_x = frame_x0 - SCHEME_MARGIN * mm_per_px
    scheme_w = W * mm_per_px
    scheme_h = H * mm_per_px

    bars, bars_w, bars_h, label_x, frame = build_bars(scheme_h)  # b+c as tall as a
    assert abs(bars_w - PAGE_W_MM) < 0.5, f"panels b/c are {bars_w:.1f} mm wide, not {PAGE_W_MM} mm"
    assert max(abs(frame[0] - frame_x0), abs(frame[1] - frame_x1)) < 0.05, "plot frames moved"

    total_w = bars_w
    total_h = TOP_PAD_MM + scheme_h + GAP_MM + bars_h
    letter_size = stylia.FONTSIZE_BIG * 25.4 / 72  # pt -> mm (the page's user unit)
    letter_color = to_hex(stylia.ArticleColors().black)
    page = (
        f'<svg xmlns="http://www.w3.org/2000/svg" xmlns:xlink="http://www.w3.org/1999/xlink" '
        f'width="{total_w:.3f}mm" height="{total_h:.3f}mm" viewBox="0 0 {total_w:.3f} {total_h:.3f}">\n'
        f'<rect width="{total_w:.3f}" height="{total_h:.3f}" fill="#ffffff"/>\n'
        + nested(scheme, scheme_x, TOP_PAD_MM, scheme_w, scheme_h) + "\n"
        + f'<text x="{label_x:.3f}" y="{TOP_PAD_MM - 1.0:.3f}" font-family="{FONT}" '
        f'font-size="{letter_size:.3f}" font-weight="700" fill="{letter_color}">a</text>\n'
        + nested(bars, 0, TOP_PAD_MM + scheme_h + GAP_MM, bars_w, bars_h) + "\n"
        + "</svg>\n"
    )
    with open(OUT_SVG, "w") as f:
        f.write(page)
    subprocess.run(["rsvg-convert", "-f", "pdf", "-d", "72", "-p", "72", "-o", OUT_PDF, OUT_SVG],
                   check=True)
    subprocess.run(["rsvg-convert", "-f", "png", "-d", "600", "-p", "600", "-o", OUT_PNG, OUT_SVG],
                   check=True)
    print(f"Figure: {total_w:.0f} x {total_h:.1f} mm (scheme {scheme_h:.1f} mm, panels b/c {bars_h:.1f} mm)")
    print(f"Scheme content and plot frames span {frame[0]:.2f}-{frame[1]:.2f} mm")
    pt = [round(size * mm_per_px * 72 / 25.4, 3) for size in (FS_SMALL, FS_BODY, FS_BIG)]
    print(f"Scheme text on the page: {pt[0]} / {pt[1]} / {pt[2]} pt (stylia small / normal / large)")
    print(f"wrote {', '.join(os.path.relpath(p, repo_root) for p in (OUT_SVG, OUT_PDF, OUT_PNG))}")


if __name__ == "__main__":
    main()

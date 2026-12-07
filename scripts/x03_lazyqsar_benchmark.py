"""LazyQSAR figure: the method scheme (a) above the benchmark results (b AUROC, c AUPR).

Panel a draws LazyQSAR's steps (fit: describe, select, learn, combine; predict: score) as an SVG
built in code, with molecules drawn by RDKit. It is the scheme of make_figure.py
(dante:/aloy/home/acomajuncosa/Ersilia/lazy-qsar/figure/), drawn unchanged.

Panels b and c plot the LazyQSAR benchmark results on 13 TDC benchmarks (AUROC / AUPR) against the
Polaris LeaderBoard Best, unchanged from the plot built in merge_plot_results.py of the
ersilia-ml-benchmark companion repo (apart from the title, dropped here). The LazyQSAR release is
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
# Panel a: LazyQSAR scheme (from make_figure.py; drawing unchanged)
# =============================================================================

TOP = 140           # canvas y where the drawing starts
W, H = 1600, 706 - TOP
PAGE_W_MM = 180  # stylia print width (Nature two-column); height follows the aspect ratio

# --------------------------------------------------------------------------- style
FONT = "Arial"

# Font sizes follow stylia's print format (stylia/vars.py): 5 / 6 / 8 pt.
# Converted to canvas px for the final page width (PAGE_W_MM).
PX_PER_PT = W / (PAGE_W_MM / 25.4 * 72)
FS_SMALL = 5 * PX_PER_PT   # FONTSIZE_SMALL: captions, chips, small labels
FS_BODY = 6 * PX_PER_PT    # FONTSIZE: row names, box text, axis labels
FS_BIG = 8 * PX_PER_PT     # FONTSIZE_BIG: title, fit / predict, tile headers
FS_TITLE = FS_BOX = FS_TILE = FS_BIG

# stylia "npg" palette (stylia/colors/colors.py, _NPG)
NPG = {
    "crimson": "#E63946", "tangerine": "#F4845F", "amber": "#FCBF49", "lime": "#6BBF59",
    "turquoise": "#2EC4B6", "cobalt": "#457B9D", "periwinkle": "#6C5CE7",
    "orchid": "#B05CC8", "fuchsia": "#E91E8C", "silver": "#A0A0A0",
}


def tint(hex_color: str, amount: float) -> str:
    """Mix a colour with white; amount = share of the colour kept."""
    r, g, b = (int(hex_color[i:i + 2], 16) for i in (1, 3, 5))
    mix = lambda c: round(255 - (255 - c) * amount)  # noqa: E731
    return f"#{mix(r):02x}{mix(g):02x}{mix(b):02x}"


INK = "#2C3E50"  # stylia off-black
LINE = "#8a93a0"
GREY = "#c9ced6"
TRACK = "#eef1f4"
BORDER = "#d5dae1"
FIT = NPG["cobalt"]
FIT_TINT = tint(FIT, 0.12)
ACC = NPG["tangerine"]
ACC_TINT = tint(ACC, 0.12)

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
# chemical library circle (top) and predict circle
BOND = 3.2          # bond length (px) for every structure in the figure
PRED_CY, PRED_R = 245, 64
SCORE_W = 262 + 36                       # the score band holds one tile, like each fit tile
SCORE_X0 = 1600 - 64 - SCORE_W           # right margin = left margin (64)
LIB_R = 84
LIB_CX, LIB_CY = SCORE_X0 + SCORE_W / 2, 245  # centred over the 5 · Score section
LIB_BOND = 2.6      # library scaffolds are drawn smaller than the rest
FIT_W, FIT_H, FIT_Y = 210, 146, 172
FIT_X = (64 + 1190) / 2 - FIT_W / 2      # centred over the fit band (x 64..1190)
MODEL_W = 120
# Fit, Model, Predict and the library sit with equal gaps between them
GAP = (LIB_CX - LIB_R - (FIT_X + FIT_W) - MODEL_W - 2 * PRED_R) / 3
MODEL_X = FIT_X + FIT_W + GAP
PRED_CX = MODEL_X + MODEL_W + GAP + PRED_R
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
    svg = re.sub(r"<!--.*?-->", "", svg, flags=re.S)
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


def text(x, y, s, size=FS_BODY, weight=400, fill=INK, anchor="start", extra=""):
    return (f'<text x="{x:.1f}" y="{y:.1f}" font-family="{FONT}" font-size="{size:.2f}" '
            f'font-weight="{weight}" fill="{fill}" text-anchor="{anchor}" {extra}>{s}</text>')


def rect(x, y, w, h, fill="none", stroke="none", sw=1, rx=0, extra=""):
    return (f'<rect x="{x:.1f}" y="{y:.1f}" width="{w:.1f}" height="{h:.1f}" rx="{rx}" '
            f'fill="{fill}" stroke="{stroke}" stroke-width="{sw}" {extra}/>')


def line(x1, y1, x2, y2, stroke=LINE, sw=2, extra=""):
    return (f'<line x1="{x1:.1f}" y1="{y1:.1f}" x2="{x2:.1f}" y2="{y2:.1f}" stroke="{stroke}" '
            f'stroke-width="{sw}" stroke-linecap="round" {extra}/>')


def arrow(x1, y1, x2, y2, color=LINE, sw=1.6, head=9):
    """A slim shaft with a small filled, slightly swept-back head ending at (x2, y2)."""
    import math
    dx, dy = x2 - x1, y2 - y1
    n = math.hypot(dx, dy)
    ux, uy = dx / n, dy / n           # along
    vx, vy = -uy, ux                  # across
    bx, by = x2 - ux * head, y2 - uy * head
    nx, ny = x2 - ux * head * 0.72, y2 - uy * head * 0.72   # notch
    w = head * 0.42
    pts = [(x2, y2), (bx + vx * w, by + vy * w), (nx, ny), (bx - vx * w, by - vy * w)]
    d = "M" + " L".join(f"{a:.1f} {b:.1f}" for a, b in pts) + " Z"
    return (line(x1, y1, nx, ny, color, sw)
            + f'<path d="{d}" fill="{color}" stroke="{color}" stroke-width="0.6" '
              f'stroke-linejoin="round"/>')


def arrow_h(x1, x2, y, color=LINE, **kw):
    return arrow(x1, y, x2, y, color, **kw)


def arrow_v(x, y1, y2, color=LINE, **kw):
    return arrow(x, y1, x, y2, color, **kw)


def label_dot(cx, cy, label, r=9.5, size=FS_SMALL):
    on = label == 1
    return (f'<circle cx="{cx:.1f}" cy="{cy:.1f}" r="{r}" fill="{INK if on else "#e3e8ef"}"/>'
            + text(cx, cy + size * 0.36, str(label), size=size, weight=700,
                   fill="#ffffff" if on else INK, anchor="middle"))


def tile(x, y, w, h, title):
    return (rect(x, y, w, h, fill="#ffffff")             # sharp corners
            + text(x + 14, y + 32, title, size=FS_TILE, weight=700))


def caption(x, bottom, width, s, size=FS_SMALL, lh=FS_SMALL * 1.35):
    """Muted caption, word-wrapped to `width`, with its last line on `bottom`."""
    lines = []
    for para in s.split("\n"):          # explicit breaks first, then wrap
        cur = ""
        for word in para.split(" "):
            trial = f"{cur} {word}".strip()
            if cur and text_width(trial, size) > width:
                lines.append(cur)
                cur = word
            else:
                cur = trial
        lines.append(cur)
    top = bottom - lh * (len(lines) - 1)
    return "".join(text(x, top + i * lh, ln, size=size, fill=INK) for i, ln in enumerate(lines))


def struck(x, y, name, size=FS_BODY):
    """A bold name with a strike-through line."""
    w = text_width(name, size, bold=True)
    return text(x, y, name, size=size, weight=700) + line(x - 1, y - size * 0.3, x + w + 1,
                                                         y - size * 0.3, INK, 1.4)


# Small all-carbon scaffolds for the library circle: 5-, 6- and 7-membered rings,
# fused and linked rings, short aliphatic chains.
def _library_pool() -> list[str]:
    """Unique all-carbon scaffolds (5-, 6-, 7-membered rings only) for the library."""
    ring = {n: "C1" + "C" * (n - 1) + "1" for n in (5, 6, 7)}
    ring2 = {n: "C2" + "C" * (n - 1) + "2" for n in (5, 6, 7)}
    subs = ["C", "CC", "CCC", "CC(C)", "CCCC"]
    cands = list(ring.values())
    cands += [sub + r for sub in subs for r in ring.values()]              # alkyl rings
    cands += [ring[a] + link + ring2[b] for a in (5, 6, 7) for b in (5, 6, 7)
              for link in ("", "C", "CC")]                               # linked rings
    cands += ["CC1CCC(C)CC1", "CC1CCC(C)C1", "CC1CCCC(C)C1", "CCC1CCC(C)CC1"]
    cands += ["C1CCC2CCCCC2C1", "C1CCC2CCCC2C1", "C1CC2CCCC2C1", "C1CCC2CCCCCC2C1",
              "CC1CCC2CCCCC2C1", "C1CCC2(CC1)CCCC2", "C1CCC2(CC1)CCCCC2", "C1CCC2(C1)CCCC2"]
    cands += ["CC1CCC(CC1)C1CCCC1", "CC1CCC(CC1)C1CCCCC1", "CC1CCC(C1)C1CCCC1",
              "CCCCC1CCCC1", "CCCCC1CCCCC1", "CC(C)CC1CCCCC1", "CC(C)CC1CCCC1",
              "CC1CCCC1C", "CC1CCCCC1C", "CC1CCCCCC1C", "CC1CCC(C)CCC1",
              "CC1CCCC(C)CC1", "CC1CC(C)CC(C)C1", "CCC1CCCC1C", "CCC1CCCCC1C",
              "C1CCC(CC1)CC1CCCCCC1", "CC1CCC2CCCC2C1", "CC1CCC2CCCCC2C1C", "CC12CCCCC1CCCC2",
              "CC1CCCC2CCCCC12", "C1CCC(C1)C1CCCCCC1", "CC(C)C1CCCCC1", "CC(C)C1CCCCCC1",
              "CCC(C)C1CCCCC1", "CCC(C)C1CCCC1", "CC1CCCCC1CC1CCCC1",
              "CCCC1CCCC1C", "CC1CCC(CC)CC1", "CCCCC1CCCCCC1", "CC1CC(C)CC1C",
              "CCC1CCCCCC1C", "CC(C)C1CCCC1C"]
    seen, out = set(), []
    for smi in cands:
        mol = Chem.MolFromSmiles(smi)
        can = Chem.MolToSmiles(mol)
        sizes = [len(r) for r in mol.GetRingInfo().AtomRings()]
        if can in seen or any(n < 5 for n in sizes) or mol.GetNumAtoms() > 14:
            continue
        seen.add(can)
        out.append(can)
    return out


LIBRARY_SMILES = _library_pool()


def box_icon(cx, cy, size, sw=1.3):
    """Thin-line isometric box, matching the Ersilia icon set (stroke only, no fill)."""
    h = size / 2
    q = size / 4
    top = [(cx, cy - h), (cx + h, cy - q), (cx, cy), (cx - h, cy - q)]
    pts = lambda P: " L".join(f"{a:.1f} {b:.1f}" for a, b in P)  # noqa: E731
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


def arrow_label(x1, x2, y, above, below, size=FS_SMALL, gap=8):
    """Muted label split around a horizontal arrow: one line above it, one below."""
    cx = (x1 + x2) / 2
    return (text(cx, y - gap, above, size=size, fill=INK, anchor="middle")
            + text(cx, y + gap + size * 0.72, below, size=size, fill=INK, anchor="middle"))


def library_circle(cx, cy, R, seed=5, dx=16, dy=15, bond=None):
    """Outlined circle over evenly spaced rows of small skeletal scaffolds.

    The rows run past the circle and are clipped by it, so edge scaffolds are cut:
    the circle is a window onto a larger chemical space.
    """
    import math
    import random
    rng = random.Random(seed)
    pool = list(LIBRARY_SMILES)
    rng.shuffle(pool)               # each scaffold used at most once
    clip = f"lib{seed}"
    out = [f'<defs><clipPath id="{clip}"><circle cx="{cx}" cy="{cy}" r="{R}"/></clipPath></defs>',
           f'<circle cx="{cx}" cy="{cy}" r="{R}" fill="{ACC_TINT}"/>',
           f'<g clip-path="url(#{clip})">']
    n_rows = int(R / dy) + 1
    for r in range(-n_rows, n_rows + 1):
        y = cy + r * dy
        shift = 0
        for c in range(-int(R / dx) - 2, int(R / dx) + 2):
            if (r + c) % 2:            # interleaved: cpd . cpd / . cpd . / cpd . cpd
                continue
            x = cx + c * dx + shift
            if math.hypot(x - cx, y - cy) > R + 12:
                continue
            assert pool, "not enough unique scaffolds for the library circle"
            smi = pool.pop()
            # generous box (boxes may overlap) so RDKit never shrinks a scaffold
            out.append(mol_svg(smi, x - dx, y - dy, 2 * dx, 2 * dy, bond=bond or LIB_BOND, flat=True))
    out.append("</g>")
    out.append(f'<circle cx="{cx}" cy="{cy}" r="{R}" fill="none" stroke="{INK}" '
               f'stroke-width="1.6"/>')
    return "".join(out)


# --------------------------------------------------------------------------- figure
DIMMED = 'opacity="0.45"'  # dropped descriptors (Select, Combine)


def build() -> str:
    s: list[str] = []
    add = s.append

    # layout of the lower bands
    band_y = 370
    tw, th = 262, 280                       # fit tiles
    ty = band_y + 18
    xs = [82 + i * (tw + 14) for i in range(4)]
    fit_band = (64, xs[-1] + tw + 18)       # x range

    # ---- zoom wedges (behind everything)
    fx0, fx1 = fit_band
    fl, fr, fb = FIT_X, FIT_X + FIT_W, FIT_Y + FIT_H
    # smooth S-curves (vertical tangents at both ends) from the Fit box to the band
    ym = (fb + band_y) / 2
    left = f"C{fl} {ym:.1f} {fx0} {ym:.1f} {fx0} {band_y}"
    right = f"C{fr} {ym:.1f} {fx1} {ym:.1f} {fx1} {band_y}"
    add(f'<path d="M{fl} {fb} L{fr} {fb} {right} L{fx0} {band_y} '
        f'C{fx0} {ym:.1f} {fl} {ym:.1f} {fl} {fb} Z" fill="{FIT_TINT}"/>')
    add(f'<path d="M{fl} {fb} {left} M{fr} {fb} {right}" stroke="{FIT}" '
        f'stroke-width="1.2" stroke-dasharray="4 4" stroke-linecap="round" fill="none"/>')

    # ---- chemical library, right of predict: a window onto a larger chemical space
    add(library_circle(LIB_CX, LIB_CY, LIB_R))
    # predict -> library -> score
    add(arrow_h(PRED_CX + PRED_R + 8, LIB_CX - LIB_R - 8, PRED_CY, ACC))

    # ---- labelled molecules: 2 columns x 5 rows, sorted by label (column-wise)
    rows, cw, row = 6, 96, 24
    px, pw = 64, 2 * cw + 16
    ph = rows * row + 14
    py = 245 - ph / 2
    add(rect(px, py, pw, ph, fill="#ffffff", stroke=BORDER))
    for k, (m, yv) in enumerate(TRAIN):
        c, r = divmod(k, rows)
        x0 = px + 8 + c * cw
        cy = py + 7 + row * r + row / 2
        lx = x0 + cw - 16
        svg, _, xmax = mol_svg(MOLECULES[m], x0, cy - row / 2, 50, row, bond=BOND, extent=True,
                               flat=True)
        add(svg)
        add(line(xmax + 7, cy, lx - 15, cy, LINE, 0.8))
        add(label_dot(lx, cy, yv))
    add(arrow_h(px + pw + 10, FIT_X - 8, 245, FIT))
    add(arrow_label(px + pw + 10, FIT_X - 8, 245, "Data used to", "train the model"))

    # ---- fit: square corners, lists the steps zoomed in below
    add(rect(FIT_X, FIT_Y, FIT_W, FIT_H, fill=FIT))
    add(text(FIT_X + 16, FIT_Y + 32, "Fit", size=FS_BOX, weight=700, fill="#ffffff"))
    for i, name in enumerate(["1) Describe", "2) Select", "3) Learn", "4) Combine"]):
        add(text(FIT_X + 16, FIT_Y + 62 + i * 23, name, size=FS_BODY, fill="#ffffff"))

    # ---- model
    mx = MODEL_X
    add(arrow_h(FIT_X + FIT_W + 8, mx - 8, 245, FIT))
    add(arrow_label(FIT_X + FIT_W + 8, mx - 8, 245, "Model is", "packed"))
    add(rect(mx, 190, MODEL_W, 110, fill="#ffffff", stroke=INK, sw=2))
    add(box_icon(mx + 60, 230, 50))
    add(text(mx + 60, 282, "Model", size=FS_BODY, weight=700, anchor="middle"))
    add(arrow_h(mx + MODEL_W + 8, PRED_CX - PRED_R - 8, 245, ACC))
    add(arrow_label(mx + MODEL_W + 8, PRED_CX - PRED_R - 8, 245, "Used to", "infer"))

    # ---- predict: a circle
    add(f'<circle cx="{PRED_CX}" cy="{PRED_CY}" r="{PRED_R}" fill="{ACC}"/>')
    # like the Fit box, the circle names the step it holds
    add(text(PRED_CX, PRED_CY - 2, "Predict", size=FS_BOX, weight=700,
             fill="#ffffff", anchor="middle"))
    add(text(PRED_CX, PRED_CY + 22, "5) Score", size=FS_BODY, fill="#ffffff",
             anchor="middle"))

    # ---- 5 · Score: white tile inside a reddish band, like the fit sections
    sx0, sx1 = SCORE_X0, SCORE_X0 + SCORE_W
    assert abs((sx0 + sx1) / 2 - LIB_CX) < 1, "library circle must be centred on the score band"
    add(arrow_v(LIB_CX, LIB_CY + LIB_R + 5, band_y - 5, ACC))
    add(rect(sx0, band_y, sx1 - sx0, th + 36, fill=ACC_TINT, stroke=ACC, sw=1.5))
    stx, stw = sx0 + 18, sx1 - sx0 - 36
    add(tile(stx, ty, stw, th, "5) Score"))
    bar_x, bar_w = stx + 66, stw - 66 - 16
    # the Ersilia reference (50k molecules) as a bell curve on the same axis as the bars:
    # its 90th and 99th percentiles land on rank 0.50 and 0.65, the 99th being the hit cutoff
    import math
    mu, sd = 0.317, 0.143                       # in bar-width units: p90 -> .50, p99 -> .65
    lh_s = FS_SMALL * 1.35
    cb, ch = ty + 98, 40                       # curve baseline and peak height
    gx = lambda u: bar_x + bar_w * u            # noqa: E731
    gy = lambda u: cb - ch * math.exp(-0.5 * ((u - mu) / sd) ** 2)  # noqa: E731
    us = [i / 200 for i in range(201)]
    def area(u0, u1, fill):
        pts = [u for u in us if u0 <= u <= u1] + [u1]
        d = f"M{gx(u0):.1f} {cb:.1f} " + " ".join(f"L{gx(u):.1f} {gy(u):.1f}" for u in pts)
        return f'<path d="{d} L{gx(u1):.1f} {cb:.1f} Z" fill="{fill}"/>'
    add(area(0, 1, TRACK))
    add(area(0.50, 1, tint(ACC, 0.3)))
    add(area(0.65, 1, ACC))
    def outline(u0, u1, colour, sw_):
        pts = [u for u in us if u0 <= u <= u1] + [u1]
        return ('<path d="M' + " L".join(f"{gx(u):.1f} {gy(u):.1f}" for u in pts)
                + f'" fill="none" stroke="{colour}" stroke-width="{sw_}" '
                'stroke-linecap="round"/>')
    add(outline(0, 0.50, GREY, 1.2))
    add(outline(0.50, 0.65, tint(ACC, 0.6), 1.6))
    add(outline(0.65, 1, ACC, 2.2))       # the top 1%, thin but traced in red
    add(line(bar_x, cb, bar_x + bar_w, cb, GREY, 1))
    # what the curve is: the Ersilia reference, named on its left
    for i, w_ in enumerate(["Ersilia", "Ref."]):          # centred over the structures
        add(text(stx + 34, cb - ch / 2 + 2 + (i - 0.5) * lh_s, w_, size=FS_SMALL,
                 fill=INK, anchor="middle"))
    # each cutoff as a bracket over the tail it opens: a dashed riser, then a rule running
    # right to the end of the axis with its label sitting on it
    y10, y1 = cb - ch + 2, cb - 15
    end = gx(1)
    add(line(gx(0.50), cb, gx(0.50), y10, tint(ACC, 0.5), 1.2, extra='stroke-dasharray="3 2"'))
    add(line(gx(0.50), y10, end, y10, tint(ACC, 0.5), 1.2))
    add(line(end, y10 - 3, end, y10 + 3, tint(ACC, 0.5), 1.2))
    add(text(end, y10 - 5, "top 10%", size=FS_SMALL, fill=tint(ACC, 0.6), anchor="end"))
    add(line(gx(0.65), y1, end, y1, ACC, 1.2))
    add(line(end, y1 - 3, end, y1 + 3, ACC, 1.2))
    add(text(end, y1 - 5, "top 1%", size=FS_SMALL, weight=700, fill=ACC, anchor="end"))
    list_top = cb + 6
    row_h = (ty + th - 8 - list_top) / len(RANKED)
    for k, (m, frac, hit) in enumerate(RANKED):
        cy = list_top + k * row_h + row_h / 2
        add(mol_svg(MOLECULES[m], stx + 4, cy - 18, 60, 36, bond=BOND, flat=True))
        add(rect(bar_x, cy - 6, bar_w, 12, fill=TRACK, rx=3))
        # red past the hit cutoff (top 1%), light red in the top 10%, grey below
        tone = ACC if frac >= 0.65 else tint(ACC, 0.4) if frac >= 0.50 else GREY
        add(rect(bar_x, cy - 6, bar_w * frac, 12, fill=tone, rx=3))
    # the hit cutoff (p99 of the reference) runs from the curve down through the bars
    add(line(gx(0.65), y1, gx(0.65), list_top + len(RANKED) * row_h, ACC, 1.2,
             extra='stroke-dasharray="3 2"'))

    # ---- fit internals band
    add(rect(fx0, band_y, fx1 - fx0, th + 36, fill=FIT_TINT, stroke=FIT, sw=1.5))
    cap = ty + th - 14            # caption baseline (last line)
    cw_ = tw - 28                 # caption width
    names_x = 14                  # offsets inside a tile
    strip_x = names_x + text_width("CheMeleon", FS_BODY, bold=True) + 12

    # 1 Describe: one feature vector per descriptor
    x = xs[0]
    add(tile(x, ty, tw, th, "1) Describe"))
    pitch = 5
    n_feat = int((tw - 14 - strip_x) // pitch)
    import random
    rng = random.Random(7)
    bits = [1 if rng.random() < 0.3 else 0 for _ in range(n_feat)]
    vals = [rng.uniform(3, 16) for _ in range(n_feat)]
    emb = [[rng.random() for _ in range(n_feat)] for _ in range(3)]
    rows_d = [("Morgan", "bits"), ("RDKit", "vals"), ("CheMeleon", 0), ("CLAMP", 1), ("CDDD", 2)]
    for r, (name, kind) in enumerate(rows_d):
        base = ty + 70 + r * 34
        add(text(x + names_x, base, name, size=FS_BODY, weight=700))
        for c in range(n_feat):
            cx = x + strip_x + c * pitch
            if kind == "bits":
                add(rect(cx, base - 14, pitch - 1, 16, fill=INK if bits[c] else "#e3e8ef"))
            elif kind == "vals":
                add(rect(cx, base + 2 - vals[c], pitch - 1, vals[c], fill=INK))
            else:
                add(rect(cx, base - 14, pitch - 1, 16, fill=FIT,
                         extra=f'fill-opacity="{0.12 + 0.8 * emb[kind][c]:.2f}"'))
    # caption words coloured like the features they name (placed word by word)
    lh = FS_SMALL * 1.35
    wx = x + 14
    for w_, c_ in [("Fingerprints", INK), (", ", INK), ("Descriptors", INK)]:
        add(text(wx, cap - lh, w_.strip(), size=FS_SMALL, fill=c_)
            if w_.strip() == w_ else
            text(wx, cap - lh, w_.rstrip(), size=FS_SMALL, fill=c_))
        wx += text_width(w_, FS_SMALL)
    add(text(x + 14, cap, "Embeddings", size=FS_SMALL, fill=FIT))

    # 2 Select
    x = xs[1]
    add(tile(x, ty, tw, th, "2) Select"))
    screen = [("Morgan", .70, True), ("RDKit", .56, False), ("CheMeleon", .86, True),
              ("CLAMP", .78, True), ("CDDD", .48, False)]    # same order as Describe
    bar_w = tw - strip_x - 14
    for r, (name, frac, kept) in enumerate(screen):
        base = ty + 70 + r * 34
        add(text(x + names_x, base, name, size=FS_BODY, weight=700 if kept else 400))
        add(f'<g {"" if kept else DIMMED}>')
        add(rect(x + strip_x, base - 11, bar_w, 12, fill=TRACK, rx=3))
        add(rect(x + strip_x, base - 11, bar_w * frac, 12, fill=FIT if kept else GREY, rx=3))
        add("</g>")
    add(caption(x + 14, cap, cw_, "Keep up to 3 that add signal"))

    # 3 Learn
    x = xs[2]
    cx = x + tw / 2
    add(tile(x, ty, tw, th, "3) Learn"))
    # preprocessing, as one line on a grey chip
    prep = "Impute, Scale, Filter"
    pw0 = text_width(prep, FS_SMALL, True) + 24
    add(rect(cx - pw0 / 2, ty + 52, pw0, 26, fill=TRACK, rx=6))
    add(text(cx, ty + 70, prep, size=FS_SMALL, weight=700, anchor="middle"))
    add(arrow_v(cx, ty + 84, ty + 103))
    # algorithm boxes; icons sit outside: left of the left column, right of the right one
    algos = [("XGBoost", True), ("RF", True), ("Linear", False), ("SVM", False)]
    bw_, gap_, iw, ig = 94, 8, 16, 4
    for k, (name, solid) in enumerate(algos):
        r, c = divmod(k, 2)
        ax, ay = cx - bw_ - gap_ / 2 + c * (bw_ + gap_), ty + 108 + r * 38
        if solid:
            add(rect(ax, ay, bw_, 30, fill=FIT, rx=6))
        else:
            add(rect(ax + 0.75, ay + 0.75, bw_ - 1.5, 28.5, fill="#ffffff", stroke=FIT, sw=1.5,
                     rx=6, extra='stroke-dasharray="4 3"'))
        # centre the icon in the gap between the box and the tile edge
        gx0, gx1 = (x, ax) if c == 0 else (ax + bw_, x + tw)
        ix = (gx0 + gx1) / 2 - iw / 2
        add(algo_icon(name, ix, ay + 8, FIT))
        add(text(ax + bw_ / 2, ay + 21, name, size=FS_BODY, weight=700,
                 fill="#ffffff" if solid else INK, anchor="middle"))
    add(arrow_v(cx, ty + 182, ty + 200))
    pool = "Calibrate + Pool"
    pw_ = text_width(pool, FS_SMALL, True) + 28
    add(rect(cx - pw_ / 2, ty + 204, pw_, 28, fill="#ffffff", stroke=INK, sw=1.6, rx=14))
    add(text(cx, ty + 223, pool, size=FS_SMALL, weight=700, anchor="middle"))
    add(caption(x + 14, cap, cw_, "Algorithms picked from the data"))

    # 4 Combine
    x = xs[3]
    add(tile(x, ty, tw, th, "4) Combine"))
    # same five rows, same order as Describe and Select, drawn as Select's bars. Dropped
    # descriptors get an empty track (weight 0); kept ones always show some fill.
    comb = [("Morgan", .18, True), ("RDKit", 0, False), ("CheMeleon", .82, True),
            ("CLAMP", .50, True), ("CDDD", 0, False)]
    pr = 18
    trunk = x + tw - 14 - pr                      # p sits on the trunk, bottom right
    lh_c = FS_SMALL * 1.35                      # p centred on the two caption lines
    pcx, pcy = trunk, cap - lh_c / 2 - FS_SMALL * 0.35
    cw_bar = trunk - 24 - (x + strip_x)
    mids = []
    for r, (name, frac, ok) in enumerate(comb):
        base = ty + 70 + r * 34
        mid = base - 5
        add(text(x + names_x, base, name, size=FS_BODY, weight=700 if ok else 400))
        add(f'<g {"" if ok else DIMMED}>')
        add(rect(x + strip_x, base - 11, cw_bar, 12, fill=TRACK, rx=3))
        if frac:
            add(rect(x + strip_x, base - 11, cw_bar * frac, 12, fill=FIT, rx=3))
        add("</g>")
        if ok:
            mids.append(mid)
    # each branch runs right, bends down into the trunk with a rounded elbow, and joins p
    rr = 7
    for mid in mids:
        add(f'<path d="M{x + strip_x + cw_bar + 5:.1f} {mid:.1f} H{trunk - rr:.1f} '
            f'Q{trunk:.1f} {mid:.1f} {trunk:.1f} {mid + rr:.1f} V{pcy - pr:.1f}" fill="none" '
            f'stroke="{tint(FIT, 0.65)}" stroke-width="1.2" stroke-linecap="round"/>')
    add(f'<circle cx="{pcx}" cy="{pcy}" r="{pr}" fill="{tint(FIT, 0.25)}" stroke="{FIT}" '
        f'stroke-width="1.6"/>')
    add(text(pcx, pcy + 7, "p", size=FS_TILE, weight=700, anchor="middle"))
    add(caption(x + 14, cap, cw_, "Weights per molecule\nOut-of-domain vetoed"))

    body = f'<g transform="translate(0 {-TOP})">' + "\n".join(s) + "</g>"
    return (f'<svg xmlns="http://www.w3.org/2000/svg" width="{PAGE_W_MM}mm" '
            f'height="{PAGE_W_MM * H / W:.2f}mm" '
            f'viewBox="0 0 {W} {H}">\n<rect width="{W}" height="{H}" fill="#ffffff"/>\n'
            f"{body}\n</svg>\n")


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
    colors = stylia.ArticleColors()
    mode_colors = {"none": colors.silver, "fast": colors.cobalt, "slow": colors.crimson}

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
                    color=colors.black,
                    linewidth=stylia.LINEWIDTH_THICK,
                    zorder=5,
                )

        if score_col == "aupr":
            for xi, b in zip(x, benchmark_names):
                ax.hlines(
                    expected_aupr[b],
                    xi - group_half_width,
                    xi + group_half_width,
                    color=colors.black,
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
        Line2D([0], [0], color=colors.black, linewidth=stylia.LINEWIDTH_THICK,
               label="Polaris LeaderBoard Best")
    )
    legend_handles.append(
        Line2D([0], [0], color=colors.black, linewidth=stylia.LINEWIDTH_THICK, linestyle="--",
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
                    "color": colors.black}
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

    buf = io.StringIO()
    fig.savefig(buf, format="svg", transparent=False, metadata={"Date": None})
    width_mm, height_mm = (float(v) * 25.4 for v in fig.get_size_inches())
    frame = panel_axes[0].get_position()
    return buf.getvalue(), width_mm, height_mm, label_x * width_mm, (frame.x0 * width_mm, frame.x1 * width_mm)


# =============================================================================
# Assembly: scheme on top, benchmark panels below, one SVG -> PDF and PNG
# =============================================================================

TOP_PAD_MM = 5.0  # room above the scheme for the letter a
GAP_MM = 2.0  # between the bottom of the scheme and the legend of panels b and c
SCHEME_MARGIN = 64  # canvas px of white margin left and right of the scheme content (make_figure.py layout)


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
    scheme = build()
    ratios = [r for _, r in _DRAWN]
    shrunk = sorted({smi for smi, r in _DRAWN if r < 0.98 * max(ratios)})
    if shrunk:
        print("warning: drawn smaller than the common bond length:", ", ".join(shrunk))
    # The scheme is scaled so that its content (inside SCHEME_MARGIN) spans the plot frames of b
    # and c exactly. The frame edges depend on the tick labels, not on the figure height, so a
    # first draw finds them and a second draws b+c as tall as the scaled scheme.
    _, _, _, _, (frame_x0, frame_x1) = build_bars(PAGE_W_MM * H / W)
    mm_per_px = (frame_x1 - frame_x0) / (W - 2 * SCHEME_MARGIN)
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
    print(f"wrote {', '.join(os.path.relpath(p, repo_root) for p in (OUT_SVG, OUT_PDF, OUT_PNG))}")


if __name__ == "__main__":
    main()

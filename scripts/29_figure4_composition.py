"""Step 29: compose Figure 4 (the endpoint atlas) from its three panels, with panel letters.

The panels are made by steps 26, 27 and 28 as separate vector PDFs. This step places them on one page,
keeping them vector, and adds the letters a, b and c:

    a  endpoint atlas legend map     output/26_atlas_legend_panel/pdf/26_atlas_legend.pdf       60 x 90 mm
    b  15 compound level maps        output/27_atlas_compound_panel/pdf/27_atlas_compounds.pdf  120 x 90 mm
    c  MolPort screening pipeline    output/28_molport_pipeline/pdf/28_molport_pipeline.pdf      180 x 60 mm

Each row gets a band above it for its letters, so no letter sits on a map. The page is 180 mm wide
(Nature double column) and 158 mm tall. Letters are bold lowercase Arial at 8 pt (Nature style; user
decision 2026-12-27), embedded as text.

Models: none run here.

    python 29_figure4_composition.py

Outputs (output/29_figure4_composition/)
    pdf/Figure4.pdf   vector page (the level maps' colour field and contours are raster inside, at 600 dpi)
    pdf/Figure4.ai    the same file under the name the manuscript folder uses; Illustrator opens it as a PDF
    png/Figure4.png   600 dpi preview
"""

import os
import shutil
import sys

import pymupdf

root = os.path.dirname(os.path.abspath(__file__))
sys.path.append(os.path.join(root, "..", "src"))

output_root = os.path.join(root, "..", "output")
output_dir = os.path.join(output_root, "29_figure4_composition")
pdf_dir = os.path.join(output_dir, "pdf")
png_dir = os.path.join(output_dir, "png")
os.makedirs(pdf_dir, exist_ok=True)
os.makedirs(png_dir, exist_ok=True)

MM = 72 / 25.4  # PDF points per millimetre
PAGE_WIDTH_MM = 180.0
LETTER_BAND_MM = 4.0  # space above each row for its letters
LETTER_SIZE_PT = 8
LETTER_INSET_MM = 1.0  # from the panel's left edge
LETTER_RAISE_MM = 0.9  # baseline above the panel's top edge
PNG_DPI = 600

# (letter, panel PDF, left, top, width, height) in mm; tops are measured without the letter bands.
PANELS = [
    (
        "a",
        os.path.join(
            output_root, "26_atlas_legend_panel", "pdf", "26_atlas_legend.pdf"
        ),
        0,
        0,
        60,
        90,
    ),
    (
        "b",
        os.path.join(
            output_root, "27_atlas_compound_panel", "pdf", "27_atlas_compounds.pdf"
        ),
        60,
        0,
        120,
        90,
    ),
    (
        "c",
        os.path.join(
            output_root, "28_molport_pipeline", "pdf", "28_molport_pipeline.pdf"
        ),
        0,
        90,
        180,
        60,
    ),
]


def bold_font_file():
    """Return the path of the Arial Bold font that stylia ships, so letters match the panels' type.

    Raises
    ------
    FileNotFoundError
        If the installed stylia has no ``fonts/Arial Bold.ttf``.
    """
    import stylia

    path = os.path.join(os.path.dirname(stylia.__file__), "fonts", "Arial Bold.ttf")
    if not os.path.exists(path):
        raise FileNotFoundError(f"Arial Bold not found in stylia: {path}")
    return path


def compose():
    """Place the three panels and their letters on one page and save the PDF, the .ai copy and the PNG."""
    font = bold_font_file()
    rows = sorted({top for _, _, _, top, _, _ in PANELS})
    page_height = max(top + h for _, _, _, top, _, h in PANELS) + LETTER_BAND_MM * len(
        rows
    )
    doc = pymupdf.open()
    page = doc.new_page(width=PAGE_WIDTH_MM * MM, height=page_height * MM)
    for letter, path, left, top, width, height in PANELS:
        if not os.path.exists(path):
            raise FileNotFoundError(
                f"panel {letter} is missing: run its step first ({path})"
            )
        # Every row is pushed down by the bands of the rows above it, plus its own.
        y0 = top + LETTER_BAND_MM * (rows.index(top) + 1)
        src = pymupdf.open(path)
        sw, sh = src[0].rect.width / MM, src[0].rect.height / MM
        if abs(sw - width) > 0.5 or abs(sh - height) > 0.5:
            print(
                f"warning: panel {letter} is {sw:.1f} x {sh:.1f} mm, placed at {width} x {height} mm"
            )
        page.show_pdf_page(
            pymupdf.Rect(left * MM, y0 * MM, (left + width) * MM, (y0 + height) * MM),
            src,
            0,
            keep_proportion=False,
        )
        page.insert_text(
            ((left + LETTER_INSET_MM) * MM, (y0 - LETTER_RAISE_MM) * MM),
            letter,
            fontsize=LETTER_SIZE_PT,
            fontname="ArialBold",
            fontfile=font,
        )
    pdf_path = os.path.join(pdf_dir, "Figure4.pdf")
    doc.save(pdf_path, garbage=4, deflate=True)
    shutil.copyfile(pdf_path, os.path.join(pdf_dir, "Figure4.ai"))
    doc[0].get_pixmap(dpi=PNG_DPI).save(os.path.join(png_dir, "Figure4.png"))
    print(f"Figure 4: {PAGE_WIDTH_MM:.0f} x {page_height:.0f} mm -> {output_dir}")


if __name__ == "__main__":
    compose()

"""Merge the Figure 1 v2 panel PNGs into one preview image with panel letters.

Layout v2 (2026-12-03), a 180 x ~116 mm page in two columns. A layout preview only: the publication
figure is assembled in Illustrator from the vector PDFs. Panels are pasted at their own 600 dpi
size, never rescaled.

- Left column, 50% of the width (90 mm): a, the hand-drawn schematic (an empty box), over f
  (runtime, image size, output dimension). a is exactly as wide as what f draws.
- Right column, 50% (90 mm): b (16 x 16 waffle) beside c (output type) stacked over d (source
  type); below them e, four donuts in a row from b's left edge (biomedical area, publication type,
  licence, architecture); then g (Hub timeline).
- Height: a is 84 mm tall. On the right, e sits at the bottom of a; b (square grid) is at the top,
  and c and d stretch over the whole row above e. The bottom row (f, g) is about 30 mm.

The v1 preview (tools/assemble_figure1.py, output/figure1/figure1_preview.png) is left untouched.
Requires steps 01 and 01b to have been run. Output: output/figure1/figure1_preview_v2.png
"""

import os

import numpy as np
from matplotlib import font_manager
from PIL import Image, ImageChops, ImageDraw, ImageFont

root = os.path.dirname(os.path.abspath(__file__))
metadata_dir = os.path.join(root, "..", "output", "01_models_metadata", "png")
timeline_dir = os.path.join(root, "..", "output", "01b_community_stats", "png")
outpath = os.path.join(root, "..", "output", "figure1")
os.makedirs(outpath, exist_ok=True)

DPI = 600
PAGE_WIDTH_MM = 180.0
LEFT_COLUMN_MM = 0.5 * PAGE_WIDTH_MM   # a and f
GAP_MM = 2.0                           # between b's row and e, and below the top block
A_HEIGHT_MM = 81.0                     # the schematic box, and the right column beside it
E_GAP_MM = 4.5                         # gap between d's axis title and e's rings
TOP_PAD_MM = 2.0                       # space above b's squares and c's frame, below their letters
DONUT_DROP_MM = 3.0                    # the donuts sit this much lower than e's slot (letter stays)
LETTER_X_MM = 86.0                     # shared x of the letters b, e and g
BCD_DROP_MM = 3.0                      # b, c and d sit this much lower than their slots (letters stay)
LETTER_MM = 2.5                        # room for a panel letter left of a panel

WAFFLE = "task_subtask_waffle_v2"
STACK = ["output_by_subtask_v2", "source_type_by_subtask_v2"]
DONUTS = ["biomedical_area_donut_v2", "publication_type_donut_v2", "license_class_donut_v2",
          "docker_architecture_v2"]
TECH = ["runtime_100_v2", "image_size_v2", "output_dimension_v2"]
TIMELINE = os.path.join(timeline_dir, "hub_timeline_v2.png")


def px(mm: float) -> int:
    return round(mm / 25.4 * DPI)


def mm(pixels: int) -> float:
    return pixels * 25.4 / DPI


def load(name: str) -> Image.Image:
    path = name if os.path.isabs(name) else os.path.join(metadata_dir, f"{name}.png")
    return Image.open(path).convert("RGB")


def ink_columns(image: Image.Image) -> tuple[int, int]:
    """First and one-past-last pixel columns of ``image`` that are not white."""
    left, _, right, _ = ImageChops.difference(image, Image.new("RGB", image.size, "white")).getbbox()
    return left, right


def ink_rows(image: Image.Image) -> tuple[int, int]:
    """First and last pixel rows of ``image`` that are not white."""
    _, top, _, bottom = ImageChops.difference(image, Image.new("RGB", image.size, "white")).getbbox()
    return top, bottom - 1


def ink_crop(image: Image.Image) -> Image.Image:
    """``image`` cropped to its non-white columns (full height kept)."""
    left, right = ink_columns(image)
    return image.crop((left, 0, right, image.height))


def grid_bottom(waffle: Image.Image, min_gap_mm: float = 0.8) -> int:
    """Last pixel row of the waffle's squares: the end of the first white band taller than
    ``min_gap_mm`` (the gaps between rows of squares are narrower; the one above the legend is not)."""
    inked = np.asarray(waffle.convert("L")).min(axis=1) < 250
    rows = np.flatnonzero(inked)
    gaps = np.flatnonzero(np.diff(rows) > px(min_gap_mm))
    return int(rows[gaps[0]]) if len(gaps) else int(rows[-1])


def ink_crop_rows(image: Image.Image) -> Image.Image:
    """``image`` cropped to its non-white rows (full width kept)."""
    top, bottom = ink_rows(image)
    return image.crop((0, top, image.width, bottom + 1))


def axis_columns(image: Image.Image) -> tuple[int, int]:
    """First and last pixel columns holding a vertical axis line (dark over half the height)."""
    dark = np.asarray(image.convert("L")) < 90
    counts = dark.sum(axis=0)
    columns = np.flatnonzero(counts > 0.5 * counts.max())
    return int(columns.min()), int(columns.max())


def axis_rows(image: Image.Image) -> tuple[int, int]:
    """First and last pixel rows holding a horizontal axis line: the top and bottom of the axes."""
    dark = np.asarray(image.convert("L")) < 90
    counts = dark.sum(axis=1)
    rows = np.flatnonzero(counts > 0.5 * counts.max())
    return int(rows.min()), int(rows.max())


def paste(page: Image.Image, image: Image.Image, x: int, y: int) -> None:
    """Darker-of paste, so a panel's white margin never hides a neighbour's drawing."""
    box = (x, y, x + image.width, y + image.height)
    page.paste(ImageChops.darker(page.crop(box), image), (x, y))


def letter_font() -> tuple[ImageFont.FreeTypeFont, int]:
    """Arial at 8 pt (the Nature panel-letter size), bold, and the stroke width to draw it with.

    Uses Arial Bold when it is installed. Otherwise it falls back to Arial Regular drawn with a thin
    outline, so the letters still read as bold in the preview (the final figure is set in Illustrator).
    """
    size = px(8 * 25.4 / 72)
    for name in ["Arial Bold", "Arial-Bold", "Arial_Bold", "arialbd"]:
        try:
            return ImageFont.truetype(name, size), 0
        except OSError:
            pass
    path = font_manager.findfont(font_manager.FontProperties(family="Arial"),
                                 fallback_to_default=False)
    if "arial" not in os.path.basename(path).lower():
        raise RuntimeError("Arial is not installed; the panel letters must be set in Arial")
    print("note: Arial Bold not found, using Arial Regular with an outline for the panel letters")
    return ImageFont.truetype(path, size), max(1, px(0.06))


def main() -> None:
    page_w, letter = px(PAGE_WIDTH_MM), px(LETTER_MM)
    x_right, gap = px(LEFT_COLUMN_MM), px(GAP_MM)
    font, stroke = letter_font()

    # The right column is cropped to what it draws, so it stacks without white margins.
    waffle = ink_crop_rows(load(WAFFLE))
    stack = [ink_crop_rows(load(n)) for n in STACK]
    donuts = [ink_crop_rows(ink_crop(load(n))) for n in DONUTS]
    tech = [load(n) for n in TECH]
    timeline = load(TIMELINE)
    letters = []
    placed = []  # (image, x, y)

    # One right axis line for c, d, e and g: as far right as g's tick numbers allow, so that they
    # end at the page edge.
    right_axis = page_w - (ink_columns(timeline)[1] - axis_columns(timeline)[1])

    # Right column, b's row: b after its letter.
    x_waffle = x_right + letter
    # c and d: their letters sit right after b, their right axis is the shared right axis line, and
    # they are drawn wide enough (_V2_STACK_WIDTH_MM) to reach from just right of their letters.
    c_letter_x = x_waffle + waffle.width
    x_stack = right_axis - max(axis_columns(im)[1] for im in stack)
    c_ink_left = x_stack + min(ink_columns(im)[0] for im in stack)
    room = c_ink_left - (c_letter_x + font.getbbox("c", stroke_width=stroke)[2])
    print(f"c/d start {mm(room):.2f} mm right of their letters")
    if room < 0:
        raise ValueError(f"c and d run {mm(-room):.1f} mm into their letters")
    # Heights: e sits at the bottom of a, b's row takes everything above it less E_GAP_MM. b keeps
    # its square grid at the top; c and d are rendered tall enough (_V2_STACK_HEIGHT_MM) to span
    # the whole row, c's frame level with b's squares and d's axis title at the row's bottom.
    a_h = px(A_HEIGHT_MM)
    top_h = a_h + gap
    donut_h = max(im.height for im in donuts)
    y_donuts = y_e = a_h - donut_h
    row_bottom = y_donuts - px(E_GAP_MM)
    top_pad = px(TOP_PAD_MM)
    drop = px(BCD_DROP_MM)
    placed.append((waffle, x_waffle, top_pad + drop))
    letters.append(("b", px(LETTER_X_MM), 0))
    y_c = top_pad + ink_rows(waffle)[0] - axis_rows(stack[0])[0]
    # d's x-axis line is level with the bottom of b's last row of squares.
    y_d = top_pad + grid_bottom(waffle) - axis_rows(stack[1])[1]
    cd_gap = y_d - (y_c + stack[0].height)
    print(f"c-d gap {mm(cd_gap):.2f} mm (tune _V2_STACK_HEIGHT_MM to change it)")
    if cd_gap < 0:
        raise ValueError(f"c and d overlap by {mm(-cd_gap):.1f} mm")
    for name, im, y, letter_y in zip("cd", stack, (y_c, y_d), (0, y_d)):
        placed.append((im, x_stack, y + drop))
        letters.append((name, c_letter_x, letter_y))
    row_b_h = row_bottom

    # e: the donuts run from where b's squares start to c and d's right axis, beside their letter.
    e_left = x_waffle + ink_columns(waffle)[0]
    e_right = right_axis + 1
    spare = (e_right - e_left) - sum(im.width for im in donuts)
    if spare < 0:
        raise ValueError(f"the donuts are {mm(-spare):.1f} mm too wide for the right column")
    donut_gap = spare / (len(donuts) - 1)
    x = e_left
    for im in donuts:
        placed.append((im, round(x), y_donuts + px(DONUT_DROP_MM)))
        x += im.width + donut_gap
    letters.append(("e", px(LETTER_X_MM), y_e))

    # Bottom row: f in the left column, g ending at the page edge.
    y_bottom = top_h
    x = letter
    for im in tech:
        placed.append((im, x, y_bottom))
        x += im.width
    f_end = x
    # g: its left axis line is where b's squares and e's donuts start; its width
    # (TIMELINE_V2_CELLS, step 01b) is tuned so that its right axis line is then the shared one.
    x_time = e_left - axis_columns(timeline)[0]
    f_ink_end = f_end - tech[-1].width + ink_columns(tech[-1])[1]
    g_ink_start = x_time + ink_columns(timeline)[0]
    g_letter_x = px(LETTER_X_MM)     # shared with b and e; it sits above g's first track name
    print(f"f's drawing ends at {mm(f_ink_end):.1f} mm; g's letter at {mm(g_letter_x):.1f} mm, "
          f"g's drawing from {mm(g_ink_start):.1f} mm")
    if g_letter_x < f_ink_end + px(0.5):
        print(f"warning: g's letter and labels need {mm(f_ink_end + px(0.5) - g_letter_x):.1f} mm "
              f"more room; narrow f (_V2_TECH_ROW_WIDTH_MM)")
    g_overrun = x_time + ink_columns(timeline)[1] - page_w
    if abs(g_overrun) > px(0.2):
        print(f"warning: g's right axis is {mm(g_overrun):+.2f} mm off the shared right axis "
              f"line; adjust TIMELINE_V2_CELLS")
    if f_end > x_right or g_overrun > px(0.2):
        raise ValueError("f or g does not fit its column")
    donut_bottom = y_donuts + px(DONUT_DROP_MM) + donut_h
    print(f"donuts end {mm(y_bottom - donut_bottom):.2f} mm above the bottom row's top")
    # g is shifted down so that the top and bottom of its tracks line up with the axes of f.
    f_top, f_bottom = axis_rows(tech[0])
    g_top, g_bottom = axis_rows(timeline)
    y_time = y_bottom + f_top - g_top
    if abs((g_bottom - g_top) - (f_bottom - f_top)) > px(0.15):
        print(f"warning: g's tracks span {mm(g_bottom - g_top):.2f} mm, f's axes "
              f"{mm(f_bottom - f_top):.2f} mm; adjust TIMELINE_V2_CELLS")
    placed.append((timeline, x_time, y_time))
    letters += [("f", 0, y_bottom), ("g", g_letter_x, y_bottom)]

    # a: exactly as wide as what f draws, as tall as the top block less the gap.
    a_left = letter + ink_columns(tech[0])[0]
    a_right = f_end - tech[-1].width + ink_columns(tech[-1])[1]
    a_box = (a_left, 0, a_right, a_h)
    letters.append(("a", 0, 0))

    page_h = max([y_time + timeline.height] + [y_bottom + im.height for im in tech])
    page = Image.new("RGB", (page_w, page_h), "white")
    draw = ImageDraw.Draw(page)
    draw.rectangle(a_box, outline=(150, 150, 150), width=px(0.2))
    for im, x, y in placed:
        paste(page, im, x, y)
    for name, lx, ly in letters:
        draw.text((lx, ly), name, fill="black", font=font, stroke_width=stroke,
                  stroke_fill="black")

    print(f"a: {mm(a_box[2] - a_box[0]):.1f} x {mm(a_box[3] - a_box[1]):.1f} mm; "
          f"f ends at {mm(f_end):.1f} mm; b {mm(waffle.width):.1f} x {mm(waffle.height):.1f} mm "
          f"in a {mm(row_b_h):.1f} mm row; c+d {mm(sum(im.height for im in stack)):.1f} mm tall; "
          f"donut gap {mm(donut_gap):.1f} mm; left line (b, e, g) at {mm(e_left):.1f} mm, "
          f"right axis line (c, d, e, g) at {mm(right_axis):.1f} mm")
    path = os.path.join(outpath, "figure1_preview_v2.png")
    page.save(path, dpi=(DPI, DPI))
    print(f"page {mm(page_w):.1f} x {mm(page_h):.1f} mm -> {os.path.relpath(path)}")


if __name__ == "__main__":
    main()

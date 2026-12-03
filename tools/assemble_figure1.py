"""Merge the Figure 1 panel PNGs into one preview image with panel letters.

A layout preview only: the publication figure is assembled in Illustrator from the vector PDFs,
and the panels themselves carry no letters (docs/figure_conventions.md). Panels are pasted at
their own 600 dpi size, never rescaled, so what is seen here is their true relative size on a
180 mm page. Panel a (the schematic) is drawn by hand and appears as an empty box.

Requires steps 01 and 01b to have been run. Output: output/figure1/figure1_preview.png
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
ROW_GAP_MM = 1.0  # between rows; panel letters sit in the top-left corner of each panel
SCHEMATIC = None  # panel a: no file, an empty box filling the width left by panel b

# Each row is a list of (letter, [panel files]); files sharing a letter sit side by side.
ROWS = [
    [("a", [SCHEMATIC]), ("b", [os.path.join(timeline_dir, "hub_timeline.png")])],
    [(letter, [os.path.join(metadata_dir, f"{name}.png")]) for letter, name in [
        ("c", "task_subtask_waffle"),
        ("d", "output_by_subtask"),
        ("e", "source_type_by_subtask"),
    ]],
    [
        ("f", [os.path.join(metadata_dir, f"{name}.png") for name in
               ("biomedical_area_donut", "license_class_donut", "docker_architecture")]),
        ("g", [os.path.join(metadata_dir, f"{name}.png") for name in
               ("runtime_100", "image_size", "output_dimension")]),
    ],
]


def px(mm: float) -> int:
    return round(mm / 25.4 * DPI)


def mm(pixels: int) -> float:
    return pixels * 25.4 / DPI


def ink_columns(image: Image.Image) -> tuple[int, int]:
    """First and one-past-last pixel columns of ``image`` that are not white."""
    left, _, right, _ = ImageChops.difference(image, Image.new("RGB", image.size, "white")).getbbox()
    return left, right


def align_to(images: list, reference: Image.Image) -> Image.Image:
    """Lay ``images`` out as one block as wide as ``reference``, matching its drawn extremes.

    The first image's ink starts where the reference's ink starts, the last one's ink ends where the
    reference's ink ends, and the others are spaced evenly between them.
    """
    left, right = ink_columns(reference)
    parts = [im.crop((ink_columns(im)[0], 0, ink_columns(im)[1], im.height)) for im in images]
    gap = (right - left - sum(p.width for p in parts)) / (len(parts) - 1)
    if gap < 0:
        raise ValueError("the panels do not fit between the reference panel's extremes")
    block = Image.new("RGB", (reference.width, max(p.height for p in parts)), "white")
    x = left
    for part in parts:
        block.paste(part, (round(x), 0))
        x += part.width + gap
    return block


def axis_columns(image: Image.Image) -> tuple[int, int]:
    """First and last pixel columns holding a vertical axis line (dark over half the height)."""
    dark = np.asarray(image.convert("L")) < 90
    columns = np.flatnonzero(dark.sum(axis=0) > 0.5 * image.height)
    return int(columns.min()), int(columns.max())


def align_axes(first: Image.Image, second: Image.Image, below: list, shift: int = 0) -> list:
    """Place two panels so that their outer axes match those of the panels ``below`` them.

    ``first``'s left axis goes over the left axis of ``below[0]`` and ``second``'s right axis over
    the right axis of ``below[-1]``. ``shift`` is how far (pixels, negative = left) the row below
    starts from where this row's blocks start. Returns the two as blocks that together span the
    page from where they start.
    """
    width = sum(im.width for im in below) + shift
    left = shift + axis_columns(below[0])[0]
    right = shift + sum(im.width for im in below) - below[-1].width + axis_columns(below[-1])[1]
    x_first = left - axis_columns(first)[0]
    x_second = right - axis_columns(second)[1]
    if x_first < 0 or x_first + ink_columns(first)[1] > x_second + ink_columns(second)[0]:
        raise ValueError("the panels do not fit between the axes of the row below")
    block_first = Image.new("RGB", (x_second, first.height), "white")
    block_first.paste(first, (x_first, 0))
    block_second = Image.new("RGB", (width - x_second, second.height), "white")
    block_second.paste(second, (0, 0))
    return [block_first, block_second]


def g_start_px() -> int:
    """Page column where the technical row (g) starts: it ends at the page edge and reaches left
    into the blank beside the donuts, so that its task labels sit close to them."""
    g = [Image.open(path).convert("RGB") for path in dict(ROWS[2])["g"]]
    return px(PAGE_WIDTH_MM) - sum(im.width for im in g)


def waffle_left_px() -> int:
    """Page column where the squares of c start: panel a's box starts here too, so that its left
    edge sits where the drawn content of c and f starts, with the panel letters left of all three."""
    return ink_columns(Image.open(dict(ROWS[1])["c"][0]).convert("RGB"))[0]


def right_axis_px() -> int:
    """Page column of the right-most axis of the technical row (g), which b and e line up with."""
    g = [Image.open(path).convert("RGB") for path in dict(ROWS[2])["g"]]
    return px(PAGE_WIDTH_MM) - g[-1].width + axis_columns(g[-1])[1]


def main() -> None:
    page_w = px(PAGE_WIDTH_MM)
    font = ImageFont.truetype(
        font_manager.findfont(font_manager.FontProperties(family="DejaVu Sans", weight="bold")),
        px(8 * 25.4 / 72),  # 8 pt, the Nature panel-letter size
    )

    rows = []
    for number, row in enumerate(ROWS, start=1):
        groups = [(letter, [Image.open(f).convert("RGB") if f else None for f in files])
                  for letter, files in row]
        # The donuts (f) span exactly what the waffle (c) draws above them.
        groups = [(letter, [align_to(ims, rows[-1][0][0][1][0])] if letter == "f" else ims)
                  for letter, ims in groups]
        height = max(im.height for _, ims in groups for im in ims if im)
        if any(im is None for _, ims in groups for im in ims):
            # b's right axis goes over the right axis of the rows below; a fills what is left of b.
            b = groups[1][1][0]
            x_b = right_axis_px() - axis_columns(b)[1]
            block_b = Image.new("RGB", (page_w - x_b, b.height), "white")
            block_b.paste(b, (0, 0))
            groups = [("a", [(x_b, height)]), ("b", [block_b])]
            used = page_w
        else:
            used = sum(im.width for _, ims in groups for im in ims)
        if [letter for letter, _ in groups] == ["c", "d", "e"]:
            below = [Image.open(f).convert("RGB") for f in dict(ROWS[number])["g"]]
            c_width = groups[0][1][0].width
            d, e = align_axes(groups[1][1][0], groups[2][1][0], below, g_start_px() - c_width)
            groups = [groups[0], ("d", [d]), ("e", [e])]
            used = sum(im.width for _, ims in groups for im in ims)
        if "g" in [letter for letter, _ in groups]:
            used -= sum(im.width for im in groups[0][1]) - g_start_px()  # g overlaps f's margin
        print(f"row {number}: {mm(used):.1f} mm wide x {mm(height):.1f} mm high"
              + (f"  <-- OVER the {PAGE_WIDTH_MM:g} mm page" if used > page_w else ""))
        rows.append((groups, height))

    gap = px(ROW_GAP_MM)
    page_h = sum(height for _, height in rows) + gap * (len(rows) - 1)
    page = Image.new("RGB", (page_w, page_h), "white")
    draw = ImageDraw.Draw(page)
    y = 0
    for groups, height in rows:
        x = 0
        for letter, images in groups:
            if letter == "g":
                x = g_start_px()  # g overlaps the blank margin of f, so nothing is added up here
            left = x
            for im in images:
                if isinstance(im, tuple):  # the empty schematic box
                    width = im[0]
                    inset = px(1.0)
                    draw.rectangle([x + waffle_left_px(), y + inset, x + width - inset,
                                    y + height - inset], outline=(150, 150, 150), width=px(0.2))
                else:
                    width = im.width
                    # Darker-of, so a panel's white margin never hides a neighbour's drawing.
                    box = (x, y, x + im.width, y + im.height)
                    page.paste(ImageChops.darker(page.crop(box), im), (x, y))
                x += width
            # Drawn after the images, so a panel's white margin cannot cover its letter.
            draw.text((left, y), letter, fill="black", font=font)
        y += height + gap

    path = os.path.join(outpath, "figure1_preview.png")
    page.save(path, dpi=(DPI, DPI))
    print(f"page {mm(page_w):.1f} x {mm(page_h):.1f} mm -> {os.path.relpath(path)}")


if __name__ == "__main__":
    main()

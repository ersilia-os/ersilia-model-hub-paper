"""Projection grid of the reference library (Extended Data Fig. 3): one map in 2 x 4 square panels.

Draws X08_N_COMPOUNDS compounds at random (RANDOM_SEED) from the Ersilia reference library and plots
their precalculated 2D coordinates from eos1klk (Isaura version X08_VERSION), for each method in
X08_METHODS (t-SNE), in silver. Each panel highlights a subset of the FULL library
(X08_HIGHLIGHTS). Top row: the top 1,000 compounds by molecular weight (eos3b5e), LogP (eos7m30)
and antibiotic-likeness (eos11sm), then three eos19mt antibiotic class groups (X08_CLASS_GROUPS,
each in its own hue shaded by density, labelled in the panel). Bottom row: the top 1,000 by HepG2
cytotoxicity (eos42ez), frequent-hitter promiscuity (eos7ye0) and QED (eos7m30), then a plain map
with example compounds marked and named (X08_EXAMPLES: Linezolid, Sulfamethoxazole, Imipenem,
Brefeldin A, Bosutinib and Thiram) and faintly filled outlines of the densest cytotoxic, QED, sulfonamide,
β-lactam and macrolactone regions (X08_OUTLINES). The top-1,000 panels are coloured by relative density as in step
13, with a small density key where the first two columns of both rows meet.

Requires data/processed/isaura_preds_ref_library/eos1klk_v3.csv and the model files named in
X08_HIGHLIGHTS (staged by 00_download_data.py, Isaura stage). The sample and the
highlighted subsets are written once as small summary CSVs and the figure is drawn from them.

Output
------
    output/x08_reference_tsne_grid/projection_sample.csv
    output/x08_reference_tsne_grid/highlights.csv
    output/x08_reference_tsne_grid/examples.csv
    output/x08_reference_tsne_grid/png/{method}_grid.png
    output/x08_reference_tsne_grid/pdf/{method}_grid.pdf
    output/x08_reference_tsne_grid/figure_cells.json
"""

import argparse
import json
import os
import sys

import numpy as np
import pandas as pd

root = os.path.dirname(os.path.abspath(__file__))
sys.path.append(os.path.join(root, "..", "src"))

from default import (
    ISAURA_PREDS_SUBDIR,
    PROJECTION_METHODS,
    RANDOM_SEED,
    X08_CLASS_GROUPS,
    X08_CLASS_LABEL_XY,
    X08_EXAMPLE_SLOT,
    X08_EXAMPLES,
    X08_GRID,
    X08_HIGHLIGHTS,
    X08_METHODS,
    X08_MODEL,
    X08_N_COMPOUNDS,
    X08_OUTLINE_LEVEL,
    X08_OUTLINES,
    X08_VERSION,
)
from plots_tsne_grid import CLASS_LABEL_SHADE, ProjectionGridPlot
from plotting_colors import X08_CLASS_CMAPS, X08_OUTLINE_COLORS

isaura_dir = os.path.join(root, "..", "data", "processed", ISAURA_PREDS_SUBDIR)
output_dir = os.path.join(root, "..", "output", "x08_reference_tsne_grid")
os.makedirs(output_dir, exist_ok=True)

preds_csv = os.path.join(isaura_dir, f"{X08_MODEL}_{X08_VERSION}.csv")
sample_csv = os.path.join(output_dir, "projection_sample.csv")
highlights_csv = os.path.join(output_dir, "highlights.csv")
examples_csv = os.path.join(output_dir, "examples.csv")
coord_columns = [f"{m}_{axis}" for m in PROJECTION_METHODS for axis in ("x", "y")]


def build_sample() -> pd.DataFrame:
    """Draw the random background sample with its projection coordinates.

    Returns
    -------
    pandas.DataFrame
        ``key``, ``input`` and the x/y columns of every PROJECTION_METHODS for X08_N_COMPOUNDS
        compounds.
    """
    preds = pd.read_csv(preds_csv, usecols=["key", "input"] + coord_columns)
    return preds.sample(n=X08_N_COMPOUNDS, random_state=RANDOM_SEED).reset_index(
        drop=True
    )


def top_n_keys(scores: pd.Series, n: int, seed: int) -> pd.Index:
    """Index of the ``n`` highest scores; a tie at the boundary is broken at random.

    Every compound scoring strictly above the n-th score is kept; the places left are filled by a
    seeded random draw from the compounds tied at the n-th score.
    """
    cutoff = scores.nlargest(n).min()
    above = scores.index[scores > cutoff]
    tied = scores.index[scores == cutoff]
    rng = np.random.default_rng(seed)
    picked = rng.choice(tied.to_numpy(), size=n - len(above), replace=False)
    return above.append(pd.Index(picked, name=scores.index.name))


def class_groups(slot: int, model: str, version: str) -> pd.DataFrame:
    """The X08_CLASS_GROUPS compounds of a "classes" panel, one ``group`` label each.

    A group with a size ``n`` smaller than its class is drawn at random (RANDOM_SEED).

    Raises
    ------
    ValueError
        If a class column has empty values, or a compound falls in two groups.
    """
    columns = [column for _, column, _ in X08_CLASS_GROUPS]
    flags = pd.read_csv(
        os.path.join(isaura_dir, f"{model}_{version}.csv"), usecols=["key"] + columns
    ).set_index("key")
    if flags.isna().any().any():
        raise ValueError(f"{model}: empty class values")
    rng = np.random.default_rng(RANDOM_SEED)
    parts = []
    for label, column, n in X08_CLASS_GROUPS:
        keys = flags.index[flags[column] == 1]
        total = len(keys)
        if n is not None and total > n:
            keys = pd.Index(
                rng.choice(keys.to_numpy(), size=n, replace=False), name="key"
            )
        parts.append(pd.DataFrame({"key": keys, "group": label}))
        print(f"  slot {slot} {model} {column}: {len(keys)} of {total} compounds")
    part = pd.concat(parts, ignore_index=True)
    if part["key"].duplicated().any():
        raise ValueError(f"{model}: compounds in more than one class group")
    part.insert(0, "slot", slot)
    part.insert(2, "score", 1.0)
    part.insert(3, "n_tied", 0)
    part["source"] = f"{model}:classes"
    return part


def build_highlights() -> pd.DataFrame:
    """Select each panel's subset from the full library, with its projection coordinates.

    Returns
    -------
    pandas.DataFrame
        One row per (slot, compound): ``slot``, ``key``, ``score``, ``n_tied`` (compounds sharing
        the boundary score of a "top" subset; 0 otherwise), ``group`` (the class group of a
        "classes" panel; empty otherwise), ``source`` (``model:column``) and the x/y columns of
        every PROJECTION_METHODS.

    Raises
    ------
    ValueError
        If a highlight's model file has empty values, or its rule is unknown.
    """
    coords = pd.read_csv(preds_csv, usecols=["key"] + coord_columns)
    parts = []
    for slot, model, version, column, rule, n, _, _ in X08_HIGHLIGHTS:
        if rule == "classes":
            parts.append(class_groups(slot, model, version))
            continue
        scores = pd.read_csv(
            os.path.join(isaura_dir, f"{model}_{version}.csv"), usecols=["key", column]
        ).set_index("key")[column]
        if scores.isna().any():
            raise ValueError(
                f"{model} {column}: {int(scores.isna().sum())} empty values"
            )
        if rule == "top":
            keys = top_n_keys(scores, n, RANDOM_SEED)
            n_tied = int((scores == scores.loc[keys].min()).sum())
        elif rule == "flag":
            keys = scores.index[scores == 1]
            n_tied = 0
        else:
            raise ValueError(f"unknown highlight rule {rule!r}")
        part = scores.loc[keys].rename("score").reset_index()
        part.insert(0, "slot", slot)
        part["n_tied"] = n_tied
        part["group"] = ""
        part["source"] = f"{model}:{column}"
        parts.append(part)
        print(
            f"  slot {slot} {model} {column} ({rule}): {len(part)} compounds"
            + (f", {n_tied} tied at the boundary score" if n_tied > 1 else "")
        )
    table = pd.concat(parts, ignore_index=True).merge(
        coords, on="key", how="left", validate="many_to_one"
    )
    if table[coord_columns].isna().any().any():
        raise ValueError("highlighted compounds without projection coordinates")
    return table


def build_examples() -> pd.DataFrame:
    """Projection coordinates of the X08_EXAMPLES compounds.

    Returns
    -------
    pandas.DataFrame
        ``name``, ``key``, ``input`` and the x/y columns of every PROJECTION_METHODS.

    Raises
    ------
    ValueError
        If an example key is not in the projection file.
    """
    names = {key: name for name, key, _, _, _ in X08_EXAMPLES}
    preds = pd.read_csv(preds_csv, usecols=["key", "input"] + coord_columns)
    table = preds[preds["key"].isin(names)].copy()
    missing = set(names) - set(table["key"])
    if missing:
        raise ValueError(f"example keys not in {X08_MODEL}: {sorted(missing)}")
    table.insert(0, "name", table["key"].map(names))
    return table.reset_index(drop=True)


def _cached(path: str, columns: list[str]) -> pd.DataFrame | None:
    """A cached summary CSV, or ``None`` if it is missing or lacks one of ``columns``."""
    if not os.path.exists(path):
        return None
    table = pd.read_csv(path)
    return table if set(columns) <= set(table.columns) else None


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument(
        "--refresh",
        action="store_true",
        help="redraw the sample and the highlighted subsets from Isaura",
    )
    args = parser.parse_args()

    sample = None if args.refresh else _cached(sample_csv, coord_columns)
    if sample is None or len(sample) != X08_N_COMPOUNDS:
        sample = build_sample()
        sample.to_csv(sample_csv, index=False)
    highlights = (
        None
        if args.refresh
        else _cached(highlights_csv, ["slot", "key", "group", "source"] + coord_columns)
    )
    # Rebuild when the cached subsets no longer match X08_HIGHLIGHTS (slots or "top" sizes).
    expected = {
        slot: n for slot, _, _, _, rule, n, _, _ in X08_HIGHLIGHTS if rule == "top"
    }
    stale = highlights is None or set(highlights["slot"]) != {
        h[0] for h in X08_HIGHLIGHTS
    }
    if not stale:
        counts = highlights["slot"].value_counts()
        stale = any(counts.get(slot, 0) != n for slot, n in expected.items())
    if not stale:
        # ...or a slot now holds another model or column...
        sources = highlights.groupby("slot")["source"].first().to_dict()
        stale = any(
            sources.get(slot) != f"{model}:{column if rule != 'classes' else 'classes'}"
            for slot, model, _, column, rule, _, _, _ in X08_HIGHLIGHTS
        )
    if not stale:
        # ...or the class groups changed.
        groups = set(highlights["group"].dropna()) - {""}
        stale = groups != {label for label, _, _ in X08_CLASS_GROUPS}
    if stale:
        highlights = build_highlights()
        highlights.to_csv(highlights_csv, index=False)

    examples = None if args.refresh else _cached(examples_csv, ["name", "key"])
    if examples is None or set(examples["key"]) != {e[1] for e in X08_EXAMPLES}:
        examples = build_examples()
        examples.to_csv(examples_csv, index=False)
    example_labels = {name: (lx, ly, ha) for name, _, lx, ly, ha in X08_EXAMPLES}

    subsets = {
        slot: (highlights[highlights["slot"] == slot], title, style)
        for slot, _, _, _, _, _, title, style in X08_HIGHLIGHTS
    }
    class_cmaps = dict(
        zip([label for label, _, _ in X08_CLASS_GROUPS], X08_CLASS_CMAPS)
    )
    outlines = {X08_EXAMPLE_SLOT: []}
    for slot, group, label, lx, ly, ha, bw in X08_OUTLINES:
        table = highlights[highlights["slot"] == slot]
        if group is not None:
            table = table[table["group"] == group]
        colour = (
            X08_OUTLINE_COLORS[label]
            if group is None
            else class_cmaps[group](CLASS_LABEL_SHADE)
        )
        outlines[X08_EXAMPLE_SLOT].append((table, colour, label, (lx, ly, ha), bw))
    footprints = {}
    for method in X08_METHODS:
        plot = ProjectionGridPlot(
            sample,
            grid=X08_GRID,
            highlights=subsets,
            class_cmaps=class_cmaps,
            class_labels=X08_CLASS_LABEL_XY,
            examples={X08_EXAMPLE_SLOT: (examples, example_labels)},
            outlines=outlines,
            outline_level=X08_OUTLINE_LEVEL,
            method=method,
            name=f"{method}_grid",
        )
        plot.save(output_dir)
        footprints[plot.name] = list(plot.cells)
    with open(os.path.join(output_dir, "figure_cells.json"), "w") as fh:
        json.dump(footprints, fh, indent=2)


if __name__ == "__main__":
    main()

"""Single source of truth for the metadata figures' semantic colours.

Anchored to stylia's ``ArticleColors`` (the non-branded NPG palette used with
``stylia.set_style("article")``), mirroring ``zairachem/report/colors.py``. Every plot
pulls its colours from here so the palette can't drift across panels.

Convention:
- Tasks: Annotation = crimson, Representation = amber, Sampling = lime.
- Subtasks: shades of their parent task's hue (see ``SUBTASK_COLORS``).
- Source Type: External = crimson, Internal = lime, Replicated = amber.
- Default bar colour: cobalt.

Note the task and Source Type trios draw on the SAME three hues. That is deliberate but only safe
because the two are never encoded by colour in the same panel: in the stacked Source Type panels
the source type is encoded by bar position and only the task/subtask segments carry colour.
"""

import numpy as np
from stylia.colors import ArticleColors

from default import SUBTASK_DISPLAY, SUBTASK_PARENT

_AC = ArticleColors()


def hue(name, lighten=None):
    """The single accessor for a raw ArticleColors hue (optionally lightened).

    Every module pulls colours from here (semantic dicts below, or ``hue`` for a
    one-off) so nothing instantiates its own ``ArticleColors``/``NamedColors`` and the
    palette can't drift. ``lighten`` follows stylia's convention: ``None`` (or 1.0) is the
    base hue, smaller values lighten towards white.
    """
    return _AC.get(name, lighten=lighten)


# Lightest tint allowed for a generic shade ramp (see ``shades``). Sits between
# SUBTASK_LIGHTEN_FLOOR (0.5) and the 0.35 used by plots_chembl_curation._sequential, both bounded
# by the same "no invisible colours" rule in docs/figure_conventions.md.
SHADE_LIGHTEN_FLOOR = 0.4


def shades(name, n, *, floor=SHADE_LIGHTEN_FLOOR):
    """``n`` shades of ONE hue: the base hue first, lightening towards ``floor``.

    Use this where the things being coloured are **variants of one category** and should still read
    as that category at a glance — several assay readouts of one organism, nested series of one
    track, segments of one parent task. The tint carries "same thing, other variant", and the ramp
    direction carries an order, so the sequence must be meaningful rather than arbitrary.

    Do NOT use it for set membership or for genuinely unrelated categories: a tint of a hue reads as
    a weaker version of that hue, so e.g. an intersection layer drawn as pale crimson would read as
    "some of the crimson set" rather than as its own group. Spend a distinct hue there instead.

    ``floor`` is capped short of white on purpose; see :data:`SHADE_LIGHTEN_FLOOR`.
    """
    if int(n) <= 1:
        return [hue(name)]
    return [hue(name, lighten=None if float(l) == 1.0 else float(l))
            for l in np.linspace(1.0, floor, int(n))]

# Two distinct colour sets so the groupings never share hues:
#   - Task   : cool trio (blue / teal / orange)
#   - Source : warm trio (red / green / gold), reused in the treemap dots
# Colours anchor to stylia ArticleColors (NPG). Two palette rules:
#   - silver is the NEUTRAL hue: reference marks (chance diagonals, baselines) and neutral / "other"
#     categorical buckets (e.g. TARGET_TYPE_COLORS["Other"], the multi-unit curation outcome). It is
#     never used for a substantive category that carries its own meaning.
#   - fuchsia comes LAST in the pick order — it is far stronger than the rest of the palette and
#     reads as emphasis, so reach for the other hues first. It is NOT off-limits: using it is fine
#     once the other hues are taken (a categorical set needing them all), or when asked for.

# Task -> stylia hue NAME. Both TASK_COLORS and SUBTASK_COLORS derive from this single mapping,
# so a task and its subtasks can never drift onto different hues.
TASK_HUES = {
    "Annotation": "crimson",
    "Representation": "amber",
    "Sampling": "lime",
}

# Task -> colour. Subtasks inherit their parent task's colour (see SUBTASK_PARENT in default.py).
TASK_COLORS = {t: _AC.get(h, lighten=None) for t, h in TASK_HUES.items()}

# Within-task display order for the subtask segments of a stacked bar: largest subtask first, so
# the darkest shade is also the biggest slice. Keys are the RAW subtask names (as in default.py);
# SUBTASK_COLORS below is re-keyed to the shorter display labels that reach the axes and legends.
SUBTASK_ORDER = [
    "Activity prediction", "Property calculation or prediction",   # Annotation
    "Featurization", "Projection",                                 # Representation
    "Similarity search", "Generation",                             # Sampling
]

# Lightest tint allowed for a subtask shade. Capped well short of white so the smallest segment of
# a stacked bar stays visible on the page (the "no invisible colours" rule in the figure
# conventions) and still reads as the same hue as its parent task.
SUBTASK_LIGHTEN_FLOOR = 0.5


def _subtask_colors():
    """Subtask (display label) -> a shade of its parent task's hue.

    A bar segmented by subtask should still read as its TASK at a glance, so each task's hue is
    split into as many shades as it has subtasks (base hue for the largest, lightening towards
    ``SUBTASK_LIGHTEN_FLOOR``) instead of spending six unrelated hues on six subtasks — which
    would collide with the Source Type and Output palettes and lose the task grouping entirely.
    """
    out = {}
    for task, hue_name in TASK_HUES.items():
        subs = [s for s in SUBTASK_ORDER if SUBTASK_PARENT[s] == task]
        for s, colour in zip(subs, shades(hue_name, len(subs), floor=SUBTASK_LIGHTEN_FLOOR)):
            out[SUBTASK_DISPLAY.get(s, s)] = colour
    return out


# Subtask -> colour, keyed by the SHORT display label (SUBTASK_DISPLAY), in SUBTASK_ORDER order so
# a stacked bar keeps same-task shades adjacent.
SUBTASK_COLORS = _subtask_colors()

# Source Type -> colour, for the dots of the pathogen circles (step 04, Figure 2) and their legend.
# Used ONLY by that panel, so the hues are chosen against what a reader sees there rather than against
# the hub-wide Source Type split. Ordered by dot count in those
# panels — Internal 33, External 16, Replicated 2 — with the smallest category taking lime, which reads
# as an accent against the two heavier hues and keeps a 2-dot category from disappearing. Crimson is
# deliberately NOT here any more: it is the Annotation task hue, and these panels sit near the
# task-coloured ones.
# NOTE the hub-wide ordering is the other way round (External 156 > Internal 45 > Replicated 7), so do
# not read the hue ranking as a statement about the hub — only about these panels' dots.
SOURCE_TYPE_COLORS = {
    "Internal": _AC.periwinkle,
    "External": _AC.amber,
    "Replicated": _AC.lime,
}

# Default colour for a plain bar chart.
BAR_DEFAULT = _AC.cobalt


# The catch-all value both Biomedical Area and Target Organism use for "not specific to one area /
# organism". It is the only value in either field that is not made up purely of Annotation models:
# Biomedical Area "Any" is 26 Annotation / 58 Representation / 19 Sampling, Target Organism "Any" is
# 40 / 57 / 19, while every *named* area and organism is 100% Annotation — with one exception,
# Homo sapiens, which carries 1 Representation model among its 36 Annotation ones (2.7%).
CATCH_ALL_LABEL = "Any"


def catchall_colors(values):
    """Annotation hue per value, with the ``Any`` catch-all row in the neutral hue.

    Because the named rows of these two fields are (bar one model) all Annotation, the bars carry no
    task information of their own — so they take the Annotation hue rather than a palette of their
    own, and a reader who has learnt the task colours from the task/subtask panels reads these two
    for free. ``Any`` is a catch-all bucket, which is exactly what silver is reserved for.
    """
    return [_AC.silver if v == CATCH_ALL_LABEL else TASK_COLORS["Annotation"] for v in values]


# Categorical hues in pick order, arranged so CONSECUTIVE entries are far apart in hue — a
# categorical axis usually orders its groups meaningfully, so neighbours are what a reader compares.
# black/silver/white are excluded: silver is the reserved neutral and black is structural ink.
_CATEGORICAL_HUES = ["cobalt", "crimson", "lime", "tangerine", "turquoise",
                     "periwinkle", "amber", "fuchsia", "orchid"]


def distinct_colors(n, *, levels=(None, 0.55)):
    """``n`` categorical colours, as visually distinct as ArticleColors allows.

    There are only **9** substantive hues in the palette, so beyond that this cycles back through them
    at the next entry in ``levels``, giving ``9 x len(levels)`` before anything repeats. A hue and its
    tint are the most confusable pair produced, and they land 9 apart to keep them off each other.

    ``levels`` is the lighten value per pass (``None`` = the base hue), and it is what lets a caller
    ask for a *lighter* palette without collapsing it: passing a single value for everything would
    make entry 10 identical to entry 1. Two distinct levels are always needed, e.g. ``(0.62, 0.38)``
    for a pale fill palette against ``(None, 0.55)`` for its matching darker accents — same hue per
    index, so a fill and its accent read as one category.

    Because of the 9-hue limit, only use this where colour is a **secondary, scannable** encoding
    backed by a real key, such as a labelled categorical axis. It is not adequate as the sole encoding
    for more than 9 categories, and a legend of 15 swatches would not be readable at panel size.
    """
    hues = _CATEGORICAL_HUES
    out = []
    for i in range(int(n)):
        level = levels[(i // len(hues)) % len(levels)]
        out.append(_AC.get(hues[i % len(hues)], lighten=level))
    return out


# ---------------------------------------------------------------------------
# Licence reuse classes (01_ersilia_metadata.py)
# ---------------------------------------------------------------------------
# Value used for models with no licence recorded in Airtable. Not a licence — the terms are simply
# unknown, which for a reuser is its own (worse) category, so it is never folded into a real one.
LICENSE_MISSING = "Not recorded"

# Licence -> reuse class. Keys are the SIMPLIFIED identifiers (the "-or-later" / "-only" suffixes are
# collapsed upstream in the script), so GPL-3.0-or-later and GPL-3.0-only both arrive as "GPL-3.0".
# Collapsing loses a real legal distinction and is a presentation simplification only; the raw values
# stay in data/raw and in license_counts.csv.
#
# The permissive/copyleft split is a coarse reuse classification, NOT legal advice: CC-BY-4.0 and
# CC0-1.0 are grouped as permissive because they place no share-alike duty on a reuser, though
# neither is an OSI-approved software licence and both are poor fits for code.
LICENSE_CLASS = {
    "MIT": "Permissive",
    "Apache-2.0": "Permissive",
    "BSD-3-Clause": "Permissive",
    "CC0-1.0": "Permissive",
    "CC-BY-4.0": "Permissive",
    # NCSA = the University of Illinois/NCSA Open Source License, an OSI-approved MIT/BSD-style
    # licence with no share-alike duty. Added 2026-08-14 with the manual metadata revision.
    "NCSA": "Permissive",
    # GPL-2.0 added 2026-11-09 with the fresh Airtable snapshot (eos8bpb, GPL-2.0-only).
    "GPL-2.0": "Copyleft",
    "GPL-3.0": "Copyleft",
    "AGPL-3.0": "Copyleft",
    "LGPL-3.0": "Copyleft",
    "CC-BY-NC-ND-4.0": "Non-commercial",
    # Both added 2026-08-14 with the manual metadata revision. `Non-commercial` is a bare Airtable
    # value, not an SPDX identifier: the upstream terms forbid commercial reuse without naming a
    # standard licence. It maps to the class of the same name, which is the honest reading — a
    # reuser learns exactly as much from it as the metadata records.
    "Non-commercial": "Non-commercial",
    "CC-BY-NC-SA-4.0": "Non-commercial",
    LICENSE_MISSING: LICENSE_MISSING,
}

# Licences in greys (2026-12-01): the darker the grey, the more open the terms, and the lightest for
# unrecorded terms. Each of the four donuts has its own hue family (biomedical orange, antimicrobial
# disease blue, licence grey, architecture purple), none of them used by the Task colours in the
# neighbouring panels. The pale
# wedges are small, so the legend is what tells a reader they are there.
LICENSE_CLASS_COLORS = {
    "Permissive": "0.25",
    "Copyleft": "0.50",
    "Non-commercial": "0.68",
    LICENSE_MISSING: "0.85",
}


# ---------------------------------------------------------------------------
# Docker build architecture
# ---------------------------------------------------------------------------
# Airtable stores "AMD64" or "AMD64,ARM64" — there is no ARM-only build, so the split is really
# "also built for ARM" vs "x86 only". Turquoise for the dual build (the repo's positive hue, and the
# slice the panel exists to show) and periwinkle for the x86-only one: two substantive hues, since both
# are real build targets rather than one being a residual bucket — silver would have implied the
# latter. Periwinkle rather than a warning hue so the panel does not read as flagging x86-only builds
# as a problem, and it pairs with turquoise without competing.
# Full platform names (user decision 2026-12-05). They were once shortened to AMD / ARM because the
# longer legend row squeezed the ring; the ring is now a fixed-size axes (DonutPlot._place_ring_axes),
# so the label length no longer sets its size.
ARCH_DISPLAY = {"AMD64,ARM64": "AMD64 + ARM64", "AMD64": "AMD64 only"}
# A muted purple (softer than periwinkle, which was too bright for a ring): darker for the dual
# build, which is what the panel exists to show, and a pale one for x86 only. A tint rather than grey, because x86-only is a real build target and
# not a residual bucket.
# Ordered base-capability first, so the ring reads "x86 only, then also ARM" rather than by size —
# this dict's order is what drives the wedge and legend order.
ARCH_COLORS = {
    "AMD64 only": "#c9c0da",
    "AMD64 + ARM64": "#7d6b9e",
}

# Biomedical Area groups (BIOAREA_GROUP in default.py) in four orange tones, no textures (2026-12-01;
# four since Antifungal joined Other on 2026-12-05), darkest for the largest group and palest for the
# catch-all. Set explicitly (from the ColorBrewer "Oranges" family, without its brownish dark end):
# lightening one hue gave steps too close to tell apart.
BIOAREA_GROUP_COLORS = {
    "Antimicrobial": "#e6550d",
    "ADMET": "#fd8d3c",
    "Antiviral": "#fdae6b",
    "Other": "#fee6d1",
}

# Antimicrobial diseases (the top ANTIMICROBIAL_TOP_N, then Other), in cobalt blues, the timeline's
# family (taken over from the Publication Type donut, which it replaced and which was removed 2026-12-05). Darkest first, so wedges in count
# order run from dark to pale and Other is always the palest. One colour per position, not per disease,
# because which diseases make the top 3 is decided by the data.
ANTIMICROBIAL_DISEASE_COLORS = shades("cobalt", 4)


# ---------------------------------------------------------------------------
# ChEMBL data-curation figures (x01_chembl_data_curation.py)
# ---------------------------------------------------------------------------
# Semantic keys ported from ``../chembl-antimicrobial-tasks/src/plot_colors.py`` but anchored
# to stylia ArticleColors and kept within the repo convention (turquoise default, silver for
# reference/neutral, no plum/grey). DR = dose-response, SP = single-point assays.

CATEGORY_COLORS = {
    "DR": _AC.cobalt,       # dose-response datasets
    "SP": _AC.tangerine,    # single-point datasets
}

# Whether a dataset / pool survives curation or is dropped along the way.
CURATION_STATUS_COLORS = {
    "survivor": _AC.cobalt,
    "lost": _AC.amber,
}

# Assay target type.
TARGET_TYPE_COLORS = {
    "Whole-cell": _AC.turquoise,
    "Protein": _AC.amber,
    "Other": _AC.silver,
}

# Binary activity label.
ACTIVE_INACTIVE_COLORS = {
    "active": _AC.crimson,
    "inactive": _AC.silver,
}

# Pass/fail against the (inherited) 0.70 AUROC bar used in the low-data catch-all figure.
AUROC_PASS_COLORS = {
    "pass": _AC.turquoise,
    "fail": _AC.amber,
}

# One distinct hue per "shared" organism (the 7 with an EU OpenScreen primary assay), for figures
# that break a total down BY pathogen. Ordered as SHARED_ORGANISMS in default.py. Silver is excluded
# because every organism here is a substantive category (silver is the neutral hue). Fuchsia is not
# needed either — 7 organisms fit without reaching that far down the pick order, so periwinkle takes
# the seventh slot.
SHARED_ORGANISM_COLORS = {
    "abaumannii": _AC.cobalt,
    "calbicans": _AC.turquoise,
    "ecoli": _AC.lime,
    "efaecium": _AC.amber,
    "kpneumoniae": _AC.tangerine,
    "paeruginosa": _AC.crimson,
    "saureus": _AC.periwinkle,
}


#: Pathogen pairs whose positional hues are exchanged after the fact. The positional palette (see
#: :func:`pathogen_activity_colors`) happened to give *S. aureus* the lime and *E. coli* the
#: periwinkle that :data:`SHARED_ORGANISM_COLORS` assigns the other way round — the swap makes those
#: two organisms read as ONE colour across step 03 and step 05 instead of trading hues between them,
#: which is the single most confusing way two palettes can disagree. Applied to BOTH the panel and
#: :func:`pathogen_activity_colors` through :func:`swap_pathogen_hues`, so the two cannot drift.
PATHOGEN_HUE_SWAPS = (("ecoli", "saureus"),)


def swap_pathogen_hues(order, colors):
    """``colors`` with each :data:`PATHOGEN_HUE_SWAPS` pair's two entries exchanged.

    ``order`` is the positional pathogen list the colours were generated for; a pair with either
    member absent is skipped, so this is a no-op on a subset that does not contain both.
    """
    out = list(colors)
    index = {p: i for i, p in enumerate(order)}
    for a, b in PATHOGEN_HUE_SWAPS:
        ia, ib = index.get(a), index.get(b)
        if ia is not None and ib is not None:
            out[ia], out[ib] = out[ib], out[ia]
    return out


def pathogen_activity_colors(dataset_counts, *, levels=(None, 0.78)):
    """The hue ``pathogen_activity_ratios`` (step 03) gives each pathogen, as a ``{pathogen: colour}``.

    That panel colours **positionally** — ``distinct_colors(n)`` over pathogens ranked by how many
    ChEMBL datasets each has, descending, then :func:`swap_pathogen_hues` — so there is no fixed hue
    per pathogen to import, and a panel in another step can only match it by reproducing the ranking.
    This does that, from the ``{pathogen: n_datasets}`` mapping the step-03 summary CSV
    (``dataset_sizes.csv``) yields.

    Derived, not frozen, on purpose: the ranking moves whenever the ChEMBL curation adds or drops a
    dataset, and a hardcoded copy would silently stop matching the panel it exists to match.

    ``levels`` defaults to the panel's ACCENT palette (the base hue, used there for dot outlines and
    mean bars) rather than its pale ``(0.62, 0.38)`` dot fills — a 0.62-lightened hue is too weak to
    carry a mark on white.

    **These hues still do not agree with** :data:`SHARED_ORGANISM_COLORS` in general, and cannot: that
    dict is a fixed 7-organism palette, this one is a position in a 15-pathogen ranking. Only the
    :data:`PATHOGEN_HUE_SWAPS` pair is reconciled (*E. coli* lime, *S. aureus* periwinkle in both);
    every other organism may still differ, so do not mix the two palettes in one figure.
    """
    order = sorted(dataset_counts, key=lambda p: (-dataset_counts[p], p))
    return dict(zip(order, swap_pathogen_hues(order, distinct_colors(len(order), levels=levels))))

# Neutral colour for reference marks (chance diagonals, baselines, gridline emphasis).
REFERENCE_LINE = _AC.silver

# Structural ink for box/whisker outlines, median lines and marker emphasis.
INK = _AC.black


# ---------------------------------------------------------------------------
# Hub timeline (02_community_stats.py)
# ---------------------------------------------------------------------------
# One hue per track of the five-track shared-axis timeline. Here colour is DECORATIVE, not
# semantic: each track is already named by its y label and no two tracks share a scale, so the
# hue only helps the eye keep its place while reading down a 15 mm band.
#
# That is exactly why this is its own palette rather than a reuse of TASK_COLORS. Those encode
# categories; borrowing them here would imply that the "models" track and the Annotation task are
# the same thing — a relationship that does not exist across tracks.
#
# Hue NAMES rather than resolved colours, because the People track needs a second, lighter weight
# of its own hue and ``hue()`` is the only sanctioned way to ask for one — ``distinct_colors()``
# hands back RGB tuples that cannot be lightened without reimplementing the blend.
#
# Assigned explicitly rather than by zipping _CATEGORICAL_HUES: People takes turquoise, which the
# pick order would have given to a fifth track. Turquoise is the repo's default/positive hue, and
# spending it on a decorative track is only acceptable because no track here encodes a category —
# see the note above.
TIMELINE_HUES = {
    "Models": "cobalt",
    "People": "cobalt",
    "Commits": "cobalt",
    "Issues": "cobalt",
}
# Four shades of blue, light to dark from the top track to the bottom one (2026-12-01). Set
# explicitly: lightening one hue four times gave steps too close to tell apart.
TIMELINE_COLORS = {
    "Models": "#a9d1f3",
    "People": "#6aaade",
    "Commits": "#3577bd",
    "Issues": "#184581",
}

#: Lighter tint of a track's own hue, for a track carrying more than one nested series. Unused
#: while every track is a single series, but the mechanism has to exist for the moment one is not:
#: nested areas need two weights of one hue, never two hues.
TIMELINE_SECONDARY_LIGHTEN = 0.45

#: Fill opacity under each track's line. 1.0 — the fills are the FULL hue, not a wash. At four
#: tracks of ~5 mm the bands are small enough that saturated colour reads as four clean stripes
#: rather than as noise, and a tinted fill at this size is barely distinguishable from white.
TIMELINE_FILL_ALPHA = 1.0


# ---------------------------------------------------------------------------
# ChEMBL model-performance figures (03_chembl_models_performance.py)
# ---------------------------------------------------------------------------


def auroc_shades(values, lo=0.35, hi=1.0):
    """Cobalt shades encoding AUROC, fitted to the ``[lo, hi]`` range.

    Used to colour the per-model ROC curves so a whole grid reads at a glance:
    pale = near chance, saturated = strong ranking. ``lo`` sits below the 0.5
    chance level on purpose — fitted at exactly 0.5 a chance-level curve comes out
    white and disappears against the panel.
    """
    from stylia import FadingColormap

    cm = FadingColormap("cobalt")
    cm.fit(np.array([lo, hi]))
    return cm.transform(np.asarray(values, dtype=float))


def count_shades(values, name="turquoise", *, log=False, headroom=0.15):
    """Fading shades over an ordinal scale — pale = low, saturated = high.

    The ordinal counterpart of :func:`auroc_shades`. Pass whichever variable the gradient is meant to
    encode; the ramp always runs pale at the minimum to saturated at the maximum, so reversing the
    direction is a matter of what you hand it, not a flag here.

    ``log=True`` fits on ``log10`` instead of the raw values, for quantities running over decades — a
    linear fit there puts everything below the largest value into the palest step or two and the
    colour stops distinguishing anything. Values are clamped at 1 first, so a zero shades as the
    floor rather than raising. Leave it off for a short ordinal range such as 1-7, where log would
    bunch the top of the scale together instead.

    ``headroom`` extends the fit floor below the smallest value by that fraction of the observed
    span, for the same reason ``auroc_shades`` anchors below chance: fitted exactly at the minimum,
    the smallest mark comes out white and disappears against the panel. A fraction rather than an
    absolute so it means the same thing on both scales. It is a legibility margin, not a data
    threshold.

    Colour is ordinal here, so use it only where the position scale already carries the value — a
    redundant, scannable encoding, never the sole one.
    """
    from stylia import FadingColormap

    v = np.asarray(values, dtype=float)
    if log:
        v = np.log10(np.maximum(v, 1.0))
    lo, hi = float(v.min()), float(v.max())
    span = (hi - lo) or 1.0
    cm = FadingColormap(name)
    cm.fit(np.array([lo - headroom * span, hi]))
    return cm.transform(v)


# ---------------------------------------------------------------------------
# Step 12 — E. coli endpoint map
# ---------------------------------------------------------------------------
# Ring of every dot: black, whatever the model (user-directed, 2026-12-02); the model is told by the marker
# inside the dot.
ECOLI_MAP_RING_COLOR = "black"

# Lines between endpoints that share many top compounds: light grey above the lower threshold, dark grey
# above the higher one.
ECOLI_MAP_EDGE_COLOR = _AC.silver
ECOLI_MAP_EDGE_STRONG_COLOR = "dimgray"

# Fill of a dot = share of the endpoint's top 1000 compounds that resemble a known antibiotic: blue
# (few) through amber to red (many), in 0.1 bins.
ECOLI_MAP_FILL_STOPS = (_AC.cobalt, _AC.amber, _AC.crimson)


# ---------------------------------------------------------------------------
# Endpoints atlas (steps 20-22). Moved here unchanged on 2026-12-05 from src/atlas_terrain.py,
# src/plots_atlas_terrain.py and src/plots_atlas_molecules.py.
# ---------------------------------------------------------------------------
#: Terrain ramp, as (position, colour) stops on the stretched 0-1 scale: violet -> blue -> teal -> lime ->
#: yellow -> orange -> red -> magenta -> very light pink. The pale top starts at 0.95, just below where the highest
#: values peak (a 100th-percentile endpoint sits at about 0.96-0.97), so only the true summits glow pale while
#: high ground stays vivid magenta (user decision, 2026-11-30: a magenta-only top lost the summit landmark).
#: The summit was flat white until 2026-12-15, when readers took the white areas for empty ones; it now fades
#: from a light to a very light pink, with extra level lines above 0.92 (``SUMMIT_*`` in plots_atlas_terrain).
ATLAS_TERRAIN_STOPS = [
    (0.00, "#4B2C99"),
    (0.14, "#2F55D4"),
    (0.28, "#1FA2D8"),
    (0.42, "#25C6A5"),
    (0.55, "#9BD94A"),
    (0.66, "#F5E050"),
    (0.78, "#F59E2E"),
    (0.88, "#E8472E"),
    (0.92, "#D6249F"),
    (0.95, "#F3C6E3"),
    (1.00, "#FCEEF7"),
]
ATLAS_PAPER = "#F7F4EE"  # sheet background
ATLAS_HATCH = "#D8CFBE"  # hatched out-of-bounds cells
ATLAS_INK = INK  # stylia black: borders, names, frame (the paper's text colour)
ATLAS_CONTOUR = "#5A3A2E"  # thin and index contour lines
ATLAS_CONTOUR_MID = "#3E2418"  # the 0.5 contour
ATLAS_NO_VALUE = "#E9E9EE"  # molecule x tile matrix: no value


# Representation families of steps x06-x07 (``family`` column of config/representation_metrics.csv).
# Five well-separated hues; silver stays reserved for between-family pairs and chance lines.
REPRESENTATION_FAMILY_ORDER = ["Fingerprint", "Descriptor", "Embedding", "ChemicalChecker", "Projection"]
REPRESENTATION_FAMILY_COLORS = {
    "Fingerprint": _AC.cobalt,
    "Descriptor": _AC.tangerine,
    "Embedding": _AC.turquoise,
    "ChemicalChecker": _AC.crimson,
    "Projection": _AC.lime,
}


# Representation strategy (x07 panel c): colour = signal (what information shaped the representation),
# marker = construction (how it was built); columns of config/representation_metrics.csv. Chemistry
# signals take distinct hues; the four biology levels are shades of one hue (cobalt), darkest for
# targets and lightest for clinics, so they read as one family ordered like the ChemicalChecker.
# The config keeps four biology levels (targets, networks, cells, clinics); figures show them as one
# "Biology" group (user decision, 2026-12-11). Map config values with representation_signal_group().
REPRESENTATION_SIGNAL_ORDER = [
    "Topology", "Shape and pharmacophore", "Physicochemistry", "Biosynthesis", "Chemistry (latent)",
    "Biology", "Mixed",
]
REPRESENTATION_SIGNAL_COLORS = dict(zip(
    REPRESENTATION_SIGNAL_ORDER,
    [_AC.turquoise, _AC.amber, _AC.tangerine, _AC.lime, _AC.orchid, _AC.cobalt, _AC.crimson],
))


def representation_signal_group(signal: str) -> str:
    """Figure group of a config ``signal`` value: every "Biology: ..." level becomes "Biology"."""
    return "Biology" if signal.startswith("Biology") else signal
REPRESENTATION_CONSTRUCTION_ORDER = ["Rule-based", "Self-supervised", "Learned with labels", "Derived"]
REPRESENTATION_CONSTRUCTION_MARKERS = {
    "Rule-based": "o", "Self-supervised": "^", "Learned with labels": "*", "Derived": "s",
}

# x08 t-SNE grid: every compound in neutral silver (user decision, 2026-12-15), except in the panels
# coloured by a property, which use step 13's DENSITY_CMAP (plots_projection).
X08_POINT_COLOR = _AC.silver
# x08 subsets drawn in the plain "crimson" style (no panel uses it now): the repo's "selected"
# highlight.
X08_HIGHLIGHT_COLOR = _AC.crimson
# Dot, line and label of the x08 example compounds: pure black, as ECOLI_MAP_RING_COLOR (the house
# black is a dark navy; user decision 2026-12-15).
X08_EXAMPLE_COLOR = "black"
# Outlines on the x08 example map that are not eos19mt class groups (those use their class shade):
# cytotoxicity in crimson, the density map's dense end; QED in turquoise, a hue no other x08 panel
# uses, darkened by X08_OUTLINE_DARKEN so its label reads on the grey map (user decisions
# 2026-12-15).
X08_OUTLINE_DARKEN = 0.4
X08_OUTLINE_COLORS = {
    "Cyt.": _AC.crimson,
    "QED": tuple(np.array(hue("turquoise")[:3]) * (1 - X08_OUTLINE_DARKEN)),
}
# x08 eos19mt class groups (X08_CLASS_GROUPS order): green, orange and gold (user decision
# 2026-12-15), hues kept apart from the density colour map (cobalt / periwinkle / crimson). Each
# group is shaded by its own relative density, light tint to a darkened hue: darker = denser.
X08_CLASS_HUES = ("lime", "tangerine", "amber")
# Ends of each class ramp: the lightest tint (stylia lighten) and the share of black mixed into the
# hue at the dense end.
X08_CLASS_LIGHTEN = 0.45
X08_CLASS_DARKEN = 0.45


def density_ramp(name, lighten=X08_CLASS_LIGHTEN, darken=X08_CLASS_DARKEN):
    """A light-to-dark colour map of one house hue: tint, base hue, then the hue mixed with black."""
    import matplotlib.colors as mcolors

    base = np.array(mcolors.to_rgb(hue(name)))
    return mcolors.LinearSegmentedColormap.from_list(
        f"{name}_density",
        [hue(name, lighten=lighten), hue(name), tuple(base * (1 - darken))],
    )


X08_CLASS_CMAPS = tuple(density_ramp(name) for name in X08_CLASS_HUES)

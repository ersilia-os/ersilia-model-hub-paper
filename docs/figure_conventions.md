# Figure conventions

How publication figures are built in this repo. The goal: every chart is an **individual,
Illustrator-ready panel** sized on a fixed grid, so panels drop into a Nature-style page without
rescaling. Reference implementation: **`src/plotting_base.py`** (the `BasePlot` base class and grid
constants). Concrete examples: `src/plots_metadata.py`, `src/plots_chembl_curation.py`.

## Core rules

1. **stylia only.** All figures use [stylia](https://github.com/ersilia-os/stylia)
   (`stylia.create_figure`, `stylia.label`, `stylia.save_figure`) — never raw matplotlib figure
   constructors or `plt.savefig`. See the `/stylia-plotting` skill for the API. Presets are applied
   once at import in `plotting_base.py`: `set_format("print")` + `set_style("article")`.
2. **Individual panels.** One chart per file. No composite "overview" dashboards, and **no A/B/C
   panel letters** — final ordering and lettering happen in Illustrator.
3. **Both PNG and vector PDF.** Every figure is saved as a raster `png/<name>.png` (preview) *and* a
   vector `pdf/<name>.pdf` (for Illustrator), into `png/` and `pdf/` subfolders of the output dir.
   *(This overrides the generic stylia skill's "PNG by default" — here PDF is always produced.)*
4. **Cell-grid sizing.** Panels are sized on a 3 cm square-cell grid so they compose predictably.
5. **`figure_cells.json` manifest.** Each figure's `(rows, cols)` footprint is written to
   `output/<script>/figure_cells.json` so the intended grid size survives the tight-crop on save.
6. **Summary CSVs, not raw data.** A figure's data comes from a small pre-aggregated CSV. If the
   summary doesn't exist upstream, create it in the source repo and stage only that through
   `scripts/00_download_data.py` — never copy full per-molecule datasets here.

## The cell grid

stylia's `print` format is `SIZE = 7.09" = 180 mm` (Nature two-column width), and
`create_figure(width=w, height=h)` treats `w`/`h` as **fractions of SIZE**. Splitting that width
into `CELLS_PER_WIDTH = 6` gives true **3 cm square cells** (`plotting_base.py`):

```
width_mm  = cols / 6 × 180 mm
height_mm = rows / 6 × 180 mm
```

So a panel declares a footprint `cells=(rows, cols)` and renders at that physical size. A full
Nature page (180 × 215 mm) is **6 cells wide × ~7.2 cells tall**.

| `cells` (rows, cols) | size (mm) | typical use |
|---|---|---|
| (2, 2) | 60 × 60 | small square panel (donut, compact bar chart); 3 across a row |
| (3, 3) | 90 × 90 | square panel; 2 across a row |
| (4, 3) | 120 × 90 | tall bar chart (many categories) |
| (3, 6) / (2, 6) | full-width | wide single figure |

Rows must sum to **≤ 6 cells wide**: e.g. three 60 mm panels (2+2+2) or two 90 mm panels (3+3).
Fractional cells are allowed for off-grid sizes (e.g. `cells=(1.5, 1.5)` → 45 mm) but are an
explicit exception — prefer integer cells.

## The BasePlot pattern

Each chart is a `BasePlot` subclass. `BasePlot.__init__(ax=None, cells=(rows, cols))`:
- with `ax=None` it builds its own correctly-sized standalone figure (the normal case);
- with an `ax` supplied it draws into that axis (for composing, `cells` ignored).

`save(output_dir)` writes `png/<name>.png` (600 dpi) + `pdf/<name>.pdf` (vector, fonts embedded) and
closes the figure, targeting the plot's own figure explicitly.

```python
class MyBarPlot(BasePlot):
    def __init__(self, data, ax=None, cells=(4, 3)):
        BasePlot.__init__(self, ax=ax, cells=cells)
        self.name = "my_bar"              # output file stem
        self.is_available = len(data) > 0 # skipped (no-op save) if False
        self.ax.barh(data["label"], data["value"], color=BAR_DEFAULT)
        stylia.label(self.ax, xlabel="count", ylabel="", title="My bar")
```

An entry point builds the panels and saves each, recording footprints:

```python
def save_my_figures(data, output_dir):
    plots = [MyBarPlot(data, cells=(4, 3)), OtherPlot(data, cells=(2, 2))]
    footprints = {}
    for p in plots:
        if p.is_available:
            p.save(output_dir)
            footprints[p.name] = list(p.cells)
    json.dump(footprints, open(os.path.join(output_dir, "figure_cells.json"), "w"), indent=2)
```

**Colours** come from `src/plotting_colors.py` (semantic dicts anchored to stylia `ArticleColors`) —
never hardcode hex and never instantiate `ArticleColors`/`NamedColors` in a plot module. For a
one-off hue use the `hue(name, lighten=...)` accessor; for reference lines use `REFERENCE_LINE`
(silver); `INK` is for structural marks that must read on an opaque body (the median of a *filled*
box — see the box style below). Convention: turquoise = default/positive,
silver = reference/neutral lines, crimson = the "selected/kept" highlight; avoid plum/purple/grey as
data colours.

**Multi-panel in one file:** subclass `MultiPanelPlot` (in `plotting_base.py`) and call
`self._new_figure(nrows, ncols, cells, name)` to build a correctly-sized multi-axis figure; draw into
each axis. For a small-multiples grid where every cell is the same chart, subclass `GridPlot` and call
`self.build_grid(items, cols=..., name=..., panel_fn=..., color_fn=...)` — it owns the columns/rows
maths, edge-only axis labels and hiding of trailing empty cells.

## The shared plotting layer

A concrete panel should be **data-prep + declarative calls**, not hand-rolled matplotlib. Three shared
layers back every panel so all figures read as one system:

- **`plotting_colors.py`** — the single colour source (semantic dicts, `hue()`, `REFERENCE_LINE`, `INK`).
- **`plotting_base.py`** — `BasePlot` (+ helpers `self.label(...)`, `self.ref_line(v, axis)`,
  `self.legend({label: colour})`, `self._unavailable()`), plus the `MultiPanelPlot` / `GridPlot` bases.
- **`plotting_utils.py`** — ax-based primitives that carry the house style:
  `hbar` (+ `inside_labels=True` / `place_inside_labels`, names on the bars and no y axis, for panels
  too narrow to afford a tick-label gutter), `stacked_hbar`, `grouped_hbar` (bars);
  `box_with_jitter` (distribution boxes);
  `roc_panel` (one ROC cell); `heatmap` +
  `diverging_cmap`; `ref_line`; `swatch_legend` /
  `marker_legend`; `abbrev` / `abbrev_ticks` (genus abbreviation, e.g. `M. tuberculosis`).

**House style (applied uniformly):**
- **No panel titles.** Standalone panels carry no title (`self.label` accepts a `title` but ignores
  it) — titles and lettering are added in Illustrator. The *only* text kept is the per-cell
  identifier inside small-multiples (the model/organism name over each ROC or per-pathogen cell, and
  DR/SP subplot labels), set via `stylia.label`/`roc_panel` on the sub-axis.
- **Axis labels are sentence case**, always — "Own-assay AUROC", not "own-assay AUROC". You do not have
  to remember this: `plotting_base` wraps `stylia.label` once at import with
  `plotting_utils.sentence_case`, so a panel may write its label in any case and the figure comes out
  right. Only the first character is touched, and only when the first *word* has no internal capital —
  that is what keeps `pIC50 (nM)`, `cLogP`, `-log10(q)` and `|Spearman rho|` intact, and what makes this
  a helper rather than a `.capitalize()` call (which would also lowercase `AUROC`). Titles are *not*
  transformed: standalone panels have none, and small-multiple cell identifiers are genus abbreviations
  already cased correctly. A panel that bypasses stylia for `ax.set_xlabel` must call `sentence_case`
  itself — three do (`euos_overlap`'s inline twin-axis labels, the two `plots_column_jaccard` charts).
- **Legends over data stay readable.** Every legend uses a semi-transparent white background
  (`LEGEND_KW` = `frameon=True, facecolor="white", framealpha=0.7, edgecolor="none"`), applied by
  `swatch_legend`/`marker_legend` and by any hand-built `ax.legend`.
- **No invisible colours.** Sequential/ordered palettes must stay visible on the white page — never
  let a shade fade to near-white/transparent (`_sequential` caps the lightest tint at `lighten=0.35`).
- **Distribution boxes defer to their swarm.** `box_with_jitter` / `box_from_stats` draw an
  **unfilled** box outlined in the category colour at `BOX_LINEWIDTH = 0.5` — the house line weight,
  matching the axes spines. matplotlib's boxplot default is `1.0`, i.e. *twice* stylia's
  `lines.linewidth`, which made every box the heaviest mark in its panel and buried the jittered
  points it sits over. The median is the same colour drawn heavier (`MEDIAN_LINEWIDTH = 1.4`) so it
  still reads as the summary statistic. **Pass `face=` only when the box has something to hide or
  nothing to reveal:** a body is right where marks are drawn *inside* it (`PathogenDatasetSizesPlot`'s
  pies) or where there is no swarm at all and the fill carries the category (`rank_boxplots`). On a
  filled box the median reverts to `INK`, the one colour that survives an opaque body — several
  panels pass `face=color`, where a same-hue median would vanish.
- All colour via `plotting_colors`; dashed silver reference lines (`ref_line`); horizontal bars
  ordered first-on-top (`hbar`); abbreviated genus tick labels everywhere.

When adding a panel, reach for an existing primitive first; only drop to raw matplotlib for genuinely
unique geometry (treemap, funnel, donut, twin-axis), and even then route colour/labels/legend through
the shared layer.

## Assembling a Nature figure

Panels are composed **in Illustrator**, not in code. Because `save_figure` uses
`bbox_inches="tight"`, the saved PDF is content-cropped and its page size deviates slightly from the
exact footprint — the authoritative footprint is in `figure_cells.json`, so place each panel to its
recorded cell box. Group panels into rows whose widths sum to ≤ 6 cells. Where two panels share a
legend, drop the per-panel legends and render one standalone legend panel to place once.

## Per-figure layouts

Script-specific footprints and page arrangements. Footprints are also written to each script's
`figure_cells.json`.

### 01_ersilia_metadata.py (`save_metadata_figures`, `src/plots_metadata.py`)

#### Figure 1 panels

Step 01 renders every Figure 1 panel except the timeline (step 02) and the hand-drawn schematic (a).
Each panel is its own PNG + PDF; the figure is assembled in Illustrator from the vector PDFs, with
the panel letters added there.

| Figure 1 | panel | saved page (mm) |
|---|---|---|
| a | schematic, drawn by hand | — |
| b | `task_subtask_waffle` (18 × 14 squares, legend in 2 columns) | 48.3 × 47.8 |
| c | `output_by_subtask` (over d) | 42.25 × 25.8 |
| d | `source_type_by_subtask` (only d carries "Number of models"; x axis 0–200) | 42.25 × 24.9 |
| e | `donut_biomedical_area`, `donut_antimicrobial_disease`, `donut_license_class`, `donut_docker_architecture` | 19 mm rings |
| f | `runtime_100`, `image_size`, `output_dimension` (metric names as x-axis titles) | 36.1 + 29.0 + 29.0 wide × 29.0 |
| g | `hub_timeline` (step 02; 79 mm plot frame, `TIMELINE_FRAME_WIDTH_MM`) | 89.4 × 32.0 |

All sizes are `FIG1_*` constants at the top of `src/plots_metadata.py` (and `TIMELINE_*` in
`src/plots_timeline.py`).

**Shared frame sizes.** c, d and the three panels of f all have a 25 mm wide plot frame. g's four
tracks span exactly the 20 mm height of f's frames (`TIMELINE_TRACKS_SPAN_MM` reads
`FIG1_TECH_FRAME_MM`), so changing f's height moves g with it.

**Fixed positions.** The waffle grid and the donut rings are placed with `add_axes`, so
`tight_layout` cannot move them: the PNG and PDF agree, and every ring is `DONUT_RING_MM` at the
same height whatever the legend length. c, d and f are saved with their frames at fixed places on
pages of fixed size (their `save` methods switch stylia's tight-layout engine off first, or it moves
the frame back), and raise if a label falls outside the page.

**c and d.** The same plot frame: 25.0 mm wide, its left edge 15.3 mm from the page's left edge
(`FIG1_STACK_FRAME_WIDTH_MM`, `FIG1_STACK_FRAME_LEFT_MM`), so placed flush left their frames line up.
Heights come from `_stack_cells`, which splits `FIG1_STACK_HEIGHT_MM` so the bars of both panels are
equally thick (3.1 mm bars, 3.9 mm from bar to bar), splitting by each panel's y span (not its bar
count). It works backwards from measured constants (`_AXES_BAND_MM`, `_PAGE_PAD_MM`); re-measure them
with `tools/probe_stack_geometry.py` if the fonts or axis labels change.

**f has fixed geometry** (`FIG1_TECH_*` in `src/plots_metadata.py`, 2026-12-05). Every panel has
the same 25 × 20 mm plot frame (as wide as c and d) at the same place on its page; the first
panel's page is wider by its task-name column. Task names are shortened to Ann., Rep., Sampl. and
the metric names sit under the axes at one fixed depth, so they line up across the row. The runtime
and image-size names are shortened (`FIG1_TECH_LABELS`; the 100-molecule runtime batch belongs in
the caption). Output dimension is decade-binned, area-proportional circles, with horizontal ticks on
the decade edges (1, 10, 100, 1k, 10k), each circle between the edges of its bin. The step raises if
a label falls outside its page.

**Biomedical area** covers the 95 Activity prediction models only, in four groups (Antimicrobial,
ADMET, Antiviral, Other; `BIOAREA_GROUP` in `src/default.py`; kept over PR #8's three groups, and
Antifungal folded into Other, 2026-12-05). A model whose areas fall in two groups is counted in both,
so the segments can sum to more than the number of distinct models in the centre (100 vs 95 on the
2026-11-30 snapshot); the script prints the models counted twice. **Antimicrobial diseases** (which
replaced the Publication Type donut on 2026-12-05) splits the 53 Antimicrobial models into the top
three diseases plus Other, counted the same way (70 vs 53). Licence and architecture cover all 244
models.

**Not in Figure 1:** the pathogen circles (`pathogen_circles`, a Figure 2 panel at `cells=(2.5, 2.5)`)
are drawn by step 04 since 2026-12-05.

**Colours** (`src/plotting_colors.py`). Red, amber and lime mean the three Tasks (b, c, d, f). The
other panels avoid them:
- Biomedical area donut: four orange tones, darkest for Antimicrobial, palest for Other.
- Antimicrobial disease donut: four shades of blue (cobalt), darkest for the largest disease, palest for Other.
- Licence donut: greys, darker for more open terms, lightest for Not recorded.
- Architecture donut: muted purple, darker for AMD64 + ARM64.
- Timeline: four blues, light to dark from the top track (Models, People, Commits, Issues).

**Text size.** Every text in the Figure 1 panels is Arial 6 pt: tick labels, axis titles, legends
and the totals in the donut holes (2026-12-05). Legends in **every** figure use stylia's print default
(6 pt, also for legend titles, set in `src/plotting_base.py`); no legend sets its own size. Plain
`ax.text` defaults to 5 pt, so Figure 1 passes `FIG1_FONTSIZE` (`src/plots_metadata.py`) for it.

### 12_ecoli_endpoint_map.py (Figure 3)

**E. coli endpoint map** (`12_ecoli_endpoint_map`): one panel saved at 45.0 × 45.0 mm (declared
1.5 × 1.5 cells). Its legends and colour bar are inside the map (models top left, colour bar top right, size key bottom left), at the stylia legend size (6 pt; 5 pt before 2026-12-05). The model labels on the map stay at 5 pt.

### 02_community_stats.py (`save_timeline_figure`, `src/plots_timeline.py`)

**One** panel, `hub_timeline` (Figure 1 g), saved at **89.4 × 32.0 mm** (plot frame 79 mm wide), containing four stacked
tracks on a single shared year axis. The only figure in the repo that is deliberately not one
chart per file — see the shared-axis note above, which prescribes exactly this.

| track | y measure | hue | source |
|---|---|---|---|
| Models | cumulative | lightest blue | read from `output/01_models_metadata/models_over_time_by_task.csv` |
| People | cumulative | light blue | aggregated in-script from `commit_weeks.csv` |
| Commits | per month | mid blue | aggregated in-script from `commit_weeks.csv` |
| Issues | per month | dark blue | aggregated in-script from `org_participation.csv` |

Only the Models track is read; the other three are aggregated by the script itself from
`data/raw/github_stats/`, scoped to the **276** repos that are the Model Hub (`repo_set.csv`: 7 core
+ 269 model repositories on the 2026-12-05 snapshot) and with `default.GITHUB_BOT_ACCOUNTS` excluded.
This step merged two former scripts (community aggregation and the timeline figure), reduced to what
the timeline needs — the eight community panels and `src/plots_community.py` went on 2026-08-04.

**Stocks and flows share the figure, and the caption must say so.** Models and People are
cumulative — the height *is* the size of the hub. Commits and issues are per-month counts — the
height is a rate. **Vertical comparison across tracks is meaningless**; horizontal comparison is
the entire point of the shared axis.

**"People" is distinct COMMIT authors (109).** The issue/PR-author series (344) was dropped from
this figure; it survives in `02_timeline_series.csv` and `02_snapshot.txt`. A caption saying
"people" here is claiming people who wrote code, which is about a third of the people who took
part — worth being precise about.

**Alignment is the reason this is one file.** All four axes come out at the same left and right
edge, on one `xlim`. Four separately saved panels would each be cropped to their own tick labels
and drift out of register.

**No workflow-runs track.** GitHub deletes workflow-run records after ~13-14 months, so that
series only starts 2025-06; on a six-year shared axis it is empty for three quarters of its width.
The collector no longer fetches them, so the series exists nowhere. `HubTimelinePlot` still
supports a `no_data_before` key that shades the unavailable stretch and labels it *"no data
retained"* — currently unexercised, kept because any truncated series added later needs it. An
empty stretch of track is not the same as a stretch of no activity.

#### Everything is sized around a 4.5 mm track

From the top of the first track's frame to the bottom of the last one's, the tracks span exactly the
height of f's plot frames (`TIMELINE_TRACKS_SPAN_MM` = `FIG1_TECH_FRAME_MM[1]`, 20 mm; 2026-12-05),
with fixed 0.65 mm gaps between tracks (`_TRACK_GAP_MM`), which leaves a **measured 4.5 mm** of
drawing height each. The consequences:

- **Axes are placed by hand with `add_axes`, not as subplots.** `stylia.save_figure` calls
  `plt.tight_layout()` unconditionally, and tight_layout separates gridspec rows by `h_pad` and
  recomputes from the gridspec every time, so `subplots_adjust(hspace=...)` is silently discarded.
  Axes made with `add_axes` have no subplotspec and tight_layout leaves them alone, which is the
  only way to set the inter-track gap (`_TRACK_GAP_MM`) exactly.
- **One y tick per track, the top value, on the left.** `MaxNLocator(3)` runs only to choose a
  round top value (200 rather than 244); `_thin_y_labels` keeps that one tick, with thousands as
  "k" (3k). **Only ticks inside the view can be kept** — `MaxNLocator` routinely places one above
  the data. The zero baseline is obvious for counts, and a "0" would
  stack on the next track's top value. Tick marks are short (`YTICK_LENGTH_PT`).
- **Track names inside the frames**, placed by `_place_track_names` 0.8 mm right of each
  track's left spine, centred vertically, on a white box that hides the year gridlines. All four
  series start near zero, so the left end of each track is empty. A name outside the frame needs a
  ~20 mm column; rotated, "Commits" is longer than a 4.5 mm track.
- **"Year" under the bottom track**, at a fixed 5.0 mm below its frame (`_XLABEL_DEPTH_MM`); the
  step raises if it would overlap the year numbers.
- **Within-track breakdowns are summed away.** A 2-3 segment stack inside 4.5 mm is unreadable;
  the Models track's task split survives only in its CSV.

**Vertical gridlines only.** The year rules run down the whole figure and are how a feature in one
track is located against another; horizontal rules in a track this short read as texture.

**X ticks on the bottom track only** — marks as well as labels — so an upper track's tick marks do
not hang into the track below.

**This height is near the tight-layout floor.** `save_timeline_figure` catches "cannot make Axes
height small enough to accommodate all Axes decorations" and reports it as one plain line — a
regression guard. It deliberately does **not** report "not compatible with tight_layout", which
`add_axes` always raises and which is the mechanism working as intended.

**One blue per track, and it is decorative.** `TIMELINE_COLORS` holds four shades of blue, light to
dark from the top track to the bottom one, set explicitly because lightening one hue four times
gave steps too close to tell apart. `TIMELINE_FILL_ALPHA = 1.0`: the fills are full colour.

**Year ticks every year** (`YearLocator(1)`); only the bottom track keeps its tick labels.

**`MultiPanelPlot` does not set `self.ax`.** `BasePlot.label` / `.legend` / `.ref_line` are
therefore unavailable in this module; labelling goes through `stylia.label(ax, ...)` directly, as
in the five `plots_chembl_curation.py` subclasses.

### x01_chembl_data_curation.py (`save_curation_figures`, `src/plots_chembl_curation.py`)

- **Row 1** — `curation_discard` + `chemspace_attrition` at **2×2 cells (60 mm)** each, per-panel
  legends omitted; `curation_outcome_legend` (a standalone 60 mm swatch key for the shared
  curation-outcome taxonomy) is placed once for both. `chemspace_attrition` hides any outcome that
  removes zero unique molecules across all pathogens (e.g. Co-ADD); it stays in the shared legend.
- **Row 2** — `pool_active_ratios` + `pool_cv_auroc` at **3×3 cells (90 mm)** each. DR and SP are
  combined per panel (DR = cobalt, SP = tangerine); both show **final pools** (step-25 grown ∪
  step-26 catch-all).
- **Coverage + funnel overlap unit** — `chembl_coverage` and `pipeline_funnel` are each **~45 mm
  (off-grid, footprint `[1.5, 1.5]`)** and both drawn in **crimson** (donut covered slice and funnel
  bars encode the same "kept" quantity), intended to be overlapped by hand into one slot.
- Remaining panels (`wholecell_sizes`, `binarisation_active_ratio`, `activity_ratio_flow`,
  `activity_ratio_per_pathogen`, `cutoff_sensitivity`, `merge_auroc`,
  `lowdata_auroc`) keep their default footprints, unassigned to a row yet.

### 03_chembl_models_performance.py (`save_performance_figures`, `src/plots_chembl_performance.py`)

**Top level of the output dir** holds the condensed cross-pathogen figures:
`pathogen_activity_ratios` (2,4) and `pathogen_consensus_auroc` (2.04,1.94). Per-pathogen panels are
intermediate results and live in `individual_plots/`.

Two panels per pathogen (15 pathogens, **196 models**), written to
`output/03_chembl_models_performance/individual_plots/{png,pdf}/` with their own
`figure_cells.json`. These 30 panels are **intermediate results, not paper figures** — they exist to
inspect every model, and the condensed cross-pathogen figures live at the top level of the output
dir. Note the grids show all of step 11, which includes 3 models step 12 discarded for AUROC < 0.7 —
they are drawn unmarked, so any caption claiming "the 193 hub models" would be wrong; the `retained`
column of the summary CSVs is the source of truth. See `scripts/README.md`.

**`pathogen_activity_ratios`** — footprint `(2,4)` = **120 × 60 mm**. One dot per modelled dataset,
with the active fraction on the y axis (0–1, linear) where a reader can actually resolve it and size
demoted to **dot area**. A dashed silver line marks the 0.5 balance point. Tick labels are
genus-abbreviated, single-line and upright; columns are ordered by dataset count descending.
Data: `dataset_sizes.csv`, derived from `10_reports/10_reports.csv` (the 193 step-12 keeps).

A superseded sibling, `pathogen_dataset_sizes` (3,6), swapped the two encodings — size on a log y axis
with a per-dataset pie carrying the balance. It was dropped because a 2.5 mm two-slice pie cannot
resolve 45 % from 50 %, which is exactly the comparison the panel had to support, and because it cost
the full page width to keep *P. falciparum*'s 51 pies separable.

*Added negatives are excluded from both the size and the ratio.* `n_compounds` counts them, so size
is `n_compounds − n_added_negatives − n_added_decoys` and the active fraction is `n_positives / size`.
That reproduces the curation pipeline's own `n_mol_after` / `ar_after` **exactly** — verified for all
151 models that join to `25_pool_summary`. Only 54 of 193 models were given negatives, so the medians
barely move (1115 → 1098 compounds; active ratio unchanged at 0.365), but for those 54 the change is
large: `mtuberculosis/DR_0012` goes from 2450 compounds at 0.50 active to **1411 at 0.87**. Decoys are
zero for every model, but are subtracted anyway so the definition does not silently depend on that.
Note **54 of 193 datasets are majority-active** once added negatives come out, and none are 0 % active.

*Dot area is affine in √size, not proportional to size.* `SIZE_REF_AREA = 22` pt² at
`SIZE_REF = 10,000` compounds, everything else scaling as `√(size / SIZE_REF)`. Area-proportional dots
over a 3,500× range would mean a 59× radius ratio — the largest would blot out its column and the
smallest vanish. This is the same compromise `AREA_EXPONENT` makes in the script-01 pathogen treemap.
The size key (100 / 1,000 / 10,000 / 100,000) is generated by the same function, so read sizes off it
rather than comparing areas by eye.

*Mean bars.* A short horizontal bar per column marks the pathogen's **unweighted mean** active
fraction — every dataset counts once regardless of size. Because the very large datasets sit near 0 %
active, a size-weighted mean would fall well below the bar; the bar answers "what does a typical
dataset for this pathogen look like", not "what fraction of its compounds are active". Drawn in the
full-strength hue against the pale dots.

*Y headroom.* `Y_PAD = 0.07` above 1 and below 0, with ticks stopping at 0 and 1 so the padding never
implies out-of-range values. Without it the largest dots (~2.5 mm radius) sit on the spines.

*Variable column widths.* Widths are proportional to `n_datasets ** 0.25`, floored at `MIN_WEIGHT =
0.55` of the mean. Equal columns waste the panel — three pathogens have a single dataset and need no
spread at all, while *P. falciparum* needs every millimetre for its 51. The fourth root rather than the
square root because width only has to *separate* the dots, not encode the count: √n gave the singletons
a 2.5 mm slot, too narrow for a tick label. At 120 × 60 mm — **44 % of the original 180 × 90 mm area** —
*P. falciparum* still gets **10.9 mm** against the 11 mm it had at full page width, and the singletons
4.1 mm. Jitter and mean-bar length are fractions of each column's own half-width.

*Dot sizes are tied to the footprint.* Marker areas are absolute (points²), so condensing the panel
without shrinking them proportionally just crowds the dense clusters — `SIZE_REF_AREA` went 30 → 22
alongside the 180 → 120 mm narrowing. Rescale it whenever `cells` changes.

*Dots are drawn largest-first, in a single scatter call.* Every dot is opaque; overlap is resolved by
draw order, not by alpha (stacked pale dots under transparency read as a darker, i.e. different, hue).
One call across all pathogens rather than one per column, because matplotlib takes `zorder` per artist,
not per point — a 96-compound dot can otherwise disappear under a 300,000-compound dot from the
neighbouring column. Sorting is `np.argsort(-area, kind="stable")`, so the small dots land on top.

*Tick labels are upright, not italic.* They are single-line (no
`(n)`); the per-pathogen count lives in `dataset_sizes.csv` and the
number of dots shows it anyway. Rotated labels on a shared baseline clear each other when
`column_width × sin(angle)` exceeds the label line height, so dropping the second line halved the
clearance needed and is what let the columns narrow. At `LABEL_ROTATION = 40°` the tightest column
gives 3.4 mm of perpendicular clearance against a 2.1 mm line height.

*Mean bars sit UNDER the dots* (`zorder=2.5`). Where a pathogen has one dataset the mean lands exactly
on its own dot, and a 1.4 pt bar drawn on top swallowed it whole — *Campylobacter*'s single dataset is
96 compounds, a 0.6 mm dot.

*Palette.* Dots take the pale `FILL_LEVELS = (0.62, 0.38)` palette so heavy overlap stays readable,
outlined and topped by the darker `ACCENT_LEVELS = (None, 0.78)` of the same hue. The second accent
level sits close to the base so fill-vs-accent contrast is comparable in both passes (0.62 against
1.0, 0.38 against 0.78); that makes the two accent levels similar to each other, which is fine because
the *fills* carry the hue-repeat distinction and accents only outline. **Both levels are
needed in each call**: `distinct_colors` uses its second pass to get past the 9-hue limit, so a single
lighten value would make pathogen 10 identical to pathogen 1. The two calls index hues identically, so
a dot and its mean bar read as one category.

*Size key (`plotting_utils.size_legend`, 2026-12-05).* Three dots (100, 10,000 and 100,000
compounds) in one row, smallest on the left, each value centred below its dot, under the title
"N. compounds", in the empty top-right corner (`LEGEND_X_RIGHT`, `LEGEND_Y_TOP`). The dots are scatter
markers with the same `s` values as the data, so the key cannot drift from the marks. It measures its
text at 600 dpi (the save resolution) and must be called last, once the axis limits are final. The same
helper with `layout="column"` gives a stacked key. It replaced the nested key (`nested_size_legend`,
still used by the abx enrichment panel).

*Colour is redundant with the x axis* — one hue per pathogen via `plotting_colors.distinct_colors`,
while the tick already names it. Deliberate: it makes a column scannable and lets a reader follow a
pathogen across panels, and it means the palette need not supply 15 unambiguous hues. **Only 9
substantive hues exist in ArticleColors**, so `distinct_colors` cycles back through them at
`lighten=0.55`, placing a hue and its tint 9 apart. There is no colour legend — 15 swatches would not
be readable at panel size, and the labelled axis is the real key. Do not use `distinct_colors` as the
*sole* encoding for more than 9 categories.

This panel surfaces what the pie version hides: the **largest datasets sit at near-zero active
fraction** while the small ones are balanced or active-heavy.

- **`{pathogen}_roc_curves`** — small multiples, one ROC per model, **6 columns** (full 180 mm
  width) × `ceil(n/6)` rows, footprint `(rows, 6)`. Each panel sets `set_aspect("equal")` on a
  0–1 box so the ROC is square; without it `create_figure(nrows, ncols)` with no `width`/`height`
  squashes every panel into one default-height figure. Trailing empty cells are `axis("off")`.
  Axis labels only on the grid edges (TPR on column 0, FPR on the last occupied panel of each
  column). Curve colour = `auroc_shades(mean_auroc)`, cobalt fading colormap fitted to
  **[0.35, 1.0]** — the low anchor is below 0.5 on purpose, since fitting at chance level renders
  a chance-level curve white.
- **`{pathogen}_rank_boxplots`** — actives vs inactives out-of-fold rank, one box pair per model,
  footprint `(max(2, ceil(n/4)), 3)` — i.e. `MODELS_PER_CELL = 4`. Colours from
  `ACTIVE_INACTIVE_COLORS` (crimson / silver); legend sits **above** the axes because every row of
  the plot area is occupied by boxes.

### 13_reference_library_projection.py (`src/plots_projection.py`)

**One format for all four methods (2026-12-06, user-directed).** `13_{pca,umap,tsne,tmap}_top1000_pathogens`
are each an `AurocMatchedProjectionGridPlot`: a 2 × 8 grid laid out by hand (`fixed_page`, no tight
crop) on a page exactly **183 mm** wide (183.0 × 54.5 mm PDF), including stylia's usual 2.54 mm white
border on every side. Panels are square, 20.5 mm, with 2 mm gaps. Each panel is one organism in step 10's AUROC-matrix
order, drawn on the silver full-library density (`13_{method}_background.csv`) with that organism's
top 1000 compounds (step 10's own aggregate score) as a density-shaded scatter (cobalt → periwinkle →
crimson, chosen 2026-12-06). No axes; axis range fixed at −1 to 1 for every method. Organism titles
are centred, 6 pt. The 16th cell holds a **vertical** density key: a 16 mm bar centred on the cell's
left edge, High at its top, Low at its bottom, and "Relative density" on two lines beside its middle
(all 6 pt). The figure dpi is set to 254 so the 183 mm width is a whole number of pixels; at
matplotlib's default 100 dpi it snaps to 182.88 mm. The same compounds appear in every method's
figure; only the coordinates change.

The eos3dys (CoAdd) figure and the older 4 × 4 per-pathogen grids were removed 2026-12-06.

### Paper figure panels, steps 09, 10, 13 and 14 (2026-12-02)

Five panels sized for one page layout. Footprints are calibrated against the saved PDF page
(`plotting_base.pdf_page_mm`), so some are slightly off-grid to absorb the ~1.1–1.7 mm crop pad.

| panel | `cells` | saved page (mm) | notes |
|---|---|---|---|
| `09_auroc_top1000_pair_distribution` (+ `_key`) | (0.563, 3.135) | 84.2 × 19.1 | fixed 76.6 × 8.65 mm frame; KDE curves in full hue, light fill; no y axis; key in its own file |
| `09_endpoint_specificity` | (1.44, 1.44) | 47.0 × 46.4 | fixed 33.35 mm square frame; very small dots per endpoint, consensus as larger dots; diagonal only, no 0.5 lines; short class names in the key |
| `10_overlap_matrix_top1000_phylo` (+ `10_nonabx_…`) | (1.973, 2.98) | 97.3 × 64.9 | fixed 62 × 46.24 mm heatmap frame (colour bar 0.05 in from the grid) (grid only); non-square cells; counts at 5 pt, all other text 6 pt; x axis uses 3-letter organism codes; striped diagonal with a grey dashed outline; class bar in full hues |
| `13_{pca,umap,tsne,tmap}_top1000_pathogens` | (1.817, 6.1) | 183.0 × 54.5 | fixed 183 mm page incl. stylia border; square 20.5 mm panels; 16th cell holds the vertical density key |
| `14_abx_enrichment_bubbles` (+ `_key`) | (2.0, 3.1) start | 97.7 × 60.0 | 94 × 60 page plus step 10's pathogen-class colour band (no text); Penams after Penicillins; colour-bar ticks/outline at the frame's 0.5 pt; pathogens as rows, short class names (`BUBBLE_CLASS_LABELS`) along the bottom, colour bar on the right (ticks every 2.5); frame fixed at 61.48 × 31.6 mm (cells 2.46 × 2.11 mm, bubbles round); size from \|log2 OR\|, smallest bubble OR = 0; all text 6 pt |

**The distribution strip** has a fixed 76.6 × 8.65 mm plot frame (2026-12-06, user-directed). Every
millimetre of chrome would come out of the plot, so the density axis, top/side spines and grid are
removed and tick/label padding is tightened. Its key is a separate file
(`09_auroc_top1000_pair_distribution_key`) to place by hand.

**The overlap matrix has a fixed 62 × 46.24 mm heatmap frame** (2026-12-06, user-directed; 38 mm tall at first, raised to 43.9 mm to keep the 62.4 mm page once the x labels were shortened, then to 46.24 mm for a page 2.5 mm taller, 64.9 mm, on 2026-12-07; 56 mm wide until 2026-12-07). The frame is
the grid itself; the class band, mean row and colourbar sit outside it. The counts in the grid and
the mean row are 5 pt, everything else 6 pt (`OverlapMatrixPlot.chrome_fontsize`). The AUROC matrix
keeps its 5 pt chrome. A colour-only variant was compared and rejected (2026-12-02, user-directed:
keep the numbers); `OverlapMatrixPlot(annotate=False)` still draws it. Since 2026-12-06 the x axis
uses 3-letter organism codes (`ORGANISM_CODES`: Cam, Hpy, Ngo, Ent, Eco, Kpn, Aba, Pae, Sau, Spn, Efm,
Mtb, Cal, Pfa, Sma; rows keep the names), and the blanked diagonal cells are grey stripes on white
(`_hatch_diagonal`) inside the dashed outline. The AUROC matrix keeps full names and grey cells.

**`frame_mm` works with axes dividers.** `_fix_frame` grows the divider's base box until the grid
it carves out hits the target, so tracks and colourbars appended with `make_axes_locatable` stay
outside the fixed frame.

**Annotation tracks are vector rectangles.** `_MatrixPlotBase._track` draws one `Rectangle` per
cell instead of an `imshow` raster: a 1 × n image is upscaled and smoothed by PDF viewers and
Illustrator, so neighbouring class colours bled into each other. This applies to every matrix that
uses the track (step 10 AUROC/overlap, step 14 heatmap). The overlap matrix also uses the full class
hues rather than the 0.55/0.3 tints.

**The UMAP key has no numbers.** Each panel's point density is min–max normalised on its own, so the
key shows only Low/High ends.

**Bubbles are sized symmetrically** (2026-12-06, user-directed; the triangle variant was removed the
same day). `AbxEnrichmentBubblePlot` sizes by |log2(OR)| capped at `ABX_ENRICHMENT_LOG2OR_CAP`, the
rule the triangles used, with the bubble DIAMETER growing as the square of |log2 OR| / cap (2026-12-07, on trial; was linear in area, which made the sizes look alike), so OR 4 and OR 1/4 draw the same size and depleted (blue) cells are readable;
OR = 0 has no finite log and is the smallest bubble. The largest bubble is 1.3 of the cell pitch (user-directed, "more striking even if it
overlaps"); bigger bubbles sit behind smaller ones where they overlap. `ABX_ENRICHMENT_OR_SIZE_CAP` (the raw-OR size cap) was removed with it. The key
(`14_abx_enrichment_bubbles_key`) shows OR > 1 and OR < 1 rows at OR or 1/OR = 4, 32, 1024, the OR = 0
bubble, and the significance fill.

**The bubble size key follows the grid.** `AbxEnrichmentBubbleKeyPlot` now takes the main grid's
live `max_area`, so its circles match the bubbles drawn at the current footprint.

## Gotchas

- **Log-axis bar charts:** draw bars from a *finite positive* baseline (`bottom=floor`,
  `height=value−floor`), not the default `bottom=0` — on a log axis 0 maps to −∞, so bars render
  as huge paths overflowing the axes in the vector PDF (invisible in the clipped PNG). See
  `PipelineFunnelPlot` and `HitPromiscuityPlot.Y_FLOOR`.
  **This bug is invisible in review.** `HitPromiscuityPlot` shipped with `bottom=0` for a while: its
  PNG looked perfect because the raster clips, while the PDF carried path vertices at
  **y = −28,828 pt on a 131 pt page**. Checking the PNG proves nothing.

  **Audit at the source, not the PDF.** The reliable check is a property of the code: *a `bar`/`barh`
  call on a log-scaled axis with no explicit `bottom`/`left`*. Grep for `set_yscale("log")` /
  `set_xscale("log")` and inspect the bar calls near each one. Auditing the rendered PDF instead is a
  trap — a hand-rolled scan of path coordinates gives **false positives**, because matplotlib wraps
  rotated text and grouped artists in `q … cm … Q` blocks, so a raw coordinate is in local space, not
  page space. A 90° rotation turns a raw y into a page x, which made the perfectly healthy
  `02/lowdata_auroc` look like it had geometry 121 pt below its page. Doing it properly needs a real
  parser (`pikepdf`), which is not currently a dependency.

  As of the last audit there are **four log axes** in `src/`: `PipelineFunnelPlot` and
  `HitPromiscuityPlot` (bars — both use a finite floor) and `TaskMetricBoxPlot` /
  `PathogenDatasetSizesPlot` (boxes and scatter, which have no zero baseline and cannot be
  affected). Only bar marks are exposed. (A fifth, `PublicationLagPlot`, went with the retired
  growth strip; it was verified clean by decompressing its PDF's *content* stream and checking no
  path coordinate exceeded the MediaBox. Note a naive byte scan of every stream in a PDF reports
  false hits — the embedded font subsets are binary and full of large integers — so restrict any
  such check to the ASCII content stream.)

- **Run in the stylia env:** figures must run in a conda env with stylia installed (e.g. `paper`),
  not `base`.
- **Small multiples need explicit sizing:** `stylia.create_figure(nrows, ncols)` sizes the *whole
  figure* to the format default, so an N×M grid gets N×M squashed panels. Always pass
  `width=cols/6, height=rows/6` and, for aspect-critical charts (ROC, PR, calibration), also
  `ax.set_aspect("equal", adjustable="box")`.
- **Data provenance:** record the source snapshot/version (e.g. ChEMBL release) in the script
  docstring; stage summaries via `scripts/00_download_data.py`, never ad-hoc copies.

### 05_euopenscreen_validation.py (`save_euopenscreen_figures`, `src/plots_euopenscreen.py`)

Six panels are sized for the paper figure at **`SMALL_SQUARE = (1.5, 1.5)` = 45 × 45 mm**, arranged as
**two rows of three** below the step-03 row. Everything else in this script keeps its roomier
footprint — those are inspection figures, not paper panels.

| row | panels | crop widths |
|---|---|---|
| A | `hit_promiscuity`, `euos_overlap`, `exclusive_hit_model_rank_percentile_dedup` | 41.1 + 45.0 + 39.9 = 126.0 mm |
| B | `consensus_max_percentile_by_activity_dedup`, `hit_exclusivity_auroc`, `submodel_auroc_summary` | 33.4 + 50.0 + 44.4 = 127.8 mm |

Both rows still clear a 183 mm page row. Re-measure them from the saved PDFs whenever a footprint
moves — this table has gone stale twice already.

#### The six landscape panels have fixed plot frames (2026-12-06)

**Every one of the six has a fixed plot frame** (`BasePlot.frame_mm`, set through `_framed` in
`save_euopenscreen_figures`): `save` lays the decorations out once, switches the layout engine off and
builds the page around a frame of exactly that size, and raises if the frame comes out different or
any text falls off the page. They are laid out together, so what has to line up is the **plotting
rectangle**, not the file. This replaced tuning each `cells` footprint until a tight crop landed the
frame near the reference, which only got within ±0.09 mm (2026-08-05 to 2026-12-06).

| panel | frame w × h (mm) | constant | page (mm) |
|---|---|---|---|
| `euos_overlap` *(reference height)* | 24.3 × 26.0 | `FRAME_OVERLAP` | 45.2 × 40.1 |
| `submodel_auroc_summary` | 24.3 × 26.0 | `FRAME_OVERLAP` | 45.8 × 39.0 |
| `hit_promiscuity` | 26.8 × 26.0 | `FRAME_PROMISCUITY` | 41.2 × 39.5 |
| `exclusive_hit_model_rank_percentile_dedup` | 26.8 × 26.0 | `FRAME_PROMISCUITY` | 39.9 × 39.0 |
| `hit_exclusivity_events` | 24.1 × 26.0 | `FRAME_EVENTS` | 41.2 × 42.5 |
| `consensus_sum_by_hit_class_dedup` | 24.1 × 26.0 | `FRAME_EVENTS` | 38.1 × 44.5 |

**One height for all six** (`EUOS_FRAME_H_MM`), `euos_overlap`'s. **Widths are matched in pairs**
(user rule 2026-12-06): `euos_overlap` ↔ `submodel_auroc_summary`, `hit_promiscuity` ↔ the model-rank
panel, `hit_exclusivity_events` ↔ `consensus_sum_..._dedup`. The pages stay unequal because each
panel spends a different amount on chrome (a second x axis, an AUROC column, 45° class labels). The
`WIDE_*` / `BOX_EVENTS` footprints now only set the starting canvas.

**`euos_overlap` is the reference because it is the constrained panel.** 40 × 30 mm was tried and only
works for `hit_promiscuity`: `euos_overlap` spends its height on chrome twice over — *two* x axes, each
with ticks and a label — so at a 30 mm crop the axes came out **9.5 mm** tall for 7 genus rows that
need 17.8 mm at the house 6 pt, and the labels collided outright. It cannot give height back, so
everything else comes to it. The general rule: a twin-axis panel pays its chrome twice, so its height
floor is set by the *rows*, not by the footprint you would like. Its width also carries a deliberate
**+2 mm** (written `1.395 + 2 / 30`, 1 cell = 30 mm) over the tuned 45.0 mm crop so the panel breathes;
at 40 mm the library axis loses its `50000` tick and degrades to endpoints only.

**How to re-tune** when a panel's chrome changes (a tick label, an axis label, a rotation, a legend):
the relation is `axes = cells/6 × 180 mm − chrome` with chrome near-constant, so correct
`cols += dw/30`, `rows += dh/30`, iterate 4–6 times, then **local-search the last ~0.1 mm** — the
analytic solve lands ~0.2 mm out because the tight bbox quantises to text extents (~0.25 mm steps).
Measure the **axes** via `ax.get_position()` scaled by the figure size, *not* the crop: `crop_size_mm`
predicts height exactly but runs ~1.2 mm under on width, and `pdf_page_mm` measures the page, not the
plotting area. `hit_exclusivity_events` and `consensus_sum_..._dedup` are both at a quantisation floor
— searched at a 0.001-cell (0.03 mm) grid with no closer value on offer — which is why they sit
0.1 mm low rather than exact.

**Two older sizing flavours are now retired** and should not be reintroduced for these six: matching
another panel's *crop* (`WIDE_RANK` used to match `hit_promiscuity`'s), and fitting under a *bound*
(`WIDE_SUBMODEL` used to be "at most 45 × 40"). The shared-axes-height rule supersedes both; the
submodel panel satisfies its old bound anyway at 44.4 × 38.9 mm.

**Three per row, not six.** Six at 45 mm is 270 mm against a 183 mm row — only four fit. Two rows of
three leaves ~42 mm of gutter to distribute and puts the page at 62 (step-03 row) + 45 + 45 = **152 mm
of the 170 mm budget**. Squeezing six into one row would mean 30.5 mm each, below the repo's
documented 45 mm floor, and these panels carry 7 genus tick labels.

**Legends are stripped and emitted as standalone `*_key` panels** (`KeyPanel`, following script 02's
`curation_outcome_legend`): `euos_overlap_key` (4 entries, colour = leakage and hatch = which axis),
`exclusive_hit_model_rank_key` (7 organisms with their hit totals), `hit_exclusivity_auroc_key` and
`submodel_auroc_summary_key` (2 entries each). Place each once in Illustrator. Panels take
`legend=False`; `grouped_hbar` gained the same switch. Keys and panels share their definitions
(`SUBMODEL_KEY_ENTRIES`, `euos_overlap_handles()`, and the rank key built from the plot's own
`segment_totals`), so a key cannot drift from the marks it explains.

**Axis labels had to become terse.** At 45 mm a sentence-length label doubles the panel's crop:
`consensus_max_percentile_by_activity_dedup` came out **77 mm tall** with its original
*"library percentile of best-model score (7 models), no training-set compounds"* y label, because a
rotated label that long sets the crop height. The short forms below carry the model count, dedup
status and full phrasing **into the caption instead** — a real transfer of information out of the
panels, so the caption is now load-bearing.

| panel | was | now |
|---|---|---|
| `consensus_max_percentile_…` | "library percentile of best-model score (7 models), no training-set compounds" | "Best-model percentile" |
| `hit_promiscuity` | "number of pathogens the compound is a hit for" | "Pathogens hit" |
| `submodel_auroc_summary` | "AUROC on own EU OpenScreen assay (dedup)" | "Own-assay AUROC" |
| `exclusive_hit_model_rank_…` | "rank of the hit pathogen's own model (of 7)" | "Own-model rank (of 7)" |

The *now* column shows the rendered label. Panels may write these in lower case in code — the
sentence-case wrap in `plotting_base` capitalises them (see the house-style list above).

**`exclusive_hit_model_rank_*` carries no grid and no chance line.** The dashed neutral rule marking
`n_chance` (the count expected if the own-model rank were random, `n_total / 7`) was removed: nothing
on the panel said what it was, a bare grey rule reads as a threshold or an axis break, and it ran
straight through the bar-top numbers. The value is still in the summary CSV's `n_chance` column, so it
belongs in the caption where it can be named. The y grid went with it, for a structural reason worth
generalising: **a bar whose top lands near a gridline puts its value label onto that line**, and no
fixed label padding fixes it, because whether it collides depends on where the counts happen to fall
against the tick locator — 3 pt of padding cleared `19` and `41` but left `37` sitting exactly on the
40 line. Since every bar is annotated with its exact count, the grid was redundant anyway; dropping it
makes the labels legible by construction rather than by luck.

**`euos_overlap` has no gridlines on either axis**, set explicitly rather than left to the rcParam
default (`axes.grid = True`), so re-enabling one is a deliberate act. With two x scales on one panel a
vertical guide is ambiguous by construction — nothing tells the reader whether it belongs to the
library scale or the actives one — and a grey vertical crossing a stacked bar additionally reads as a
division in the data.

Getting there took two passes worth recording. The grid was first kept and merely reordered, which
turned out to be harder than it looks: `twiny()` axes draw *after* the parent, so the library axis's
gridlines sat **on top of the actives bars**, and `set_axisbelow` cannot fix that — it orders a grid
against its own axes' artists, and those bars belong to the other axes. The working fix was to switch
both grids off and re-draw the library-tick guides on the *bottom* axes at `zorder=0`. That rendered
correctly and was still dropped, because thin and correctly-layered did not cure the ambiguity. Bars
this legible do not need a grid at all.

The actives axis keeps `MaxNLocator(nbins=4)` — the default locator offered just 0 and 200 over a
0–397 span, too coarse to read a bar against.

**Axis names sit inline, at the left end of their own tick row** (`_inline_axis_labels`), not centred
beyond it — `Actives` on the bottom row, `Full library` on the top. A centred label costs a whole text
row *per axis*, and this panel has two, so ~8 mm of its height went to naming them; set on the tick
row they occupy the empty corner left of the numbers, under the column the genus labels already claim.
That single change took the plotting area from ~19 mm to 25.8 mm at an unchanged 40 mm crop — by far
the cheapest height available on a twin-axis panel.

Two details make it work. The row's y is **measured**, not assumed: the label is pinned in axes
coordinates to the mid-height of the drawn tick labels, so it stays on their line whatever the tick
padding or font size (hence `tight_layout` + `draw` before pinning). And `LABEL_X = -0.10`, well left
of the -0.02 tried first: the `0` tick is *centred* on the axes' left edge, so it reaches into
negative axes coordinates itself and a name set too close lands on top of it.

Dropping the centred labels means `label()` is called with everything empty purely to clear stylia's
placeholders — omit it and the panel ships with a literal **"Y-axis / Units"** down its left edge,
since the inline names are set on the axis objects directly and never go through `label()`.

`ACTIVES_TICK_BINS` came back down to **3**: once the genus labels take their ~14 mm out of a 40 mm
panel, 4 tick numbers run together (`0 100200300`).

**Never set a per-panel label size.** stylia puts *every* label at one size — `axes.labelsize`,
`xtick.labelsize`, `ytick.labelsize`, `axes.titlesize` and `legend.fontsize` are all 6.0 — and a panel
carrying two label sizes reads as a mistake, not as emphasis. This panel's genus ticks ran at 5 pt for
a while, to buy height back when it was short of it, which left them visibly smaller than the numbers
on the other axis. Moving the axis names inline freed enough room to drop the override: the axes gives
each of the 7 rows 3.7 mm against a 2.5 mm line height at 6 pt.

If a panel seems to need smaller labels, it needs a different layout — shorter label text, a bigger
footprint, or chrome removed (as here). `st.FONTSIZE_SMALL` (5) remains correct for *annotations* —
bar-value callouts, key text, in-axes legends — which are a different class of text from labels.

*Hatch density is tied to bar height.* The library bars carry `HATCH = "//////"` at
`HATCH_WIDTH = 0.4`, not matplotlib's `"//"` at the default 1.0 pt stroke. At 45 mm a bar is ~1.5 mm
tall, and a sparse hatch lands one or two strokes on it — that reads as a printing defect, not a
texture. The stroke has to be thinned as the hatch tightens, or the slashes merge into a solid block
and the fill colour underneath is lost. `set_hatch_linewidth` is per-patch (matplotlib ≥ 3.10), so no
global rcParam is touched. `euos_overlap_handles()` pulls both constants off the class, so the key
swatch cannot show a coarser texture than the bars.

**`hit_promiscuity` bars fade with `n_pathogens` — the x axis, not the bar height**
(`plotting_colors.count_shades`, the ordinal counterpart of `auroc_shades`). Palest for the
organism-specific singletons, darkest for the pan-active 7-pathogen bin, so the gradient runs the same
direction as the thing the panel is about. Shading by the bar's own *count* was tried first and reads
backwards — it makes the singleton bin the darkest mark on the panel, and it merely restates the y
axis. **Pick the variable the gradient is supposed to mean, not the one the mark already shows.**
The exact count is annotated on every bar, so colour is never the sole encoding.

`count_shades` always ramps pale-at-minimum to saturated-at-maximum, so reversing a gradient is a
matter of which variable you hand it — there is no direction flag. `log=True` fits on log10, for
quantities spanning decades where a linear fit would drop everything below the largest value into the
palest step or two; leave it **off** for a short ordinal range like 1–7, where log instead bunches the
high (darkest, most interesting) end together. `headroom` extends the fit floor below the minimum by a
*fraction of the observed span* — a fraction so it means the same on both scales — for the reason
`auroc_shades` anchors below chance: fitted exactly at the minimum, the smallest mark renders white
and vanishes. A legibility margin, not a data threshold.

**Step-05 pathogen colour comes from step 03, not from `SHARED_ORGANISM_COLORS`.** The panel that
breaks a total down BY pathogen — `exclusive_hit_model_rank_*` (with its key) — takes the hues `pathogen_activity_ratios` assigns, via
`plotting_colors.pathogen_activity_colors`. One pathogen therefore has one colour across steps 03 and
05. This is not cosmetic: the two palettes still **disagree** for most organisms, so leaving each panel
on its own palette would put the same pathogen in two colours inside one printed figure.

The worst case of that disagreement has since been fixed at the source. The positional palette used to
*swap* two organisms against the shared one — step 03 gave *S. aureus* the lime the shared palette
gives *E. coli*, and *E. coli* the periwinkle it gives *S. aureus*, which is the single most confusing
way two palettes can differ. `plotting_colors.PATHOGEN_HUE_SWAPS` now exchanges that one pair after the
positional assignment (via `swap_pathogen_hues`), so **E. coli is lime and S. aureus periwinkle in both
palettes**. The swap is applied inside both `PathogenActivityRatiosPlot` and
`pathogen_activity_colors`, so the panel and its step-05 consumers cannot drift apart. Every other
organism may still differ between the two palettes — do not mix them in one figure.

Those hues are **derived, not frozen**: step 03 colours *positionally*, `distinct_colors(n)` over
pathogens ranked by dataset count descending, so there is no fixed hue per pathogen to import and a
hardcoded copy would silently stop matching as soon as the ChEMBL curation adds or drops a dataset.
`plots_euopenscreen._step03_pathogen_colors` reproduces the ranking from step 03's own
`dataset_sizes.csv` — the module's **only** sibling-output dependency, and it degrades to a single hue
if step 03 has not run.

The **accent** level `(None, 0.78)` is used throughout, not step 03's pale `(0.62, 0.38)` dot fills.
The pale level was tried on `exclusive_hit_model_rank_*`'s bar segments — matching what step 03 puts
in its dots — and reverted: the pale level is too weak on small marks. One level, everywhere.

**Marker areas are absolute and must be rescaled with the footprint.**
`submodel_auroc_summary`'s consensus dot went 90 → 40 pt² and its sub-model dots 16 → 8: at 45 mm the
7 rows share ~33 mm of axes (a 4.7 mm pitch), and a 90 pt² dot is 3.3 mm across — it crowded its
neighbours' rows and buried the sub-model spread. Same coupling as `SIZE_REF_AREA` in step 03.

#### Score-distribution boxes (`ScoreByHitClassPlot` and its two subclasses)

**No box is filled, and `inactive` is silver.** The class is the background the hit classes are
read against, not a finding: on the activity panel it is 97,162 of 97,590 compounds, so in cobalt
it carried the weight of a substantive category and dominated a panel that exists to show the 428.
Silver is the palette's reserved neutral. Its box is an outline with nothing behind it, which is
the right weight for a background class.

**`consensus_max_percentile_by_activity_dedup` is `BOX_NARROW` = 40 mm tall x 31.5 mm wide**
(crop 31.3 x 41.1). Two categories need no width. **1.05 cols is the floor while the tick labels
carry their class sizes** — `(n = 97,162)` is 10.4 mm on its own, so the two labels collide below
this (+1.5 mm clearance here, -0.3 mm at 0.9 cols). Moving the counts to the caption, as step 01's
`TaskMetricBoxPlot` does, would reach ~24 mm; they are kept because the 428-vs-97,162 imbalance is
the context for everything else in the panel.

**The active tick label is just "active".** The `(>=1)` qualifier came off — what it meant (a hit
in one or more of the 7 primary assays) belongs in the caption, and at this width it cost a line.

**Historically: fill only a box with nothing to reveal.** These panels used to pass `face=` for every class,
which hid all 428 active points behind their own box — only the ones spilling past the quartiles
were visible — and forced the median to INK, since a same-hue median cannot be seen on an opaque
body. `box_from_stats` already implements the house style; the panel was overriding it. Now the
`inactive` class keeps its fill (~10^5 compounds, genuinely never shipped per-molecule) and every
class that ships points is unfilled, so the swarm carries the distribution and the median takes the
class colour. Box width 0.5 and jitter 0.20 match the step-01 technical boxes
(`TaskMetricBoxPlot`); the `box_from_stats` defaults (0.34 / 0.12) are sized for far fewer points.
This applies to both box panels — `consensus_sum_by_hit_class_dedup` and
`consensus_max_percentile_by_activity_dedup` (the non-deduplicated `full/` variants were removed on
2026-12-01).

**`consensus_max_*` panels print their AUROC**, carried in a new `auroc` column on every row of the
box-stats CSV. **It cannot be derived downstream, and the obvious shortcut is wrong.** AUROC is the
mean rank percentile of the positives only when the percentile is ranked over the *evaluated* set;
here the score is ranked over the whole scored library (106,290) and the AUROC is over the smaller
evaluated subset (97,590 after dropping unlabelled, then training-set, compounds). Those sets
differ non-randomly — dedup preferentially removes high scorers, because promiscuous hits are the
ones ChEMBL trained on — so the shortcut gives **0.7795 against a true 0.7937** (2026-12-06 snapshot). The inactive
scores are never shipped, so the column is the only route to the number. (The identity *does* hold
for `hit_exclusivity_events`, whose percentiles are ranked within their own evaluated set.)

**`consensus_max_percentile_roc_dedup` is the same numbers read the other way**,
drawn with the shared `plotting_utils.roc_panel` so it reads identically to the per-organism ROC
grid, in the active class's colour. Neither view replaces the other: a pair of boxes cannot answer
"how much of the library must I screen to recover half the hits", and a ROC cannot show that 16% of
the actives score below the inactive median. The curve is exported thinned
(`_thin_curve`, 800 vertices) for the same reason the AUROC is exported — the ~10^5 inactive scores
never leave `run_consensus_max_by_activity`, so it cannot be rebuilt at figure time.

**Within-model normalisation is not just an axis change.** On the non-deduplicated data (2026-12-06
snapshot), raw max scores give AUROC 0.7952; converting each model to its within-model library
percentile before taking the max gives 0.8330 (deduplicated: 0.7489 → 0.7937).
Only the final *re-ranking* is monotone — the per-model normalisation changes which model wins, and
is worth ~0.04 AUROC.

#### `hit_exclusivity_events` — the distribution behind the AUROC bars

A companion to `hit_exclusivity_auroc`, at **`EVENT_SQUARE` = 40 × 40 mm** (cells are 3 cm, so
mm/30 → 4/3), showing what the bars summarise. Smaller than the ~49 mm `EXCLUSIVITY_BARS` of the panel
it accompanies because ~13 % of its width goes to the AUROC column outside the axes; measured crop
is 40.4 × 41.0 mm. Two lanes per organism — shared hits (periwinkle, upper) and exclusive hits (amber,
lower) — drawn as a **matplotlib event plot**: one vertical line per hit, at that compound's
percentile in its model's ranking of the whole evaluated set. Mass to the right = hits upranked.
Organisms are ordered by the same rule as the AUROC panel (best on top) so the two read together.

**The right-hand axis is the same quantity as the ticks, not a second variable.** AUROC is the
mean rank percentile of the positives — exactly `(auroc * n_neg + (n_pos + 1) / 2) / n`, which at
this prevalence is the mean of the plotted ticks to four decimals. The printed value is therefore
where its lane's centre of mass sits. `eval_euopenscreen._check_percentiles_match_auroc` asserts
the identity when the CSV is written, so a mis-joined export fails loudly instead of drawing a
plausible-looking wrong distribution.

**Lines, never a density.** *P. aeruginosa* exclusive is one compound and *E. faecium* four; a
smoothed curve over one point draws a shape that is not in the data. One tick per compound cannot
overstate the evidence, and it removes any bandwidth or bin-width choice.

**The AUROC pair shares one line per organism, `shared / exclusive`, and keeps both colours.**
A tick label is one text object and therefore one colour, so this is drawn as three free texts —
value, slash, value — anchored right / centre / left, which stays aligned whatever the glyph
widths. `AUROC` is a header above the column, not a rotated axis label: rotated it is nearly as
tall as the whole 40 mm panel, and a vertical label beside a column of numbers reads as an axis
that is not there.

**The column's offset is MEASURED, in points, not guessed.** `_text_width_pt` renders the widest
left-hand value and the slash is placed at `clearance + that width + gap`, so the only free
parameter is a 3 pt clearance. Two earlier versions got this wrong in opposite directions: an
axes-fraction offset laid the numbers on top of the plot, and the hand-set point offset that
replaced it left **11.4 pt (~4 mm) of dead space** because it had to be generous enough to clear a
width nobody had measured. On a 40 mm panel that is the dominant layout cost — removing it took the
axes from **8.3 mm to 12.0 mm wide, +45 % of plotting area** at the same footprint. Points rather
than fractions so the clearance survives a change of footprint.

**It carries no genus labels, and that is tied to its row order.** Its frame has exactly
`euos_overlap`'s height (fixed frames, above), and it adopts that panel's y limits **(-0.6, n - 0.4)** rather than a
symmetric (-0.5, n - 0.5). The limits matter as much as the height: the spans differ (7.2 vs 7.0), so
equal heights with unequal spans drift the row centres ~0.4 mm apart by the top of the panel. The two
are placed side by side against **one** set of names, which frees the ~14 mm the labels used to take.

**Active counts are compound-level and reconcile with the exclusivity split (2026-08-05).**
`load_euos_primary` collapses duplicate SMILES in the primary-assay labels, keeping the highest bin
("Active prevails", the same rule upstream uses for `02_merged`). Before that the labels were
measurement-level — one row per assay well — so structures the library registered twice were counted
twice, and the own-assay active count sat up to 1 above `exclusive + shared` for 4 of 7 organisms.
The two now agree exactly, which matters here because
`hit_exclusivity_auroc` and `hit_exclusivity_events` are read against the own-assay panels. Row order
is unaffected — `n_active` moved by ≤1 and crossed no boundary — so none of the six matched footprints
needed re-tuning.

**One helper, `overlap_row_order`, defines the row order for EVERY panel with a pathogen y axis** —
`n_active` ascending from the leakage report, bottom row first. `_apply_row_order` adapts it per panel
(unknown organisms are appended, never dropped) and `save_euopenscreen_figures` resolves it once and
threads it in as `row_order=`. Panels on it: `euos_overlap`, `hit_exclusivity_events`,
`hit_exclusivity_auroc`, `specificity_index`, `submodel_auroc_summary`.
Sorting independently in each would work until the active counts moved and then silently relabel every
row of one panel. Suppressing the labels and adopting the order are also ONE decision in the code:
without a `leak_df` the panel keeps its own metric order AND its own labels, so it can never end up
with unlabelled rows in an unrelated sequence.

**The trade-off is explicit:** these panels used to sort by their own metric, best on top, which is
easier to rank *within* one panel. A shared order makes any cross-panel comparison a glance instead of
a lookup, and the metric is still on the axis, so nothing is hidden. The matrix panels
(`cross_organism_heatmap`) are **not** on this
order — they carry pathogens on *both* axes, so a reorder has to move rows and columns together to keep
the diagonal meaningful, and they are already mutually consistent on `SHARED_ORGANISMS`.

**`*` marks an AUROC computed over `_SMALL_N` = 10 hits or fewer** (four of fourteen; two are
n = 1 and n = 4). A flag, not a filter — nothing is dropped. **The caption must say what it means.**
It also has to be part of the width measurement: the pad is measured on the FORMATTED string, so a
bare-number measurement would let a marked value creep back over the plot.

**Tick width is 0.4 pt.** At 0.6 the dense lanes (S. aureus exclusive, 176 hits in ~12 mm) closed
into a solid block and hid the clustering the panel exists to show.

**No chance line at 0.5.** On the AUROC panel a 0.5 rule marks a threshold for a single bar; here
every lane is a spread that straddles it anyway, so the rule only draws a stripe through all
fourteen lanes.

**Two traps, both of which produced a silently wrong panel during development:**
- **Know which bar helper inverts the y axis, because only one of them does.** `hbar` calls
  `invert_yaxis()`, so its **first element lands on top**; `grouped_hbar` and bare
  `ax.barh`/`scatter` on `arange(n)` leave the axis alone, so their **first element is at the
  bottom**. `MetricByOrganismPlot` uses `grouped_hbar` (bottom-first); `specificity_bars` goes
  through `hbar` (top-first) and is the one panel that must be handed the shared row order
  **reversed** — `SpecificityIndexPlot` does exactly that. Get it wrong and the panel is a mirror of
  the ones it is meant to be read against, with nothing erroring. This panel places its own lanes, so
  it needs `set_ylim(-0.5, n-0.5)` to put index 0 at the bottom.
- **Verify row order by screen position, not tick index.** `get_yticklabels()` returns labels in
  ascending *data* order, which on an inverted axis is top-to-bottom — so a naive readout reports a
  correct panel as reversed. Sort the labels by `get_window_extent().y0` instead.
- **Lane geometry is computed once, in `_lane_y`.** The ticks and the right-hand labels are
  positioned independently; when that arithmetic was written out twice, fixing the sign in one
  place swapped every printed AUROC onto the wrong lane while the figure still looked entirely
  reasonable. Never inline the offset.

**The twin axis must have its grid switched off.** It inherits the style's grid and its ticks are
at the 14 lane positions, so left on it rules a grey line through every lane and the tick marks
read as data.

**Data.** `05_hit_exclusivity_percentiles.csv` (732 rows for dedup), one row per active:
`pathogen, code, eosid, subset, set, inchikey, smiles, percentile`. Written by
`eval_euopenscreen.run_euopenscreen` alongside the AUROC record it unpacks; only its `dedup` rows
are written, as for the other long-form tables.

### 17_eosquality_training.py (`save_eosquality_training_figure`, `save_inner_outer_figure`, `src/plots_eosquality_training.py`)

Five panels, all fed only by summary CSVs (`17_summary.csv`, `17_inner_summary.csv`, `17_groups.csv`, `17_density.csv`).
Row labels are `<pathogen> <eos id>` (or `Cytotoxicity` / `Antibiotic resemblance` + id).

| panel | cells (rows × cols) | content |
|---|---|---|
| `17_eosquality_training` | 9 × 6 | one row per endpoint group; columns: Tanimoto to 5-NN (raw), Tanimoto percentile, physchem percentile (dashed line at 0.5), structure-in-training (bar of mean), scaffold-in-training (bar of mean). Boxes = IQR with min–max whiskers. |
| `17_eosquality_inner_outer` | 5 × 3 | per row, a grey box (training set vs itself, leave-one-out) and a coloured box (reference sample vs training set), same height, IQR + median only, rows sorted by the inner median. |
| `17_eosquality_inner_outer_nolabels` | 2 × 2 | same, without row labels. |
| `17_eosquality_dumbbell` | 2.6 × 3 | pathogen-activity rows only. Medians joined by a grey line, translucent IQR bands; inner dot area = training-set size (log scale, 100–100,000); outer dot and band coloured by pathogen (`distinct_colors`, 9 hues, lighter tints repeat). Model ids sit in a column spread over the full figure height, joined to the row ticks by thin grey Bézier leaders (`_leader_labels`). |
| `17_eosquality_dumbbell_violin` | 1.715 × 2.238 | as above, bands replaced by violins (peak-scaled KDE, 1st–99th percentile, 0.9 of a row high); frame fixed at 53.808 × 45.268 mm (page 87.2 × 79.6); x axis on top, its title on the first model label's line; reference-library key below the frame (centred, 3 columns), training-set size key on the right (10²–10⁵). |

- **Colours:** by group kind — periwinkle (activity), crimson (cytotoxicity), cobalt (antibiotic
  resemblance); the inner box is `REFERENCE_LINE` silver.
- **Layout gotcha:** stylia's `save_figure` calls `plt.tight_layout()`, which resets any manual
  `subplots_adjust` (it leaves wide gutters between narrow axes). These panels therefore set
  `fig.set_layout_engine("none")`, set margins by hand, and save with `_save_keeping_layout()`
  (600 dpi PNG + vector PDF, `bbox_inches="tight"`) instead of `BasePlot.save`.
- **No cutoff** is drawn or applied anywhere in these panels.

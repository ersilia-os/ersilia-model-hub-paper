"""The hub timeline: four thin tracks on one shared year axis (script 02).

This is the repo's only time-series figure. The four series it draws — models, people, commits,
issues — are aggregated by ``scripts/02_community_stats.py``, except the Models track, which it
reads from ``output/01_models_metadata/models_over_time_by_task.csv``. Drawing them as four
separate panels was the alternative and does not work: each would carry its own x axis, so nothing
could be read across them, and they cannot simply be stacked afterwards because
``stylia.save_figure`` crops every file to its own content and their left edges land at different
x positions.

This module draws every series into **one** figure with stacked axes (``MultiPanelPlot``), the
remedy ``docs/figure_conventions.md`` gives for panels that must share an x axis. So this is not an
exception to the one-chart-per-file rule.

Two kinds of quantity share the figure and a caption must say so:

- **stocks** (models, people) are cumulative — the height *is* the size of the hub;
- **flows** (commits, issues) are per-month counts — the height is a rate.

They are not comparable to each other vertically. What IS comparable is the horizontal position
of every feature, which is the entire point of the shared axis.

The tracks are only ~4.5 mm tall, and nearly every layout choice here follows from that: axes
placed by hand rather than as subplots, one y tick each (the top value, on the left), track
names inside each frame at its left end, and vertical gridlines only. Each is explained where it is set.
"""

import warnings

import matplotlib.dates as mdates
import matplotlib.ticker as mticker
import numpy as np
import stylia
from matplotlib.lines import Line2D

from plotting_base import MultiPanelPlot
from plots_metadata import FIG1_TECH_FRAME_MM
from plotting_colors import (REFERENCE_LINE, TIMELINE_COLORS, TIMELINE_FILL_ALPHA,
                             TIMELINE_HUES, TIMELINE_SECONDARY_LIGHTEN, hue)
from plotting_utils import LEGEND_KW

#: Width of the tracks' plot frame, in mm (user request 2026-12-06).
TIMELINE_FRAME_WIDTH_MM = 79.0
#: Room left of the frame for the y tick numbers ("200", "3k"), and right of it, in mm. The track
#: names sit inside the frames, so the left margin only holds the numbers.
_MARGIN_LEFT_MM = 5.6
_MARGIN_RIGHT_MM = 1.01

#: Gap between tracks, in mm. Not cosmetic: with the tracks touching, a track's "0" label and the
#: label at the top of the track below it are centred on the same spine and overlap. The floor is one
#: tick-label height; this is that plus some air (raised from 0.654 mm on 2026-12-06).
_TRACK_GAP_MM = 1.0
#: Room below the tracks for the shared year axis and its "Year" label, and above them, in mm.
_MARGIN_BOTTOM_MM = 7.6
_MARGIN_TOP_MM = 0.327
#: From the top of the first track's frame to the bottom of the last one's, in mm: exactly the
#: height of the plot frames of f (FIG1_TECH_FRAME_MM), so g's tracks and f's frames span the same
#: height (user rule 2026-12-05). The tracks share it equally after the fixed gaps.
TIMELINE_TRACKS_SPAN_MM = FIG1_TECH_FRAME_MM[1]

#: Figure 1 g's footprint: frame plus margins, in both directions. The script prints the measured
#: per-track height on every run.
TIMELINE_CELLS = ((_MARGIN_BOTTOM_MM + TIMELINE_TRACKS_SPAN_MM + _MARGIN_TOP_MM) / 30,
                  (_MARGIN_LEFT_MM + TIMELINE_FRAME_WIDTH_MM + _MARGIN_RIGHT_MM) / 30)

#: One year tick per year. The 45 mm community panels need ``YearLocator(2)`` because six labels
#: collide at that width; at 90 mm all of them still fit.
_YEAR_TICK_STEP = 1


#: Bins handed to ``MaxNLocator`` purely to pick a ROUND top value — 200 rather than 244, 3,000
#: rather than 3,366. Only the last of the positions it returns survives (see ``_thin_y_labels``).
_Y_TICK_BINS = 3

def _line_handle(color, label):
    """Legend handle for one track line, styled like the line actually plotted."""
    return Line2D([], [], color=color, linewidth=1.0, label=label)


#: Length of the y tick marks, in points (shorter than the house default).
YTICK_LENGTH_PT = 1.5

#: Gap between a track's left axis line and its name, which sits inside the frame, in mm.
_NAME_PAD_MM = 0.8
#: Distance from the bottom of the last track to the top of the "Year" label, in mm.
_XLABEL_DEPTH_MM = 5.0


def _compact_count(value, _pos=None):
    """Tick label for a count, with thousands as "k" (3,000 -> "3k") to keep the column narrow."""
    if abs(value) >= 1000:
        return f"{value / 1000:g}k"
    return f"{value:,.0f}"


class HubTimelinePlot(MultiPanelPlot):
    """Stacked thin tracks sharing one x axis.

    ``tracks`` is an ordered list of dicts, each with:

    ``label``   y-axis label (also the ``TIMELINE_COLORS`` key)
    ``series``  a Series (single line) or dict of ``{name: Series}`` (multiple lines), month index
    ``kind``    ``"stock"`` (cumulative) or ``"flow"`` (per-month) — recorded for the caption and
                used to pick the y tick strategy, not to transform the data
    ``no_data_before``  optional Timestamp; everything left of it is shaded as unavailable

    ``xlim`` is applied identically to every axis. ``MultiPanelPlot`` does not set ``self.ax``,
    so the ``BasePlot`` chrome helpers are unavailable here and labelling goes through
    ``stylia.label`` directly — the same way the five subclasses in ``plots_chembl_curation``
    do it.
    """

    def __init__(self, tracks, xlim, cells=TIMELINE_CELLS, name="hub_timeline"):
        # _new_figure builds an nrows x 1 grid of SUBPLOTS, and subplots are exactly what must be
        # avoided here — see _place_axes. Ask it for a 1 x 1 figure purely to get the right canvas
        # size and the bookkeeping (name, cells, fig), then throw the axis away and place the
        # tracks by hand.
        self._new_figure(1, 1, cells, name)
        self.is_available = bool(tracks)
        if not self.is_available:
            return
        for stray in list(self.fig.axes):
            stray.remove()

        self.tracks = tracks
        self.axes = self._place_axes(len(tracks))
        self.totals = {}

        for i, (ax, track) in enumerate(zip(self.axes, tracks)):
            self._track(ax, track, xlim, is_last=(i == len(tracks) - 1))

        self._thin_y_labels()
        self._place_track_names()
        self._place_xlabel()

    def _place_track_names(self, pad_mm=_NAME_PAD_MM):
        """Write every track name inside its frame, ``pad_mm`` right of the left spine, centred.

        Inside rather than as a y label: a horizontal name left of the frame needs a ~20 mm column,
        and a rotated one is longer than a ~4.5 mm track. All four series start near zero, so the
        left end of each track is empty. A white box keeps the name clear of the year gridlines.
        """
        dx = pad_mm / 25.4 * 72
        for ax in self.axes:
            ax.annotate(ax.get_ylabel(), xy=(0, 0.5), xycoords="axes fraction",
                        xytext=(dx, 0), textcoords="offset points", ha="left", va="center",
                        fontsize=stylia.FONTSIZE, zorder=5,
                        bbox={"facecolor": "white", "edgecolor": "none", "pad": 1.2})
            ax.set_ylabel("")

    def _place_xlabel(self, depth_mm=_XLABEL_DEPTH_MM):
        """Put "Year" under the bottom track at a fixed depth, centred on the frame."""
        ax = self.axes[-1]
        fig_h_mm = self.fig.get_size_inches()[1] * 25.4
        track_h = ax.get_position().height * fig_h_mm
        ax.set_xlabel("Year")
        ax.xaxis.set_label_coords(0.5, -depth_mm / track_h, transform=ax.transAxes)
        ax.xaxis.label.set(va="top")
        # Fail loudly rather than overprint: the label must start below the year numbers.
        self.fig.canvas.draw()
        renderer = self.fig.canvas.get_renderer()
        ticks_bottom = min(t.get_window_extent(renderer).y0
                           for t in ax.get_xticklabels() if t.get_text())
        if ax.xaxis.label.get_window_extent(renderer).y1 > ticks_bottom:
            raise ValueError("'Year' overlaps the year tick labels; raise _XLABEL_DEPTH_MM")

    def _place_axes(self, n):
        """Lay the tracks out by hand, with an exact gap between them and no gridspec.

        The gap between tracks has to be set exactly, and with subplots it cannot be set at all.
        ``stylia.save_figure`` calls ``plt.tight_layout()`` unconditionally, tight_layout separates
        gridspec rows by ``h_pad`` (default 1.08 font-size units, ~2.3 mm here), and it recomputes
        from the gridspec every time — so ``subplots_adjust(hspace=...)`` is silently discarded and
        there is no argument to pass through stylia's wrapper.

        ``add_axes`` creates axes with no subplotspec, which tight_layout leaves alone. That gives
        exact control of the gap, and returns the padding tight_layout was spending to the tracks.
        """
        fig_w_mm, fig_h_mm = (v * 25.4 for v in self.fig.get_size_inches())
        left, right = _MARGIN_LEFT_MM / fig_w_mm, 1 - _MARGIN_RIGHT_MM / fig_w_mm
        top = 1 - _MARGIN_TOP_MM / fig_h_mm
        bottom = top - TIMELINE_TRACKS_SPAN_MM / fig_h_mm
        gap = _TRACK_GAP_MM / fig_h_mm
        height = (top - bottom - gap * (n - 1)) / n
        # Built top-down so axes[0] is the top track, matching the order tracks are passed in.
        return [self.fig.add_axes([left, top - (i + 1) * height - i * gap,
                                   right - left, height])
                for i in range(n)]

    def _thin_y_labels(self):
        """Keep only the top tick of each track, with a compact label (3,000 -> "3k").

        One draw for the whole figure, not one per track: the locators have to be realised before
        their positions can be read back, and doing that inside the track loop meant four full
        draws and four copies of every layout warning.

        Only ticks inside the view can be labelled. ``MaxNLocator`` routinely places one above the
        data — 0/80/160/240 for a 215 maximum — so taking the raw last entry labelled a tick that
        is never drawn, which is why the top label went missing on the first attempt.
        """
        self.fig.canvas.draw()
        for ax in self.axes:
            lo, hi = ax.get_ylim()
            visible = [t for t in ax.get_yticks() if lo <= t <= hi]
            # Ticks are REMOVED, not blanked. While horizontal gridlines were drawn, the
            # intermediate ticks earned their place by carrying a rule across the track; with the
            # rules gone they would leave bare unlabelled marks on the spine. The locator still
            # runs first, so the top tick is a round number chosen by MaxNLocator rather than the
            # raw data maximum.
            # Only the top value: the zero baseline is obvious for counts, and a "0" would stack
            # on the next track's top value.
            ax.set_yticks(visible[-1:])
            ax.tick_params(axis="y", length=YTICK_LENGTH_PT)
            ax.yaxis.set_major_formatter(mticker.FuncFormatter(_compact_count))

    # -- one track ----------------------------------------------------------
    def _track(self, ax, track, xlim, is_last):
        label = track["label"]
        base = TIMELINE_COLORS[label]
        series = track["series"]
        if not isinstance(series, dict):
            series = {label: series}

        # More than one line in a track means one quantity measured two ways, so the extra series
        # take lighter weights of the SAME hue — a second hue would read as a second category and
        # break the one-hue-per-track scheme.
        #
        # The weights go by SIZE, not by the order the caller listed them, and the series are
        # drawn largest first. These curves nest (every commit author is also an issue/PR author),
        # so the small one sits inside the big one's filled area: give the big one the base hue and
        # the small one the tint and the small one vanishes into the wash. Largest therefore takes
        # the palest weight and is drawn at the back; smallest takes the full hue on top.
        order = sorted(series, key=lambda n: float(np.nanmax(series[n].values)), reverse=True)
        tint = hue(TIMELINE_HUES[label], lighten=TIMELINE_SECONDARY_LIGHTEN)
        weights = {n: (tint if i < len(order) - 1 else base) for i, n in enumerate(order)}

        for name in order:
            s = series[name]
            color = weights[name]
            x = s.index.to_pydatetime()
            y = np.asarray(s.values, dtype=float)
            ax.fill_between(x, y, color=color, alpha=TIMELINE_FILL_ALPHA, linewidth=0)
            ax.plot(x, y, color=color, linewidth=1.0)
            self.totals[name] = {"last": float(y[-1]) if len(y) else float("nan"),
                                 "sum": float(np.nansum(y)),
                                 "kind": track.get("kind", "stock")}

        # Region where the data does not exist, as opposed to being zero. Drawn UNDER the series
        # and across the full track height, with the note inside the band: an empty stretch of
        # track is otherwise indistinguishable from a stretch of no activity.
        edge = track.get("no_data_before")
        if edge is not None:
            ax.axvspan(xlim[0], edge, facecolor=REFERENCE_LINE, alpha=0.25,
                       linewidth=0, zorder=0)
            ax.text(xlim[0] + (edge - xlim[0]) / 2, 0.5, "no data retained",
                    transform=ax.get_xaxis_transform(), ha="center", va="center",
                    fontsize=stylia.FONTSIZE, color=REFERENCE_LINE, zorder=1)   # Figure 1: all text 6 pt

        ax.set_xlim(*xlim)
        ax.set_ylim(0, None)
        # The locator only picks a round top value; _thin_y_labels then keeps that one tick.
        ax.yaxis.set_major_locator(mticker.MaxNLocator(_Y_TICK_BINS, integer=True))
        ax.xaxis.set_major_locator(mdates.YearLocator(_YEAR_TICK_STEP))
        ax.xaxis.set_major_formatter(mdates.DateFormatter("%Y"))
        # Vertical rules only. The year lines are what the shared axis is for — they run down the
        # whole figure and are how a feature in one track is located against another. Horizontal
        # rules cross them every few mm in a track this short, and the resulting mesh reads as
        # texture rather than as a scale; each track's top value carries the range instead.
        ax.yaxis.grid(False)
        ax.xaxis.grid(True)
        # Tick marks as thin as the spine. At the house 0.8 pt a mark is ~7 px against a ~4 px spine
        # at 600 dpi, so the "0" tick pokes out below the bottom spine and reads as misaligned with
        # the x axis. Equal widths put the mark's centre line on the spine's.
        spine_lw = ax.spines["bottom"].get_linewidth()
        ax.tick_params(axis="both", width=spine_lw)
        if not is_last:
            # Marks AND labels go on every track but the bottom one. The gap between tracks is
            # only ~1.8 mm, so an upper track's x ticks would hang most of the way into the track
            # below and read as marks on that track's data rather than as its own axis. The year
            # gridlines already carry the registration the ticks used to provide, and one shared
            # axis at the foot of the figure is the whole premise. (Stricter than
            # StackedFieldBarPlot.show_x, which keeps its marks because its panels sit further
            # apart.)
            ax.tick_params(axis="x", bottom=False, labelbottom=False)
        # The name is positioned in _place_track_names, once every track exists.
        stylia.label(ax, xlabel="", ylabel=label)

        if len(series) > 1:
            # Legend in the caller's order, which is the order that reads as a sentence, not the
            # size order the drawing used.
            ax.legend(handles=[_line_handle(weights[n], n) for n in series],
                      loc="upper left", **LEGEND_KW)

    # -- reporting ----------------------------------------------------------
    def track_height_mm(self):
        """Measured drawing height of one track, for the legibility check the script prints."""
        self.fig.canvas.draw()
        box = self.axes[0].get_window_extent()
        return box.height / self.fig.dpi * 25.4


def save_timeline_figure(tracks, xlim, output_dir, cells=TIMELINE_CELLS):
    """Render the timeline and write ``figure_cells.json`` for ``output_dir``.

    Sole writer of its manifest, so it writes wholesale rather than merging into an existing one.
    """
    import json
    import os

    # A regression guard, not a workaround for a live problem. At 31.5 mm this figure sits close to
    # the height where matplotlib's tight_layout gives up ("cannot make Axes height small enough to
    # accommodate all Axes decorations") — with every gridline labelled it DID fail, and only
    # blanking the two intermediate labels in _thin_y_labels bought back enough room. Since
    # ``stylia.save_figure`` calls ``tight_layout()`` unconditionally, the warning is caught here
    # and reported as one plain line, so that shrinking the figure or adding a decoration says so
    # instead of scrolling a matplotlib warning past. If it ever fires: the axes stay in one
    # gridspec column and so remain aligned, and bbox_inches="tight" still crops correctly, but the
    # margins revert to matplotlib defaults rather than fitted ones.
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        plot = HubTimelinePlot(tracks, xlim=xlim, cells=cells)
        height_mm = plot.track_height_mm()
        plot.save(output_dir)
    messages = [str(w.message) for w in caught]
    # "not compatible with tight_layout" is EXPECTED and is the mechanism working: the tracks are
    # placed with add_axes precisely so tight_layout leaves them alone. Swallowed silently.
    # "cannot make Axes height small enough" is the real signal — it means the figure has been
    # shrunk or decorated past what its labels need — so only that one is surfaced.
    overconstrained = any("make Axes height small enough" in m for m in messages)

    manifest = {plot.name: list(plot.cells)}
    with open(os.path.join(output_dir, "figure_cells.json"), "w") as f:
        json.dump(manifest, f, indent=2)

    print(f"\n[{plot.name}] {len(tracks)} tracks over "
          f"{xlim[0].date()} to {xlim[1].date()}, one shared x axis")
    pad = " " * (len(plot.name) + 3)
    print(f"{pad}measured track height {height_mm:.1f} mm; one y tick per track (the top value), "
          f"vertical year gridlines only")
    if overconstrained:
        print(f"{pad}WARNING tight_layout gave up — the figure is now too short for its "
              f"decorations. Axes stay aligned and the crop is still correct, but margins are "
              f"matplotlib defaults rather than fitted. Raise the height or drop a decoration.")
    # A stock's headline number is where it ends; a flow's is its total, because the last month of
    # a rate series is just one month and says nothing about the whole.
    for name, t in plot.totals.items():
        summary = (f"reaches {t['last']:,.0f}" if t["kind"] == "stock"
                   else f"{t['sum']:,.0f} in total, last plotted month {t['last']:,.0f}")
        print(f"{'':{len(plot.name) + 3}}{name}: {summary}")
    return plot

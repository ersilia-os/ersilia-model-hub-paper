"""Plot LazyQSAR benchmark results (AUROC / AUPR vs Polaris LeaderBoard Best).

The LazyQSAR release is LAZYQSAR_VERSION in src/default.py (currently v3.9.0, polaris data source).

Reproduces, unchanged, the two-panel plot built in merge_plot_results.py of the
ersilia-ml-benchmark companion repo.

Requires data/raw/lazyqsar_benchmark/all_results.csv and
data/raw/lazyqsar_benchmark/polaris_reference.csv (Polaris leaderboard best score and official metric
per benchmark, parsed from ersilia-ml-benchmark's src/common/defaults.py at a pinned commit). Both are
staged by 00_download_data.py; no companion repo is read.

Output
------
    output/x03_lazyqsar_benchmark/Figure_SX.png
    output/x03_lazyqsar_benchmark/Figure_SX.pdf
"""

import os
import sys

import numpy as np
import pandas as pd
import stylia
from matplotlib.patches import Patch
from matplotlib.lines import Line2D

root = os.path.dirname(os.path.abspath(__file__))
sys.path.append(os.path.join(root, "..", "src"))

from default import LAZYQSAR_VERSION

repo_root = os.path.abspath(os.path.join(root, ".."))
data_csv = os.path.join(repo_root, "data", "raw", "lazyqsar_benchmark", "all_results.csv")
reference_csv = os.path.join(repo_root, "data", "raw", "lazyqsar_benchmark", "polaris_reference.csv")
output_dir = os.path.join(repo_root, "output", "x03_lazyqsar_benchmark")
os.makedirs(output_dir, exist_ok=True)

for path in (data_csv, reference_csv):
    if not os.path.exists(path):
        raise FileNotFoundError(f"{path} not found — run 00_download_data.py first.")

reference = pd.read_csv(reference_csv)
benchmarks = dict(zip(reference["benchmark"], reference["leaderboard_best"]))
metrics = dict(zip(reference["benchmark"], reference["metric"]))

df = pd.read_csv(data_csv)

MODE_LABELS = {"none": "RF (ECFP)", "fast": "LazyQSAR (fast)", "slow": "LazyQSAR (slow)"}

# --- Plot ---------------------------------------------------------------
# Two stacked panels: AUROC on top, AUPR at the bottom. A benchmark only
# gets a Polaris LeaderBoard Best reference line on the panel matching its
# official metric (roc_auc XOR pr_auc, per defaults.metrics), drawn as a
# horizontal black line spanning that benchmark's bar group. The AUPR panel
# additionally shows, per benchmark, the "expected" AUPR of a no-skill
# classifier (the positive-class prevalence, i.e. ratio_test) as a dashed
# black line.
benchmark_names = sorted(benchmarks.keys())
short_names = [b.split("/")[1].replace("-", "\n") for b in benchmark_names]
modes = ["none", "fast", "slow"]
PANELS = [
    ("auroc", "roc_auc", "AUROC", (0.5, 1.0), 0.1),
    ("aupr", "pr_auc", "AUPR", (0.1, 1.0), 0.2),
]
expected_aupr = {b: df.loc[df["benchmark"] == b, "ratio_test"].iloc[0] for b in benchmark_names}

stylia.set_format("print")
stylia.set_style("article")
colors = stylia.ArticleColors()
mode_colors = {"none": colors.silver, "fast": colors.cobalt, "slow": colors.crimson}

fig, axs = stylia.create_figure(nrows=2, ncols=1, width=1.0, height=0.6)

n_modes = len(modes)
bar_width = 0.8 / n_modes
group_half_width = 0.8 / 2
x = np.arange(len(benchmark_names))

# Capture the real Axes objects once; re-indexing through stylia's
# AxisManager (e.g. axs[0] again later) re-applies default axis styling
# and would silently wipe out labels/ticks set below.
panel_axes = [axs[panel_i] for panel_i in range(len(PANELS))]

for panel_i, (score_col, metric_name, ylabel, ylim, ytick_step) in enumerate(PANELS):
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
    if panel_i == len(PANELS) - 1:
        ax.set_xticklabels(short_names, rotation=0, ha="center")
    else:
        ax.set_xticklabels([])
    ax.set_ylim(*ylim)
    ytick_start = np.ceil(ylim[0] / ytick_step) * ytick_step
    ax.set_yticks(np.round(np.arange(ytick_start, ylim[1] + 1e-9, ytick_step), 2))
    stylia.label(ax, xlabel="", ylabel=ylabel)

legend_handles = [Patch(color=mode_colors[mode], label=MODE_LABELS[mode]) for mode in modes]
legend_handles.append(Line2D([0], [0], color=colors.black, linewidth=stylia.LINEWIDTH_THICK, label="Polaris LeaderBoard Best"))
legend_handles.append(Line2D([0], [0], color=colors.black, linewidth=stylia.LINEWIDTH_THICK, linestyle="--", label="Expected AUPR (prevalence)"))
fig.suptitle(f"LazyQSAR {LAZYQSAR_VERSION} benchmark results", y=1.06, fontsize=stylia.FONTSIZE_BIG)
fig.legend(
    handles=legend_handles,
    loc="upper center",
    bbox_to_anchor=(0.5, 1.0),
    ncol=len(legend_handles),
    frameon=False,
)

# Panel labels: same mechanism as ersilia-ml-benchmark's merge_plot_results.py
# (placeholders added before OUR OWN tight_layout() call, positions finalized
# after). stylia.save_figure() cannot be used for the final save: it always
# runs its own bare plt.tight_layout() internally (confirmed by reading
# stylia/figure/__init__.py — its `pad` argument isn't even wired to
# tight_layout), and empirically that second pass DOES reflow the figure
# enough to invalidate label positions computed beforehand (tried it: "b"
# ended up overlapping panel a). So this one figure saves via a direct
# fig.savefig() with stylia.save_figure()'s own dpi/bbox_inches settings,
# instead — everything else in this script (format/style, create_figure,
# colors, label()) still goes through stylia as usual.
# Unlike that companion script, this figure has a suptitle above the legend,
# so "a" is placed relative to panel 0's own top edge (like "b" is for panel
# 1) rather than reusing that script's fixed y=1.07 tuned for a legend-only header.
label_kwargs = dict(fontsize=stylia.FONTSIZE_BIG, fontweight="bold", ha="left", color=colors.black)
label_a = fig.text(0.0, 1.0, "a", va="bottom", **label_kwargs)
label_b = fig.text(0.0, 0.5, "b", va="bottom", **label_kwargs)
fig.tight_layout(h_pad=5.6)
fig.canvas.draw()
label_x = min(panel_axes[0].get_position().x0, panel_axes[1].get_position().x0) - 0.03
label_a.set_position((label_x, panel_axes[0].get_position().y1 + 0.03))
label_b.set_position((label_x, panel_axes[1].get_position().y1 + 0.03))

for ext in ("png", "pdf"):
    fig.savefig(
        os.path.join(output_dir, f"Figure_SX.{ext}"),
        dpi=600,
        transparent=False,
        bbox_inches="tight",
    )

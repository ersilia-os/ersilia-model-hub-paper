"""Step 04 — the pathogen circles (Figure 2): models per priority pathogen, sized by training data.

One grey circle per priority pathogen of ``config/pathogens_of_interest.csv``, each on the outside of the
cluster so its name sits next to it with a line,
holding one dot per model of ``config/model_training_sizes.csv`` (the curated model-to-pathogen mapping
with training-set sizes). Dot area is the training-set size as ``n ** AREA_EXPONENT`` on one scale for
every circle; dot colour is the model's Source Type, read from the Airtable snapshot (Ready models).
The grey enclosure's area encodes nothing. Drawing code: ``src/plots_pathogen_circles.py``.

Until 2026-12-05 this panel was drawn by step 01 (Figure 1 metadata); it is a Figure 2 panel, so it now
has its own step, next to the ChEMBL model performance (step 03). Deterministic: no random seed.

    python 04_pathogen_circles.py

Outputs (output/04_pathogen_circles/)
    png/pathogen_circles.png, pdf/pathogen_circles.pdf
    figure_cells.json
"""

import json
import os
import sys

root = os.path.dirname(os.path.abspath(__file__))
sys.path.append(os.path.join(root, "..", "src"))

from airtable_utils import load_airtable_metadata  # noqa: E402
from plots_pathogen_circles import PathogenTreemapPlot  # noqa: E402

config_dir = os.path.join(root, "..", "config")
output_dir = os.path.join(root, "..", "output", "04_pathogen_circles")
os.makedirs(output_dir, exist_ok=True)

pathogens_path = os.path.join(config_dir, "pathogens_of_interest.csv")
training_sizes_path = os.path.join(config_dir, "model_training_sizes.csv")

meta = load_airtable_metadata()
ready = meta[meta["Status"] == "Ready"]

# 75 x 75 mm. The saved page is exactly this footprint: the plot fills the figure and is not cropped.
plot = PathogenTreemapPlot(
    df=ready, pathogens_path=pathogens_path, training_sizes_path=training_sizes_path, cells=(2.5, 2.5)
)
plot.save(output_dir)
with open(os.path.join(output_dir, "figure_cells.json"), "w") as f:
    json.dump({plot.name: list(plot.cells)}, f, indent=2)
print(f"Done -> {output_dir}")

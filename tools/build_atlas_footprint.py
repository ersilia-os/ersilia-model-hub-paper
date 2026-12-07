"""Write ``config/atlas_model_footprint.csv``: how many analysis steps of the paper name each atlas model.

The footprint (steps 05, 06, 09, 10, 12 to 16 whose outputs mention the model id) raises a model's tile area in step 17
(``ATLAS_FOOTPRINT_GAIN``). It is committed so step 17 does not have to read the other steps' outputs. Re-run after
those steps change.

    python tools/build_atlas_footprint.py
"""

import os
import sys

import pandas as pd

root = os.path.dirname(os.path.abspath(__file__))
sys.path.append(os.path.join(root, "..", "src"))
sys.path.append(root)

from atlas_weight_evidence import paper_footprint  # noqa: E402
from default import ATLAS_TIERS_FILE  # noqa: E402

config_dir = os.path.join(root, "..", "config")
out_path = os.path.join(config_dir, "atlas_model_footprint.csv")


def main():
    models = sorted(pd.read_csv(os.path.join(config_dir, ATLAS_TIERS_FILE))["model_id"].unique())
    fp = paper_footprint(models).rename("steps").rename_axis("model_id").reset_index()
    fp.to_csv(out_path, index=False)
    print(f"wrote {out_path}: {len(fp)} models, {int((fp['steps'] > 0).sum())} named in at least one step")


if __name__ == "__main__":
    main()

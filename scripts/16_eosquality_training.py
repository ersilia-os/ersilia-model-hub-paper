"""Step 16 — how far does the reference library sit from each model's TRAINING data? (eosquality)

For every Figure-3 endpoint group (the pathogen-subset activity endpoints, the cytotoxicity
models and the antibiotic-resemblance score) this scores a seeded random sample of the Ersilia
reference library against the model's training sets, using the PRE-TRAINED eosquality artifacts
published in the eosquality eosvc (`data/raw/eosquality_artifacts/<eos>_<ver>_domain.zip`, staged
by 00_download_data.py via `eosquality.fetch`; nothing is fitted here).

Groups
------
One group per (model, organism) for the activity endpoints, plus one per cytotoxicity / abx
model. A published artifact holds ALL training columns of its model, so a group is a SUBSET of
the artifact's columns (matched case-insensitively). Where a model publishes a
`consensus_score` for the organism, the group uses every non-consensus column of the artifact.
The group is scored with eosquality's public `run(query, columns=<group columns>)`, which searches only
those columns' training sets and combines them at the 66th percentile (eosquality's own rule).

Scores (eosquality 0.4.0+, one value per query molecule and group)
    trn_tanimoto_pct / _raw   similarity to the 5 nearest training molecules (Morgan r2, 2048 bits)
    trn_physchem_pct / _raw   same, in standardised physicochemical-descriptor space
    trn_match                 1 if the connectivity layer of the molecule is a training molecule
    trn_scaffold              1 if its Murcko scaffold is a training scaffold (empty if acyclic)
No cutoff is applied anywhere: the summary reports quantiles of each score.

The query holds the sample SMILES only. The artifacts also carry the reference modality, whose
`run` needs the model's prediction columns: they are passed empty (NaN), which only blanks the `ref_*`
scores, never used here. trn_match / trn_scaffold are exact lookups against the union of the group's columns.

Pooled groups: `eos3f8h` and `eos3dys` (`EQ_POOLED_MODELS`) also get one `pooled_<model>` group over all their
pathogen columns, drawn as one row of the dumbbell (their pathogens share one training library).

Not covered: models with no published artifact yet, and group columns that are not in the artifact
(e.g. a renamed output column). They are listed in `16_groups_skipped.csv`, never silently dropped.

Run in the `eosquality` conda env (eosquality >= 0.4.0, + pandas, scipy):
    ~/miniconda3/envs/eosquality/bin/python 16_eosquality_training.py [--group ecoli_eos4e40]
The figure needs `stylia`, which that env lacks: redraw it in an env that has it (e.g. `gradi`):
    ~/miniconda3/envs/gradi/bin/python 16_eosquality_training.py --plot-only

Outputs (output/16_eosquality_training/)
    16_groups.csv            one row per scored group (model, version, columns used, n molecules)
    16_groups_skipped.csv    groups / columns not scored, with the reason
    16_scores_<group>.csv    per-molecule group scores for the sample
    16_columns.csv           per (model, column): training rows and inner median similarity
    16_summary.csv           group x score: n, median, q25, q75, min, max, mean
    16_inner_summary.csv, 16_density.csv   inner (training vs itself) distributions
    png/, pdf/, figure_cells.json   the panels (--plot-only), see src/plots_eosquality_training.py
"""

import argparse
import glob
import os
import sys
import time

import numpy as np
import pandas as pd

root = os.path.dirname(os.path.abspath(__file__))
sys.path.append(os.path.join(root, "..", "src"))

from default import (  # noqa: E402
    EQ_ARTIFACTS_SUBDIR,
    EQ_ARTIFACTS_VERSION,
    EQ_POOLED_MODELS,
    EQ_TRAINING_QUERY_N,
    RANDOM_SEED,
)

LOO_DIR = "training_mode/training_distance/"
CONSENSUS_COLUMN = (
    "consensus_score"  # mirrors eval_predictor_performance.CONSENSUS_COLUMN
)

config_dir = os.path.join(root, "..", "config")
artifacts_dir = os.path.join(root, "..", "data", "raw", EQ_ARTIFACTS_SUBDIR)
library_csv = os.path.join(
    root, "..", "data", "raw", "compound_lists", "reference_library_smiles.csv"
)
output_dir = os.path.join(root, "..", "output", "16_eosquality_training")
tmp_dir = os.path.join(root, "..", "tmp", "16_eosquality_training")
os.makedirs(output_dir, exist_ok=True)
os.makedirs(tmp_dir, exist_ok=True)

SCORES = [
    "trn_tanimoto_pct",
    "trn_tanimoto_raw",
    "trn_physchem_pct",
    "trn_physchem_raw",
    "trn_match",
    "trn_scaffold",
]


def artifact_paths():
    """Map model id -> (version, zip path) for the staged pre-trained artifacts."""
    out = {}
    for f in sorted(glob.glob(os.path.join(artifacts_dir, "*_domain.zip"))):
        eos, ver = os.path.basename(f).split("_")[:2]
        out[eos] = (ver, f)
    return out


def artifact_columns(path):
    """Training column names stored in an artifact zip (as lowercased -> stored name)."""
    import json
    import zipfile

    with zipfile.ZipFile(path) as z:
        cols = json.loads(z.read("training_mode/training_sets/columns.json"))
    return {c.lower(): c for c in cols}


def build_groups(artifacts):
    """Return (groups, skipped): the endpoint groups to score and the ones that cannot be.

    ``groups`` is a list of dicts {group, kind, label, model, columns, note}, with ``columns``
    the artifact's own column names; ``skipped`` a list of dicts {group, model, column, reason}.
    """
    sel = pd.read_csv(os.path.join(config_dir, "08_endpoint_selection.csv"))
    sel = sel[sel["selected"] == "Yes"]
    paths = pd.read_csv(os.path.join(config_dir, "pathogens_of_interest.csv"))
    code_of = dict(zip(paths["pathogen"], paths["code"]))
    sel = sel[sel["organism"].isin(code_of)]
    stored = {m: artifact_columns(p) for m, (_, p) in artifacts.items()}

    groups, skipped = [], []

    def add(label, kind, model, wanted, note):
        """Match wanted columns to the artifact; record what is missing."""
        if model not in stored:
            skipped.append(
                {
                    "group": label,
                    "model": model,
                    "column": "(all)",
                    "reason": "artifact not published yet",
                }
            )
            return
        cols = []
        for c in wanted:
            if c.lower() in stored[model]:
                cols.append(stored[model][c.lower()])
            else:
                skipped.append(
                    {
                        "group": label,
                        "model": model,
                        "column": c,
                        "reason": "column not in artifact (artifact has: "
                        + ", ".join(sorted(stored[model].values()))[:80]
                        + ")",
                    }
                )
        if cols:
            groups.append(
                {
                    "group": label,
                    "kind": kind,
                    "model": model,
                    "columns": cols,
                    "note": note,
                    "pathogens": [label.split("_")[0]] if kind == "bioactivity" else [],
                }
            )

    # Activity endpoints, pathogen subset (per (model, organism); consensus uses every sub-endpoint).
    for (model, organism), g in sel.groupby(["model_id", "organism"]):
        label = f"{code_of[organism]}_{model}"
        if CONSENSUS_COLUMN in set(g["column_name"]):
            subs = [
                c for c in stored.get(model, {}).values() if c != CONSENSUS_COLUMN
            ]
            add(
                label,
                "bioactivity",
                model,
                subs,
                "consensus -> all sub-endpoint training sets",
            )
        else:
            add(label, "bioactivity", model, list(g["column_name"]), "selected columns")

    # Cytotoxicity (curated columns of src/default.py CURATED_PREDICTORS) and abx_score.
    curated = {
        "cytotox_eos42ez": (
            "eos42ez",
            ["cytotoxicity_hepg2", "cytotoxicity_hskmc", "cytotoxicity_imr90"],
        ),
        "cytotox_eos3dys": ("eos3dys", ["cytotoxicity_ic50"]),
        "cytotox_eos3le9": ("eos3le9", ["ic50_hepg2_72h_5um", "ic50_hepg2_72h_10um"]),
        "abx_eos11sm": ("eos11sm", ["abx_score"]),
    }
    for label, (model, cols) in curated.items():
        add(label, label.split("_")[0], model, cols, "curated columns")
    return groups, skipped


def add_pooled_groups(groups):
    """Append one pooled group per ``EQ_POOLED_MODELS`` model: all its pathogen columns together.

    The pooled group keeps the per-pathogen groups' union of columns and lists their pathogens, so the
    dumbbell can show one row per model. The per-pathogen groups stay (summaries, other panels).
    """
    pooled = []
    for model in EQ_POOLED_MODELS:
        gs = [g for g in groups if g["model"] == model and g["kind"] == "bioactivity"]
        if len(gs) < 2:
            continue
        pooled.append(
            {
                "group": f"pooled_{model}",
                "kind": "pooled",
                "model": model,
                "columns": list(dict.fromkeys(c for g in gs for c in g["columns"])),
                "note": "all pathogen columns of a model trained on one library",
                "pathogens": [p for g in gs for p in g["pathogens"]],
            }
        )
    return groups + pooled


def sample_query():
    """Write the seeded random sample of the reference library, shared by every group."""
    path = os.path.join(tmp_dir, f"query_random{EQ_TRAINING_QUERY_N}.csv")
    if not os.path.exists(path):
        lib = pd.read_csv(library_csv)
        lib.sample(n=EQ_TRAINING_QUERY_N, random_state=RANDOM_SEED).to_csv(
            path, index=False
        )
    return path


def artifact_info(path):
    """Training sizes and inner (leave-one-out) similarities of every column of an artifact zip.

    Reads ``manifest.json`` and the ``training_distance`` files (``state.json`` maps each column to its
    table in ``loo_mean_distances.npz``; columns of one panel share a table) straight from the zip:
    eosquality has no public accessor for the leave-one-out distances. The stored values are raw
    distances (1 - mean Tanimoto to the 5 nearest OTHER training molecules), so similarity = 1 - distance.

    Returns
    -------
    tuple of dict
        ``(n_rows, inner)``: column -> training molecules, column -> inner similarities.
    """
    import io
    import json
    import zipfile

    with zipfile.ZipFile(path) as z:
        manifest = json.loads(z.read("manifest.json"))
        tables = json.loads(z.read(LOO_DIR + "state.json"))["tables"]
        with np.load(io.BytesIO(z.read(LOO_DIR + "loo_mean_distances.npz"))) as npz:
            loaded = {k: 1.0 - npz[k].astype(np.float64) for k in npz.files}
    inner = {c: loaded[t] for c, t in tables.items()}
    n_rows = {c: v["n"] for c, v in manifest["training"]["columns"].items()}
    return n_rows, inner


def group_scores(eq, query, cols):
    """Scores of the query sample for one group: eosquality's own run on the group's columns."""
    q = query[["input"]].copy()
    for c in eq.columns_:  # the reference modality wants its prediction columns; only ref_* uses them
        q[c] = np.nan
    return eq.run(q, columns=cols).scores[SCORES].reset_index(drop=True)


def inner_values(inner, cols):
    """Within-training ("inner") similarities pooled over the group's columns.

    For several columns the pooled distribution is not eosquality's per-molecule combination
    (that is only defined for query molecules).
    """
    # Columns of one panel share a training set (one array): count each set once.
    unique = {id(inner[c]): inner[c] for c in cols}
    v = np.concatenate(list(unique.values()))
    return v[np.isfinite(v)]


def summarise(label, df):
    rows = []
    for s in SCORES:
        v = pd.to_numeric(df[s], errors="coerce").dropna()
        rows.append(
            {
                "group": label,
                "score": s,
                "n": len(v),
                "median": v.median(),
                "q25": v.quantile(0.25),
                "q75": v.quantile(0.75),
                "min": v.min(),
                "max": v.max(),
                "mean": v.mean(),
            }
        )
    return rows


def inner_summary(label, inner, cols):
    v = inner_values(inner, cols)
    return {
        "group": label,
        "score": "trn_tanimoto_raw",
        "n": len(v),
        "n_columns": len(cols),
        "median": np.median(v),
        "q25": np.quantile(v, 0.25),
        "q75": np.quantile(v, 0.75),
        "min": v.min(),
        "max": v.max(),
        "mean": v.mean(),
    }


# Violin dumbbell panel is sized to a physical budget of 71 mm wide x 78 mm high (rows, cols
# in 3 cm cells); tuned so the saved PDF page measures that, see pdf_page_mm.
VIOLIN_CELLS = (1.715, 2.238)
DENSITY_GRID = np.linspace(0, 1, 401)
DENSITY_MARGIN = 3  # bandwidths beyond the extreme values, so every violin closes smoothly


def _density(source, label, values):
    """Gaussian KDE of similarities on a 0-1 grid, peak scaled to 1.

    Drawn over the FULL range of the values plus ``DENSITY_MARGIN`` bandwidths each side (clipped to the
    0-1 similarity range), so the curve tapers to zero instead of ending at a trimmed percentile.
    """
    from scipy.stats import gaussian_kde

    values = np.asarray(values, dtype=float)
    values = values[np.isfinite(values)]
    if len(values) < 10 or np.ptp(values) == 0:
        return []
    if len(values) > 20_000:  # the KDE only needs a sample of a large training set
        values = np.random.default_rng(RANDOM_SEED).choice(values, 20_000, False)
    kde = gaussian_kde(values)
    h = kde.factor * values.std(ddof=1)
    lo, hi = values.min() - DENSITY_MARGIN * h, values.max() + DENSITY_MARGIN * h
    x = DENSITY_GRID[(DENSITY_GRID >= lo) & (DENSITY_GRID <= hi)]
    d = kde(x)
    d = d / d.max()
    return [
        {"group": label, "source": source, "x": a, "density": b} for a, b in zip(x, d)
    ]


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--group", help="Only this group label (e.g. ecoli_eos4e40); default: all")
    ap.add_argument(
        "--density-only",
        action="store_true",
        help="Rebuild only 16_density.csv from the saved scores and the artifacts (no eosquality scoring)",
    )
    ap.add_argument(
        "--plot-only",
        action="store_true",
        help="Redraw the figures from the saved CSVs (needs stylia; no eosquality)",
    )
    args = ap.parse_args()

    if args.plot_only:
        from plots_eosquality_training import save_eosquality_training_figure

        save_eosquality_training_figure(
            pd.read_csv(os.path.join(output_dir, "16_summary.csv")),
            pd.read_csv(os.path.join(output_dir, "16_groups.csv")),
            pd.read_csv(os.path.join(config_dir, "pathogens_of_interest.csv")),
            output_dir,
        )
        from plots_eosquality_training import save_inner_outer_figure

        save_inner_outer_figure(
            pd.read_csv(os.path.join(output_dir, "16_summary.csv")),
            pd.read_csv(os.path.join(output_dir, "16_inner_summary.csv")),
            pd.read_csv(os.path.join(output_dir, "16_groups.csv")),
            pd.read_csv(os.path.join(config_dir, "pathogens_of_interest.csv")),
            output_dir,
        )
        # Same panel without row labels (rows only need the height of their boxes): much shorter.
        save_inner_outer_figure(
            pd.read_csv(os.path.join(output_dir, "16_summary.csv")),
            pd.read_csv(os.path.join(output_dir, "16_inner_summary.csv")),
            pd.read_csv(os.path.join(output_dir, "16_groups.csv")),
            pd.read_csv(os.path.join(config_dir, "pathogens_of_interest.csv")),
            output_dir,
            labels=False,
            cells=(2, 2),
        )
        # Dumbbell version: median dots joined by a line, IQR bands behind them.
        save_inner_outer_figure(
            pd.read_csv(os.path.join(output_dir, "16_summary.csv")),
            pd.read_csv(os.path.join(output_dir, "16_inner_summary.csv")),
            pd.read_csv(os.path.join(output_dir, "16_groups.csv")),
            pd.read_csv(os.path.join(config_dir, "pathogens_of_interest.csv")),
            output_dir,
            style="dumbbell",
            cells=(2.6, 3),
        )
        # Violin version of the dumbbell: smoothed distributions instead of IQR bands.
        save_inner_outer_figure(
            pd.read_csv(os.path.join(output_dir, "16_summary.csv")),
            pd.read_csv(os.path.join(output_dir, "16_inner_summary.csv")),
            pd.read_csv(os.path.join(output_dir, "16_groups.csv")),
            pd.read_csv(os.path.join(config_dir, "pathogens_of_interest.csv")),
            output_dir,
            style="dumbbell",
            cells=VIOLIN_CELLS,
            density=pd.read_csv(os.path.join(output_dir, "16_density.csv")),
        )
        sys.exit(0)

    if args.density_only:
        meta = pd.read_csv(os.path.join(output_dir, "16_groups.csv"))
        artifacts = artifact_paths()
        dens, cache = [], {}
        for _, m in meta.iterrows():
            if m["model"] not in cache:
                cache[m["model"]] = artifact_info(artifacts[m["model"]][1])[1]
            cols = m["columns"].split(";")
            sc = pd.read_csv(os.path.join(output_dir, f"16_scores_{m['group']}.csv"))
            dens += _density("inner", m["group"], inner_values(cache[m["model"]], cols))
            dens += _density("outer", m["group"], sc["trn_tanimoto_raw"])
        pd.DataFrame(dens).to_csv(os.path.join(output_dir, "16_density.csv"), index=False)
        print(f"density rebuilt for {len(meta)} groups")
        sys.exit(0)

    from importlib.metadata import version

    if version("eosquality") < EQ_ARTIFACTS_VERSION:
        sys.exit(
            f"eosquality {version('eosquality')} installed; the store needs >= {EQ_ARTIFACTS_VERSION}"
        )
    from eosquality import ErsiliaQuality

    artifacts = artifact_paths()
    groups, skipped = build_groups(artifacts)
    groups = add_pooled_groups(groups)
    pd.DataFrame(skipped).to_csv(
        os.path.join(output_dir, "16_groups_skipped.csv"), index=False
    )
    query = pd.read_csv(sample_query()).rename(columns={"smiles": "input"})
    if "input" not in query:
        raise SystemExit("sample query has no smiles/input column")

    meta, summ, inner_rows, dens, cols_rows = [], [], [], [], []
    for model in sorted({g["model"] for g in groups}):
        todo = [g for g in groups if g["model"] == model]
        if args.group:
            todo = [g for g in todo if g["group"] == args.group]
        if not todo:
            continue
        ver, path = artifacts[model]
        t0 = time.time()
        eq = ErsiliaQuality.load(path)
        n_rows, inner = artifact_info(path)
        for g in todo:
            label, cols = g["group"], g["columns"]
            df = group_scores(eq, query, cols)
            df.insert(0, "input", query["input"].values)
            df.to_csv(os.path.join(output_dir, f"16_scores_{label}.csv"), index=False)
            meta.append(
                {
                    "group": label,
                    "kind": g["kind"],
                    "model": model,
                    "version": ver,
                    "n_columns": len(cols),
                    "columns": ";".join(cols),
                    "note": g["note"],
                    # a pooled group is one library: its size is the largest column, not the sum
                    "n_training_rows": int(
                        (max if g["kind"] == "pooled" else sum)(n_rows[c] for c in cols)
                    ),
                    "pathogens": ";".join(g["pathogens"]),
                }
            )
            summ += summarise(label, df)
            inner_rows.append(inner_summary(label, inner, cols))
            dens += _density("inner", label, inner_values(inner, cols))
            dens += _density("outer", label, df["trn_tanimoto_raw"])
            for c in cols:
                cols_rows.append(
                    {
                        "model": model,
                        "column": c,
                        "groups": label,
                        "n_training_rows": n_rows[c],
                        "n_kept": int(np.isfinite(inner[c]).sum()),
                        "inner_median": float(np.nanmedian(inner[c])),
                    }
                )
        print(f"  [{model}_{ver}] {len(todo)} groups, {time.time() - t0:.0f}s", flush=True)

    if args.group:
        print("--group given: summaries not rewritten (they need every group).")
        sys.exit(0)
    for name, rows in {
        "16_inner_summary": inner_rows,
        "16_density": dens,
        "16_groups": meta,
        "16_summary": summ,
        "16_columns": cols_rows,
    }.items():
        pd.DataFrame(rows).to_csv(os.path.join(output_dir, f"{name}.csv"), index=False)
    print(f"\n{len(meta)} groups scored, {len(skipped)} skipped rows -> {output_dir}")

"""Step 16 — how far does the reference library sit from each model's TRAINING data? (eosquality)

For every Figure-3 endpoint group (the pathogen-subset activity endpoints, the cytotoxicity
models and the antibiotic-resemblance score) this fits `eosquality` on the model's own training
sets (`fit -t`, training-only: no reference predictions are needed) and scores a seeded random
sample of the Ersilia reference library against them (`run`).

Groups
------
One group per (model, organism) for the activity endpoints, plus one per cytotoxicity / abx
model. Where a model publishes a `consensus_score` for the organism, the consensus has no
training set of its own: the group uses the training sets of ALL its sub-endpoints (one file
each), and eosquality itself summarises across them (it keeps at most 10 representative
columns and combines the per-column values at the 66th percentile — see eosquality
docs/concepts.md, "Training distance"). No aggregation rule is added here. Where there is no
consensus, the group uses the selected endpoint columns only.

Scores (eosquality 0.2.1+, whole-model, one value per query molecule)
    trn_tanimoto_pct / _raw   similarity to the 5 nearest training molecules (Morgan r2, 2048 bits)
    trn_physchem_pct / _raw   same, in standardised physicochemical-descriptor space
    trn_match                 1 if the connectivity layer of the molecule is a training molecule
    trn_scaffold              1 if its Murcko scaffold is a training scaffold (empty if acyclic)
No cutoff is applied anywhere: the summary reports quantiles of each score.

Not covered (no training file): confidential / unreleased / not-a-fitted-model endpoints, e.g.
eos2l0q, eos4rta, eos4zfy, eos9ivc, eos3le9, eos7kpb pf_*/mtb_norm, eos5nqn hts_activity. They are
listed in `16_groups_skipped.csv`, not silently dropped.

Run in an env that has `eosquality` >= 0.2.1 (+ pandas), e.g. the `eosquality` conda env:
    ~/miniconda3/envs/eosquality/bin/python 16_eosquality_training.py [--group ecoli_eos5eya] [--force]
The figure needs `stylia`, which that env lacks: redraw it in an env that has it (e.g. `gradi`):
    ~/miniconda3/envs/gradi/bin/python 16_eosquality_training.py --plot-only

Outputs (output/16_eosquality_training/)
    16_groups.csv            one row per fitted group (model, version, columns given, n molecules)
    16_groups_skipped.csv    groups / endpoints without usable training data, with the reason
    16_scores_<group>.csv    per-molecule scores for the sample
    16_summary.csv           group x score: n, median, q25, q75, min, max, mean
    png/, pdf/, figure_cells.json   the panel (--plot-only), see src/plots_eosquality_training.py
Intermediate (tmp/, not versioned): symlinked training folders and the fitted artifacts.
"""

import argparse
import os
import subprocess
import sys
import time

import numpy as np
import pandas as pd

root = os.path.dirname(os.path.abspath(__file__))
sys.path.append(os.path.join(root, "..", "src"))

from default import (  # noqa: E402
    ANNOTATION_PREDS_SUBDIR,
    EQ_TRAINING_QUERY_N,
    RANDOM_SEED,
    TRAINING_DATA_SUBDIR,
)

CONSENSUS_COLUMN = (
    "consensus_score"  # mirrors eval_predictor_performance.CONSENSUS_COLUMN
)

config_dir = os.path.join(root, "..", "config")
training_dir = os.path.join(root, "..", "data", "raw", TRAINING_DATA_SUBDIR)
preds_dir = os.path.join(root, "..", "data", "processed", ANNOTATION_PREDS_SUBDIR)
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
EOSQUALITY = os.path.join(os.path.dirname(sys.executable), "eosquality")


def model_versions():
    """Map model id -> version string (e.g. 'v4') from the staged annotation prediction files."""
    out = {}
    for f in os.listdir(preds_dir):
        if f.endswith(".csv") and "_v" in f:
            eos, ver = f[:-4].split("_", 1)
            out[eos] = ver
    return out


def build_groups():
    """Return (groups, skipped): the endpoint groups to fit and the ones that cannot be.

    ``groups`` is a list of dicts {group, kind, label, model, columns}; ``skipped`` a list of
    dicts {group, model, column, reason}.
    """
    cov = pd.read_csv(os.path.join(training_dir, "_coverage.csv"))
    sel = pd.read_csv(os.path.join(config_dir, "08_endpoint_selection.csv"))
    sel = sel[sel["selected"] == "Yes"]
    paths = pd.read_csv(os.path.join(config_dir, "pathogens_of_interest.csv"))
    code_of = dict(zip(paths["pathogen"], paths["code"]))
    sel = sel[sel["organism"].isin(code_of)]

    def has_file(model, col):
        m = cov[(cov["eos_id"] == model) & (cov["endpoint"] == col)]
        return len(m) > 0 and m.iloc[0]["has_file"] == "yes"

    def reason(model, col):
        m = cov[(cov["eos_id"] == model) & (cov["endpoint"] == col)]
        return "not in coverage table" if m.empty else str(m.iloc[0]["coverage_status"])

    groups, skipped = [], []

    # Activity endpoints, pathogen subset (per (model, organism); consensus collapses sub-endpoints).
    for (model, organism), g in sel.groupby(["model_id", "organism"]):
        label = f"{code_of[organism]}_{model}"
        if CONSENSUS_COLUMN in set(g["column_name"]):
            subs = cov[
                (cov["eos_id"] == model)
                & (cov["endpoint"] != CONSENSUS_COLUMN)
                & (cov["has_file"] == "yes")
            ]["endpoint"].tolist()
            cols = subs
            note = "consensus -> all sub-endpoint training sets"
        else:
            cols = [c for c in g["column_name"] if has_file(model, c)]
            for c in g["column_name"]:
                if not has_file(model, c):
                    skipped.append(
                        {
                            "group": label,
                            "model": model,
                            "column": c,
                            "reason": reason(model, c),
                        }
                    )
            note = "selected columns"
        if cols:
            groups.append(
                {
                    "group": label,
                    "kind": "bioactivity",
                    "model": model,
                    "columns": cols,
                    "note": note,
                }
            )
        else:
            skipped.append(
                {
                    "group": label,
                    "model": model,
                    "column": "(all)",
                    "reason": "no training file",
                }
            )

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
        ok = [c for c in cols if has_file(model, c)]
        for c in cols:
            if not has_file(model, c):
                skipped.append(
                    {
                        "group": label,
                        "model": model,
                        "column": c,
                        "reason": reason(model, c),
                    }
                )
        if ok:
            groups.append(
                {
                    "group": label,
                    "kind": label.split("_")[0],
                    "model": model,
                    "columns": ok,
                    "note": "curated columns",
                }
            )
    return groups, skipped


def sample_query():
    """Write the seeded random sample of the reference library, shared by every group."""
    path = os.path.join(tmp_dir, f"query_random{EQ_TRAINING_QUERY_N}.csv")
    if not os.path.exists(path):
        lib = pd.read_csv(library_csv)
        lib.sample(n=EQ_TRAINING_QUERY_N, random_state=RANDOM_SEED).to_csv(
            path, index=False
        )
    return path


def sh(cmd):
    """Run a command, return (returncode, tail of combined output)."""
    r = subprocess.run(cmd, capture_output=True, text=True)
    return r.returncode, (r.stdout + r.stderr)[-1500:]


def run_group(g, versions, query, force):
    """Fit on the group's training sets and score the sample; returns the scores path."""
    model, ver, label = g["model"], versions.get(g["model"], "v1"), g["group"]
    gdir = os.path.join(tmp_dir, label)
    tdir = os.path.join(gdir, f"training_{model}_{ver}")
    adir = os.path.join(gdir, f"artifacts_{model}_{ver}")
    scores = os.path.join(output_dir, f"16_scores_{label}.csv")
    if os.path.exists(scores) and not force:
        print(f"  [{label}] scores exist, skipping (use --force)")
        return scores
    os.makedirs(tdir, exist_ok=True)
    for col in g["columns"]:
        link = os.path.join(tdir, f"{col}.csv")
        if not os.path.lexists(link):
            os.symlink(
                os.path.abspath(os.path.join(training_dir, model, f"{col}.csv")), link
            )
    t0 = time.time()
    rc, out = sh([EOSQUALITY, "fit", "-t", tdir, "-a", adir])
    if rc:
        print(f"  [{label}] FIT FAILED:\n{out}")
        return None
    rc, out = sh(
        [
            EOSQUALITY,
            "run",
            "-i",
            query,
            "-a",
            adir,
            "-o",
            os.path.join(gdir, f"quality_{model}_{ver}.csv"),
        ]
    )
    if rc:
        print(f"  [{label}] RUN FAILED:\n{out}")
        return None
    os.replace(os.path.join(gdir, f"quality_{model}_{ver}.csv"), scores)
    print(
        f"  [{label}] {model}_{ver} {len(g['columns'])} columns, {time.time() - t0:.0f}s"
    )
    return scores


def per_column(models, versions, query, groups_csv):
    """Deconvolute multi-output models: fit and score each training column on its own.

    Writes 16_columns.csv with, per (model, column): training rows, rows kept after eosquality's
    cleaning, the within-training ("inner") median similarity (leave-one-out) and the median
    ``trn_tanimoto_raw`` of the reference sample against that column alone ("outer").
    """
    meta = pd.read_csv(groups_csv)
    rows = []
    for model in models:
        ver = versions.get(model, "v1")
        sub = meta[meta["model"] == model]
        used_by = {}
        for _, r in sub.iterrows():
            for c in str(r["columns"]).split(";"):
                used_by.setdefault(c, []).append(r["group"])
        for col, grps in used_by.items():
            gdir = os.path.join(tmp_dir, "percol", f"{model}_{col}")
            tdir = os.path.join(gdir, f"training_{model}_{ver}")
            adir = os.path.join(gdir, f"artifacts_{model}_{ver}")
            # eosquality parses the model id and version from the output file name
            qual = os.path.join(gdir, f"quality_{model}_{ver}.csv")
            os.makedirs(tdir, exist_ok=True)
            link = os.path.join(tdir, f"{col}.csv")
            if not os.path.lexists(link):
                os.symlink(
                    os.path.abspath(os.path.join(training_dir, model, f"{col}.csv")),
                    link,
                )
            if not os.path.exists(qual):
                rc = 0
                if not os.path.isdir(os.path.join(adir, "training_mode")):
                    rc, out = sh([EOSQUALITY, "fit", "-t", tdir, "-a", adir])
                if not rc:
                    rc, out = sh(
                        [EOSQUALITY, "run", "-i", query, "-a", adir, "-o", qual]
                    )
                if rc:
                    print(f"  [{model} {col}] FAILED:\n{out}")
                    continue
            z = np.load(
                os.path.join(
                    adir, "training_mode", "training_distance", "loo_mean_distances.npz"
                )
            )
            inner = 1.0 - np.concatenate([z[k] for k in z.files])
            inner = inner[np.isfinite(inner)]
            outer = pd.to_numeric(
                pd.read_csv(qual)["trn_tanimoto_raw"], errors="coerce"
            )
            n_rows = pd.read_csv(os.path.join(training_dir, "_manifest.csv"))
            n_rows = n_rows[(n_rows["eos_id"] == model) & (n_rows["endpoint"] == col)]
            rows.append(
                {
                    "model": model,
                    "column": col,
                    "groups": ";".join(grps),
                    "n_training_rows": int(n_rows["n_rows"].iloc[0]),
                    "n_kept": len(inner),
                    "inner_median": float(np.median(inner)),
                    "outer_median": float(outer.median()),
                }
            )
            print(
                f"  [{model} {col}] n={len(inner)} inner={np.median(inner):.3f}",
                flush=True,
            )
    pd.DataFrame(rows).to_csv(os.path.join(output_dir, "16_columns.csv"), index=False)


def summarise(label, scores_path):
    df = pd.read_csv(scores_path)
    rows = []
    for s in SCORES:
        if s not in df:
            continue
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


DENSITY_GRID = np.linspace(0, 1, 101)


def _density(source, label, values):
    """Gaussian KDE of similarities on a 0-1 grid within the 1st-99th percentile, peak scaled to 1."""
    from scipy.stats import gaussian_kde

    values = np.asarray(values, dtype=float)
    values = values[np.isfinite(values)]
    if len(values) < 10 or np.ptp(values) == 0:
        return []
    if len(values) > 20_000:  # the KDE only needs a sample of a large training set
        values = np.random.default_rng(RANDOM_SEED).choice(values, 20_000, False)
    # Tails beyond the 1st-99th percentile are trimmed (they only stretch the violin).
    lo, hi = np.quantile(values, [0.01, 0.99])
    x = DENSITY_GRID[(DENSITY_GRID >= lo) & (DENSITY_GRID <= hi)]
    d = gaussian_kde(values)(x)
    d = d / d.max()
    return [
        {"group": label, "source": source, "x": a, "density": b} for a, b in zip(x, d)
    ]


def inner_values(label, model, ver):
    """Within-training similarities (see ``inner_summary``), or None if the artifacts are gone."""
    f = os.path.join(
        tmp_dir,
        label,
        f"artifacts_{model}_{ver}",
        "training_mode",
        "training_distance",
        "loo_mean_distances.npz",
    )
    if not os.path.exists(f):
        return None
    z = np.load(f)
    return 1.0 - np.concatenate([z[k] for k in z.files])


def inner_summary(label, model, ver):
    """Within-training ("inner") Tanimoto similarity, from the fitted artifacts.

    eosquality stores, per fitted column, each training molecule's leave-one-out raw distance
    (1 - mean Tanimoto to its k nearest OTHER training molecules). Similarity = 1 - distance. The
    columns eosquality kept are pooled (exact for one-column groups; for several columns it is
    the pooled distribution, not eosquality's per-molecule 66th-percentile rule, which is only
    defined for query molecules).
    """
    f = os.path.join(
        tmp_dir,
        label,
        f"artifacts_{model}_{ver}",
        "training_mode",
        "training_distance",
        "loo_mean_distances.npz",
    )
    if not os.path.exists(f):
        return None
    z = np.load(f)
    v = 1.0 - np.concatenate([z[k] for k in z.files])
    v = v[np.isfinite(v)]
    return {
        "group": label,
        "score": "trn_tanimoto_raw",
        "n": len(v),
        "n_columns": len(z.files),
        "median": np.median(v),
        "q25": np.quantile(v, 0.25),
        "q75": np.quantile(v, 0.75),
        "min": v.min(),
        "max": v.max(),
        "mean": v.mean(),
    }


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument(
        "--group", help="Only this group label (e.g. ecoli_eos5eya); default: all"
    )
    ap.add_argument(
        "--force", action="store_true", help="Refit and rescore existing groups"
    )
    ap.add_argument(
        "--plot-only",
        action="store_true",
        help="Redraw the figure from 16_summary.csv (needs stylia; no eosquality)",
    )
    ap.add_argument(
        "--per-column",
        help="Comma-separated model ids to deconvolute into one fit per training column",
    )
    args = ap.parse_args()

    if args.per_column:
        per_column(
            args.per_column.split(","),
            model_versions(),
            sample_query(),
            os.path.join(output_dir, "16_groups.csv"),
        )
        sys.exit(0)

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
            cells=(2.6, 3),
            density=pd.read_csv(os.path.join(output_dir, "16_density.csv")),
        )
        sys.exit(0)

    versions = model_versions()
    groups, skipped = build_groups()
    pd.DataFrame(skipped).to_csv(
        os.path.join(output_dir, "16_groups_skipped.csv"), index=False
    )
    query = sample_query()
    n_train = pd.read_csv(os.path.join(training_dir, "_manifest.csv")).set_index(
        ["eos_id", "endpoint"]
    )["n_rows"]

    done = []
    for g in groups:
        if args.group and g["group"] != args.group:
            continue
        p = run_group(g, versions, query, args.force)
        if p:
            done.append((g, p))

    # (Re)build the group table and summary from every scores file present, not just this run's.
    meta, summ = [], []
    for g in groups:
        p = os.path.join(output_dir, f"16_scores_{g['group']}.csv")
        if os.path.exists(p):
            meta.append(
                {
                    "group": g["group"],
                    "kind": g["kind"],
                    "model": g["model"],
                    "version": versions.get(g["model"], "v1"),
                    "n_columns": len(g["columns"]),
                    "columns": ";".join(g["columns"]),
                    "note": g["note"],
                    "n_training_rows": int(
                        sum(n_train.get((g["model"], c), 0) for c in g["columns"])
                    ),
                }
            )
            summ += summarise(g["group"], p)
    inner = [
        r
        for r in (inner_summary(m["group"], m["model"], m["version"]) for m in meta)
        if r
    ]
    pd.DataFrame(inner).to_csv(
        os.path.join(output_dir, "16_inner_summary.csv"), index=False
    )
    dens = []
    for m in meta:
        v = inner_values(m["group"], m["model"], m["version"])
        if v is not None:
            dens += _density("inner", m["group"], v)
        sc = pd.read_csv(os.path.join(output_dir, f"16_scores_{m['group']}.csv"))
        dens += _density(
            "outer", m["group"], pd.to_numeric(sc["trn_tanimoto_raw"], errors="coerce")
        )
    pd.DataFrame(dens).to_csv(os.path.join(output_dir, "16_density.csv"), index=False)
    pd.DataFrame(meta).to_csv(os.path.join(output_dir, "16_groups.csv"), index=False)
    pd.DataFrame(summ).to_csv(os.path.join(output_dir, "16_summary.csv"), index=False)
    print(f"\n{len(meta)} groups scored, {len(skipped)} skipped rows -> {output_dir}")

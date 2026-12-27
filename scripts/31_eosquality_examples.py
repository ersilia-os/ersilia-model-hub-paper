"""Step 31: Extended Data Fig. 5, similarity of compound libraries to model training sets.

The figure is made in the eosquality repository (https://github.com/ersilia-os/eosquality), by
``scripts/figures/score_distributions.py`` (figure ``training``, added in eosquality commit c529de4). This step
does not compute anything: it runs that script from a local clone of eosquality and copies the
figure into this repo's output folder.

What the figure shows: four models (eos4e40, eos3804, eos42ez, eos7m30) scored with eosquality on
1,000 molecules from each of five query sets (reference library sample, drugs, natural products,
synthetic, inert). a: Tanimoto similarity to the training set, raw and percentile; b: physchem
similarity, raw and percentile. The scores are eosquality's example run (``scripts/run_all_scores.sh``
there), stored in eosquality's public eosvc storage; nothing is downloaded by this repo.

Requirements
------------
    A clone of eosquality, by default next to this repo (``../eosquality``); set
    ``EOSQUALITY_REPO`` to use another path.
    Its example scores (about 40 MB), fetched once from inside that clone:
        eosvc download --path data/examples/scores
    stylia and pandas in the running environment (the ``paper`` env has both).

Usage
-----
    python scripts/31_eosquality_examples.py

Outputs (output/31_eosquality_examples/)
    png/SupFigEosquality.png, pdf/SupFigEosquality.pdf
    source.json   the eosquality commit and command the figure was made with
"""

import json
import os
import shutil
import subprocess
import sys
import tempfile

root = os.path.dirname(os.path.abspath(__file__))
repo = os.path.abspath(os.path.join(root, ".."))
eosquality_repo = os.path.abspath(
    os.environ.get("EOSQUALITY_REPO", os.path.join(repo, "..", "eosquality"))
)
figure_script = os.path.join(
    eosquality_repo, "scripts", "figures", "score_distributions.py"
)
scores_dir = os.path.join(eosquality_repo, "data", "examples", "scores")
output_dir = os.path.join(repo, "output", "31_eosquality_examples")

FIGURE = "training"  # the figure name in score_distributions.py
NAME = "SupFigEosquality"  # the file name in the manuscript's figures folder


def _git_commit(path):
    """Commit of the eosquality clone, with ``-dirty`` when it has local changes."""
    try:
        commit = subprocess.check_output(
            ["git", "-C", path, "rev-parse", "HEAD"], text=True
        ).strip()
        dirty = subprocess.check_output(
            ["git", "-C", path, "status", "--porcelain"], text=True
        ).strip()
    except (OSError, subprocess.CalledProcessError):
        return "unknown"
    return commit + ("-dirty" if dirty else "")


def main():
    """Render the figure with eosquality's script and copy it to the output folder."""
    if not os.path.isfile(figure_script):
        sys.exit(
            f"eosquality figure script not found: {figure_script}\n"
            "Clone https://github.com/ersilia-os/eosquality next to this repo, "
            "or set EOSQUALITY_REPO."
        )
    has_scores = os.path.isdir(scores_dir) and any(
        f.startswith("scores_") for f in os.listdir(scores_dir)
    )
    if not has_scores:
        sys.exit(
            f"No example scores in {scores_dir}\n"
            f"Fetch them from inside the eosquality clone: "
            f"cd {eosquality_repo} && eosvc download --path data/examples/scores"
        )
    with tempfile.TemporaryDirectory() as tmp:
        command = [
            sys.executable,
            figure_script,
            "--scores-dir",
            scores_dir,
            "--out-dir",
            tmp,
            "--formats",
            "png",
            "pdf",
        ]
        # The script imports its sibling _common.py, so it runs from its own folder.
        subprocess.run(command, check=True, cwd=os.path.dirname(figure_script))
        for ext in ("png", "pdf"):
            source = os.path.join(tmp, f"{FIGURE}.{ext}")
            if not os.path.isfile(source):
                sys.exit(
                    f"{FIGURE}.{ext} was not written: this eosquality version has no "
                    f"'{FIGURE}' figure (it was added in eosquality commit c529de4)."
                )
            os.makedirs(os.path.join(output_dir, ext), exist_ok=True)
            shutil.copyfile(source, os.path.join(output_dir, ext, f"{NAME}.{ext}"))
    source = {
        "eosquality_repo": "https://github.com/ersilia-os/eosquality",
        "eosquality_commit": _git_commit(eosquality_repo),
        "script": "scripts/figures/score_distributions.py",
        "figure": FIGURE,
        "scores": "data/examples/scores (eosquality eosvc)",
    }
    with open(os.path.join(output_dir, "source.json"), "w") as f:
        json.dump(source, f, indent=2)
        f.write("\n")
    print(f"Wrote {NAME}.png and {NAME}.pdf to {output_dir}")


if __name__ == "__main__":
    main()

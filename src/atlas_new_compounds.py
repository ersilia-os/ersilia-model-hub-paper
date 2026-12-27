"""Endpoints atlas for new compounds: run the atlas models locally with Ersilia and score the outputs.

Steps 18 to 22 draw terrain maps for reference-library compounds, whose values come from Isaura. A new
compound has no stored predictions, so step 23 runs every model behind the atlas on this machine (the images
fetched by step 23) and places each output in the reference-library distribution, the same way step 21 does
for library compounds. This module holds the pieces of step 23:

- which models the atlas needs (``required_models``) and whether they are installed (``is_installed``);
- which release an installed image is (``installed_release``), and DockerHub's latest (``hub_release``);
- running one model on chunks of SMILES under one serve (``run_model``: ``ersilia serve`` / ``run`` per chunk /
  ``close``, never delete), and reading the stored outputs (``read_output``, ``load_predictions``);
- the Chemical space values of new compounds (``chem_space_live``).

Column and tile percentiles are computed by ``eval_atlas_molecules.tile_percentiles_from_values``.
"""

import json
import os
import re
import subprocess
import time
import urllib.error
import urllib.request

import numpy as np
import pandas as pd

from atlas_som import rank_closeness, standard_frame_params
from default import ATLAS_CHEM_MODELS, ATLAS_CHEM_PROVINCES
from eval_projection import load_chem_blocks

EOS_DEST = os.path.expanduser(os.environ.get("EOS_DEST", "~/eos/dest"))
RELEASE_RE = re.compile(r"v\d+\.\d+\.\d+")
DATE_TAG_RE = re.compile(r"\d{4}-\d{2}-\d{2}")


def _get_json(url: str, max_wait: int = 600) -> dict:
    """GET a JSON page, waiting out DockerHub's rate limit (HTTP 429) instead of failing.

    DockerHub allows about 180 tag requests per window per IP. On a 429 this sleeps until the
    reset time DockerHub gives (``x-ratelimit-reset``), up to ``max_wait`` seconds in total, and
    says so on screen.

    Raises
    ------
    OSError
        On any other HTTP or network error, or when the rate limit outlasts ``max_wait``.
    """
    waited = 0
    while True:
        try:
            with urllib.request.urlopen(url, timeout=30) as fh:
                return json.load(fh)
        except urllib.error.HTTPError as e:
            if e.code != 429 or waited >= max_wait:
                raise
            reset = e.headers.get("x-ratelimit-reset")
            pause = (
                int(reset) - int(time.time()) + 2 if reset and reset.isdigit() else 30
            )
            pause = min(max(pause, 5), max_wait - waited)
            print(f"    DockerHub rate limit reached; waiting {pause} s", flush=True)
            time.sleep(pause)
            waited += pause


def hub_tags(model_id: str) -> list[dict]:
    """Every tag of ``ersiliaos/<model_id>`` on DockerHub (name, digest, push time, ...).

    Raises
    ------
    OSError
        If DockerHub cannot be reached.
    """
    url = f"https://hub.docker.com/v2/repositories/ersiliaos/{model_id}/tags?page_size=100"
    tags = []
    while url:
        page = _get_json(url)
        tags += page.get("results", [])
        url = page.get("next")
    return tags


def _release_of_digest(tags: list[dict], digest: str | None) -> str:
    """Highest vX.Y.Z tag sharing ``digest``; empty if none."""
    versions = [
        t["name"]
        for t in tags
        if digest and t.get("digest") == digest and RELEASE_RE.fullmatch(t["name"])
    ]
    versions.sort(key=lambda v: tuple(int(x) for x in v[1:].split(".")))
    return versions[-1] if versions else ""


def hub_release(model_id: str, tags: list[dict] | None = None) -> tuple[str, str]:
    """Return the release DockerHub's ``latest`` tag points to.

    Same logic as step 23's fetch script (``hub_release`` in its shell code).

    Parameters
    ----------
    model_id : str
        Ersilia model identifier.
    tags : list of dict, optional
        Tags already read with :func:`hub_tags` (saves a request).

    Returns
    -------
    tuple of str
        ``(release, digest)``. ``release`` is empty when no vX.Y.Z tag shares ``latest``'s
        digest.

    Raises
    ------
    OSError
        If DockerHub cannot be reached.
    """
    tags = hub_tags(model_id) if tags is None else tags
    digest = next((t.get("digest") for t in tags if t["name"] == "latest"), None)
    return _release_of_digest(tags, digest), (digest or "")


def is_installed(model_id: str) -> bool:
    """Model folder in ``~/eos/dest`` and image ``ersiliaos/<id>:latest`` both present (as step 23)."""
    if not os.path.isdir(os.path.join(EOS_DEST, model_id)):
        return False
    res = subprocess.run(
        ["docker", "image", "inspect", f"ersiliaos/{model_id}:latest"],
        check=False,
        capture_output=True,
    )
    return res.returncode == 0


def installed_release(model_id: str, tags: list[dict]) -> tuple[str, str]:
    """Best-effort release of the installed image, from its build date.

    The local image keeps no record of its release: the model card's ``Release`` is empty for some
    models, and the local digest is the image id, not a DockerHub manifest digest. But every DockerHub
    push also writes a ``YYYY-MM-DD`` tag (the build date) that shares the digest of the release tag. So
    the release is the vX.Y.Z tag sharing the digest of the date tag that equals the image's ``Created``
    date (UTC). If there is no such date tag, the release tag pushed first at or after the build, within
    two days, is taken. If the image is older than every tag (the model was rebuilt since), only the major is
    known, and only when all of DockerHub's releases share it.

    Parameters
    ----------
    model_id : str
        Ersilia model identifier.
    tags : list of dict
        DockerHub tags of the model (:func:`hub_tags`).

    Returns
    -------
    tuple of str
        ``(release, how)``: ``how`` is ``date_tag``, ``push_time``, ``older_build`` (the image is older than
        every DockerHub tag and only the major is known, e.g. ``v1``) or ``unknown`` (release empty).
    """
    res = subprocess.run(
        [
            "docker",
            "image",
            "inspect",
            f"ersiliaos/{model_id}:latest",
            "--format",
            "{{.Created}}",
        ],
        check=False,
        capture_output=True,
        text=True,
    )
    if res.returncode != 0:
        return "", "unknown"
    created = pd.Timestamp(res.stdout.strip()).tz_convert("UTC")
    day = created.strftime("%Y-%m-%d")
    for t in tags:
        if t["name"] == day:
            release = _release_of_digest(tags, t.get("digest"))
            if release:
                return release, "date_tag"
    pushed = []
    for t in tags:
        if RELEASE_RE.fullmatch(t["name"]) and t.get("tag_last_pushed"):
            when = pd.Timestamp(t["tag_last_pushed"]).tz_convert("UTC")
            if created <= when <= created + pd.Timedelta(days=2):
                pushed.append((when, t["name"]))
    if pushed:
        return min(pushed)[1], "push_time"
    # The image predates every tag on DockerHub (the model was rebuilt and re-pushed since, overwriting the
    # tags of the old build). If every release on DockerHub has the same major version, that is the major.
    majors = {t["name"].split(".")[0] for t in tags if RELEASE_RE.fullmatch(t["name"])}
    if len(majors) == 1:
        return majors.pop(), "older_build"
    return "", "unknown"


def required_models(members: pd.DataFrame) -> list[str]:
    """Models behind the atlas: those of the tile columns of step 20, then the Chemical space models.

    Parameters
    ----------
    members : pandas.DataFrame
        Step 20's ``20_tile_members.csv`` (``endpoint`` as ``model:column``).

    Returns
    -------
    list of str
        Model ids, sorted, tile models first.
    """
    tile_models = sorted(set(members["endpoint"].str.split(":").str[0]))
    chem = [m for m in ATLAS_CHEM_MODELS if m not in tile_models]
    return tile_models + chem


def run_model(
    model_id: str,
    chunks: list[tuple[str, str]],
    log,
    on_chunk,
    session: str | None = None,
    serve_lock=None,
) -> list[str]:
    """Serve one installed model once, run it on every chunk of SMILES, then close it; never delete it.

    Serving is the slow part (a container start), so all the chunks of a run share one serve. Each chunk is
    one ``ersilia run`` call: a failure loses only that chunk, and the chunks already done are kept.

    Parameters
    ----------
    model_id : str
        Ersilia model identifier (must be installed).
    chunks : list of tuple of str
        ``(input_csv, output_csv)`` per chunk: a single-column CSV of SMILES, and where ``ersilia run``
        writes (``key``, ``input``, one column per output).
    log : callable
        Takes one line of text (progress messages).
    on_chunk : callable
        Called as ``on_chunk(i, output_csv)`` after chunk ``i`` ran; returns an error text, or an empty
        string when the chunk was accepted (checked and stored).
    session : str, optional
        Ersilia session name (``ERSILIA_SESSION``, Ersilia >= 0.1.63). Each named session holds its own
        served model, so workers with different sessions serve and run models at the same time. Without
        it, the terminal's session is used (one model at a time).
    serve_lock : threading.Lock, optional
        Held during ``ersilia serve`` only, so two workers never start a model at the same moment (they
        could pick the same free port); runs still overlap.

    Returns
    -------
    list of str
        One error text per failed chunk, or a single serve error; empty when every chunk succeeded.
    """

    env = {**os.environ, "ERSILIA_SESSION": session} if session else None

    def call(cmd):
        res = subprocess.run(cmd, check=False, capture_output=True, text=True, env=env)
        if res.returncode == 0:
            return ""
        tail = (res.stderr or res.stdout).strip().splitlines()[-3:]
        return f"exit {res.returncode}: {' | '.join(tail)}"

    errors = []
    try:
        log(f"    ersilia serve {model_id}")
        if serve_lock is None:
            error = call(["ersilia", "serve", model_id])
        else:
            with serve_lock:
                error = call(["ersilia", "serve", model_id])
        if error:
            return [f"serve failed ({error})"]
        for i, (input_csv, output_csv) in enumerate(chunks):
            log(f"    ersilia run {model_id}, chunk {i + 1}/{len(chunks)}")
            error = call(["ersilia", "run", "-i", input_csv, "-o", output_csv])
            if not error and (
                not os.path.exists(output_csv) or os.path.getsize(output_csv) == 0
            ):
                error = "run wrote no output"
            if not error:
                error = on_chunk(i, output_csv)
            if error:
                log(f"    chunk {i + 1} FAILED: {error}")
                errors.append(f"chunk {i + 1}: {error}")
        return errors
    finally:
        subprocess.run(["ersilia", "close"], check=False, capture_output=True, env=env)


def read_output(path: str, smiles: list[str]) -> pd.DataFrame:
    """Read one ``ersilia run`` output and check it row by row against the input SMILES.

    Values are kept as text, exactly as written (converted to numbers only by :func:`load_predictions`).

    Parameters
    ----------
    path : str
        Output CSV (``key``, ``input``, outputs).
    smiles : list of str
        Input SMILES, in input order.

    Returns
    -------
    pandas.DataFrame
        One row per input compound, in input order: ``input`` and the output columns.

    Raises
    ------
    ValueError
        If the output does not have one row per input SMILES in the same order.
    """
    df = pd.read_csv(path, dtype=str, keep_default_na=False)
    if len(df) != len(smiles):
        raise ValueError(f"{path}: {len(df)} rows for {len(smiles)} input SMILES")
    if "input" not in df.columns or list(df["input"]) != list(smiles):
        raise ValueError(f"{path}: rows are not in input order")
    return df.drop(columns=[c for c in ("key",) if c in df.columns])


def load_predictions(path: str, compound_ids: list[str]) -> pd.DataFrame:
    """One model's stored predictions for the given compounds, as numbers.

    Values that do not parse as numbers become NaN (a model may return an empty value for a SMILES it
    cannot read); nothing is dropped. A compound the model has not scored yet is an all-NaN row.

    Parameters
    ----------
    path : str
        ``preds/<model>.csv`` of a run (``compound_id``, ``input``, outputs).
    compound_ids : list of str
        Compounds wanted, in the order wanted.

    Returns
    -------
    pandas.DataFrame
        Indexed by compound id, output columns only.
    """
    df = pd.read_csv(path, dtype=str, keep_default_na=False).set_index("compound_id")
    df = df.drop(columns=["input"]).reindex(compound_ids)
    return df.apply(pd.to_numeric, errors="coerce")


def chem_space_live(pred_dir: str, som_dir: str, outputs: dict) -> pd.DataFrame:
    """Chemical space values of new compounds: closeness rank of every SOM cell, as in step 21.

    Each projection of a new compound is put in the frame of the reference library (centred and scaled
    with the library's own mean and pooled standard deviation, as ``joint_frame`` does for the library),
    then every cell of the province's SOM (trained by step 21) is ranked by distance.

    Parameters
    ----------
    pred_dir : str
        ``data/processed/<ISAURA_PREDS_SUBDIR>`` (reference-library projections, for the frame).
    som_dir : str
        Step 21's output folder, with ``21_som_cells_<model>.csv``.
    outputs : dict
        ``{model id: DataFrame}`` of live outputs (:func:`load_predictions`), one row per compound.

    Returns
    -------
    pandas.DataFrame
        compound (row position) x cell, columns ``chem:<model>:<i>``, values in [0, 1]; a compound with
        a missing coordinate in a model gets NaN in that province.
    """
    out = []
    for _, model in ATLAS_CHEM_PROVINCES:
        library, blocks = load_chem_blocks(pred_dir, {model: ATLAS_CHEM_MODELS[model]})
        cells = pd.read_csv(os.path.join(som_dir, f"21_som_cells_{model}.csv"))
        live = outputs[model]
        spec = ATLAS_CHEM_MODELS[model]["blocks"]
        parts = []
        for (block_id, x, y), (bx, by) in zip(blocks, spec.values()):
            mean, scale = standard_frame_params(library[[x, y]].to_numpy(float))
            parts.append((live[[bx, by]].to_numpy(float) - mean) / scale)
        xy = np.hstack(parts)
        weight_cols = [
            "weight_" + c.replace(":", "_") for _, x, y in blocks for c in (x, y)
        ]
        weights = cells[weight_cols].to_numpy(float)
        names = list(cells["tile"])
        values = np.full((len(xy), len(weights)), np.nan)
        ok = ~np.isnan(xy).any(axis=1)
        if ok.any():
            values[ok] = rank_closeness(weights, xy[ok])
        out.append(pd.DataFrame(values, columns=names))
    return pd.concat(out, axis=1)

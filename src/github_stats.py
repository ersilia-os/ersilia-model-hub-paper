"""Collect the GitHub activity series behind the hub timeline (step 02).

Called by ``scripts/02_community_stats.py --refresh`` (not by step 00: this is the one moving input). Only PUBLIC repositories are collected: the output
lands in ``data/``, which is public (``access.json``), and an authenticated ``gh`` also sees the
organisation's private repositories, whose names and activity must not be written there.

Writes only small summary files, never per-commit dumps. GitHub counts move every day, so
``snapshot.json`` records the collection date and a figure must quote it. Requires an
authenticated ``gh`` CLI (``gh auth status``). Read-only throughout.
"""

import json
import os
import re
import subprocess
import time
from datetime import date

import pandas as pd

ORG = "ersilia-os"
MAIN_REPO = f"{ORG}/ersilia"

# The Model Hub is the CLI, its packaging, maintenance and workflow infrastructure, and one
# repository per model. ersilia-os/ersilia alone is a fraction of the work; the whole organisation
# includes unrelated projects (websites, grant repos, capstones).
CORE_REPOS = [
    "ersilia",                  # the CLI and hub itself
    "ersilia-pack",             # model packaging
    "ersilia-pack-utils",       # packaging helpers
    "ersilia-maintenance",      # scheduled model health checks
    "ersilia-model-workflows",  # CI workflows shared by the model repos
    "eos-template",             # the template every model repo is created from
    "ersilia-apptainer",        # Apptainer/Singularity images
]

# ``eos`` + exactly four alphanumerics: eosvc, eosframes and others share the prefix only.
MODEL_REPO_RE = r"^eos[0-9a-z]{4}$"

FIRST_YEAR = 2020

# The search API caps a query at 1,000 results, so the sweep is sliced by quarter. A pagination
# workaround, not a filter.
QUARTERS = [("01-01", "03-31"), ("04-01", "06-30"),
            ("07-01", "09-30"), ("10-01", "12-31")]

# Search is limited to 30 requests per minute.
SEARCH_PAUSE_S = 2.5

# stats/* endpoints return an empty body while GitHub computes the series.
STATS_RETRIES = 5
STATS_PAUSE_S = 3.0

RATE_LIMIT_RETRIES = 5
RATE_LIMIT_PAUSE_S = 60.0
SERVER_ERROR_PAUSE_S = 10.0


def _gh(*args: str):
    """Run a read-only ``gh`` command and return its parsed JSON output.

    With ``--paginate``, ``gh`` prints one JSON document per page back to back, so a paginated
    call returns the list of pages. ``--slurp`` would do the same but needs a newer ``gh``.
    Rate limits and server errors are retried with a growing wait.
    """
    for attempt in range(RATE_LIMIT_RETRIES + 1):
        proc = subprocess.run(["gh", *args], check=False, capture_output=True, text=True)
        if proc.returncode == 0:
            break
        err = proc.stderr.lower()
        rate_limited = "rate limit" in err
        server_error = re.search(r"\(http 5\d\d\)", err) is not None
        if not (rate_limited or server_error) or attempt == RATE_LIMIT_RETRIES:
            raise RuntimeError(f"gh {' '.join(args)} failed:\n{proc.stderr.strip()}")
        wait = (RATE_LIMIT_PAUSE_S if rate_limited else SERVER_ERROR_PAUSE_S) * (attempt + 1)
        reason = "rate-limited" if rate_limited else "server error"
        print(f"    {reason}; waiting {wait:.0f} s (retry {attempt + 1}/{RATE_LIMIT_RETRIES})")
        time.sleep(wait)

    decoder, text, documents, i = json.JSONDecoder(), proc.stdout, [], 0
    while i < len(text):
        if text[i].isspace():
            i += 1
            continue
        document, i = decoder.raw_decode(text, i)
        documents.append(document)
    if "--paginate" in args:
        return documents
    return documents[0] if documents else None


def _write(path: str, frame: pd.DataFrame) -> None:
    frame.to_csv(path + ".part", index=False)
    os.replace(path + ".part", path)
    print(f"    wrote {os.path.basename(path)}  ({len(frame)} rows)")


def _public_repos() -> dict:
    """Name -> listing of every public repository of the organisation."""
    listing = _gh("repo", "list", ORG, "--visibility", "public", "--limit", "2000",
                  "--json", "name,createdAt,isArchived")
    return {r["name"]: r for r in listing}


def _fetch_participation(path: str, public: dict) -> None:
    """One row per issue or pull request in public repos."""
    print("  organisation-wide issues and pull requests (quarterly sweep)...")
    rows = []
    for year in range(FIRST_YEAR, date.today().year + 1):
        for start, end in QUARTERS:
            window = f"{year}-{start}..{year}-{end}"
            for kind in ("issue", "pr"):
                pages = _gh("api", "-X", "GET", "search/issues",
                            "-f", f"q=org:{ORG} is:public is:{kind} created:{window}",
                            "-f", "per_page=100", "--paginate")
                time.sleep(SEARCH_PAUSE_S)
                for page in pages:
                    for item in page.get("items", []):
                        user = item.get("user") or {}
                        if not user.get("login"):  # deleted account
                            continue
                        # The repo is not returned directly; recover it from the HTML URL.
                        repo = "/".join(item["html_url"].split("/")[3:5])
                        # Second check on top of is:public, so nothing unconfirmed is written.
                        if repo.split("/")[-1] not in public:
                            continue
                        rows.append({"login": user["login"], "kind": kind,
                                     "created_at": item["created_at"][:10], "repo": repo,
                                     "number": item["number"]})
            print(f"    {window}: {len(rows)} cumulative")
    frame = pd.DataFrame(rows)
    # Keyed on the number, so only a result returned twice is removed: several issues by one author
    # in one repo on one day are all counted.
    unique = frame.drop_duplicates(["repo", "number"])
    print(f"    {len(frame) - len(unique)} results returned twice, removed")
    _write(path, unique.sort_values(["created_at", "repo", "number"]))


def _fetch_repo_set(path: str, public: dict) -> None:
    """CORE_REPOS plus every public model repository: repo, group, created_at, archived."""
    print("  resolving the repository set...")
    rows = []
    for repo in CORE_REPOS:
        if repo not in public:
            raise RuntimeError(f"{ORG}/{repo} not found among public repos — check CORE_REPOS")
        rows.append({"repo": repo, "group": "core"})
    rows += [{"repo": r, "group": "model"} for r in public if re.fullmatch(MODEL_REPO_RE, r)]
    for row in rows:
        meta = public[row["repo"]]
        row["created_at"] = meta["createdAt"][:10]
        row["archived"] = bool(meta["isArchived"])
    _write(path, pd.DataFrame(rows).sort_values(["group", "repo"]))


def _fetch_commit_weeks(path: str, repos: list[str]) -> None:
    """repo, login, week, commits for every repository in the set.

    ``stats/contributors`` is empty while GitHub computes it, so every repo is asked once per
    round and only the stragglers are asked again.
    """
    print(f"  weekly commits for {len(repos)} repos...")
    rows, pending = [], list(repos)
    for rnd in range(STATS_RETRIES):
        still = []
        for repo in pending:
            data = _gh("api", f"repos/{ORG}/{repo}/stats/contributors")
            if not data:
                still.append(repo)
                continue
            for entry in data:
                login = (entry.get("author") or {}).get("login")
                if login is None:  # deleted account: commits survive, identity does not
                    continue
                rows += [{"repo": repo, "login": login, "week": w["w"], "commits": w["c"]}
                         for w in entry["weeks"] if w["c"]]
        print(f"    round {rnd + 1}: {len(pending) - len(still)} resolved, "
              f"{len(still)} still computing")
        pending = still
        if not pending:
            break
        time.sleep(STATS_PAUSE_S * 2)
    if pending:
        print(f"    WARNING: {len(pending)} repos returned no data after {STATS_RETRIES} rounds "
              f"(empty repo or stats not ready): {pending[:10]}")
    frame = pd.DataFrame(rows)
    frame["week"] = pd.to_datetime(frame["week"], unit="s").dt.date
    _write(path, frame.sort_values(["week", "repo", "login"]))


def _write_snapshot(outdir: str) -> None:
    """Record the collection date and the headline counts of the three CSVs."""
    repo = _gh("api", f"repos/{MAIN_REPO}", "--jq",
               "{stars: .stargazers_count, forks: .forks_count, created_at, pushed_at}")
    org = _gh("api", f"orgs/{ORG}", "--jq", "{public_repos, followers, created_at}")
    counts = {}
    for name in ("org_participation.csv", "commit_weeks.csv", "repo_set.csv"):
        frame = pd.read_csv(os.path.join(outdir, name))
        entry = {"rows": len(frame)}
        if "login" in frame.columns:
            entry["distinct_logins"] = int(frame["login"].nunique())
        if "created_at" in frame.columns and len(frame):
            entry["date_range"] = [str(frame["created_at"].min()), str(frame["created_at"].max())]
        counts[name] = entry
    snapshot = {"snapshot_date": date.today().isoformat(), "org": ORG, "main_repo": MAIN_REPO,
                "repo": repo, "org_meta": org, "files": counts}
    with open(os.path.join(outdir, "snapshot.json"), "w") as f:
        json.dump(snapshot, f, indent=2)
    print(f"    wrote snapshot.json ({snapshot['snapshot_date']})")


def collect_github_stats(outdir: str) -> None:
    """Write the GitHub activity files into ``outdir``, skipping those already there.

    Parameters
    ----------
    outdir : str
        Folder for ``org_participation.csv``, ``repo_set.csv``, ``commit_weeks.csv`` and
        ``snapshot.json``.

    Raises
    ------
    RuntimeError
        If ``gh`` is not authenticated or a GitHub call keeps failing.
    """
    os.makedirs(outdir, exist_ok=True)
    paths = {name: os.path.join(outdir, f"{name}.csv")
             for name in ("org_participation", "repo_set", "commit_weeks")}
    missing = [name for name, path in paths.items() if not os.path.exists(path)]
    if not missing:
        print("  already staged, skipping.")
        return
    public = _public_repos()
    if "org_participation" in missing:
        _fetch_participation(paths["org_participation"], public)
    if "repo_set" in missing:
        _fetch_repo_set(paths["repo_set"], public)
    if "commit_weeks" in missing:
        _fetch_commit_weeks(paths["commit_weeks"], pd.read_csv(paths["repo_set"])["repo"].tolist())
    # Written only after something was fetched, so a re-run cannot move the date forward.
    _write_snapshot(outdir)

"""Endpoints atlas — grid layout of endpoints from their pairwise correlations, plus diagnostics.

Each endpoint (a Model Hub output column, ``{model_id}:{column}``) gets one cell of a square grid.
Endpoints that correlate across the reference library should sit close together, so a molecule's
percentile profile can later be drawn as smooth terrain over the grid.

Pipeline (deterministic, no random numbers):

  1. An endpoint x endpoint **affinity** in [0, 1]: :func:`load_rho` (|Spearman|, global rank
     agreement) or :func:`load_tail_affinity` (agreement of the top-k tails, which is what matters
     when only the highest-scoring compounds are acted on).
  2. :func:`embed` — classical MDS of ``1 - affinity`` into 2D.
  3. :func:`correlation_layout` (embedding snapped to cells, categories ignored) or
     :func:`territory_layout` (contiguous country / province blobs), both by Hungarian assignment.
  4. :func:`layout_diagnostics` / :func:`contiguity_diagnostics` — does the grid keep high-affinity
     endpoints together, and are the territories contiguous?

Depends only on numpy / pandas / scipy.
"""

import os

import numpy as np
import pandas as pd
from scipy.ndimage import binary_dilation, distance_transform_edt, label
from scipy.optimize import linear_sum_assignment
from scipy.spatial.distance import pdist
from scipy.stats import spearmanr

PAIR_COLS = [
    "endpoint_a",
    "endpoint_b",
    "kind_a",
    "kind_b",
    "model_a",
    "model_b",
]


def _read_pairs(path, value_cols):
    """Read the pair file; return (pairs, info, a, b) with endpoint indices for each pair."""
    df = pd.read_csv(path, usecols=PAIR_COLS + list(value_cols))
    info = pd.concat(
        [
            df[["endpoint_a", "model_a", "kind_a"]].set_axis(
                ["endpoint", "model_id", "kind"], axis=1
            ),
            df[["endpoint_b", "model_b", "kind_b"]].set_axis(
                ["endpoint", "model_id", "kind"], axis=1
            ),
        ]
    ).drop_duplicates("endpoint")
    info = info.set_index("endpoint").sort_index()
    eps = info.index
    return (
        df,
        info,
        eps.get_indexer(df["endpoint_a"]),
        eps.get_indexer(df["endpoint_b"]),
    )


def _symmetric_matrix(info, a, b, vals):
    """Symmetric endpoint x endpoint matrix from pair values; NaN where absent, diagonal 1."""
    n = len(info)
    mat = np.full((n, n), np.nan)
    mat[a, b] = vals
    mat[b, a] = vals
    np.fill_diagonal(mat, 1.0)
    return pd.DataFrame(mat, index=info.index, columns=info.index)


def load_rho(path):
    """Read the pairwise correlations file into a symmetric |Spearman| matrix.

    Parameters
    ----------
    path : str
        CSV with one row per endpoint pair (``endpoint_a``, ``endpoint_b``, ``spearman``, ...).

    Returns
    -------
    rho : pandas.DataFrame
        endpoint x endpoint matrix of |Spearman|, diagonal 1. Pairs absent from the file or with a
        missing correlation are NaN (not zero), so callers see how complete the matrix is.
    info : pandas.DataFrame
        One row per endpoint (index = endpoint) with ``model_id`` and ``kind`` (original / pca).
    """
    df, info, a, b = _read_pairs(path, ["spearman"])
    return _symmetric_matrix(info, a, b, df["spearman"].abs().to_numpy()), info


def load_tail_affinity(path, k):
    """Symmetric top-tail agreement between endpoints, in [0, 1].

    For a pair (A, B) the file gives the enrichment of A's top-``k`` compounds inside B's top-``k``
    and the reverse (1 = chance). The affinity is the mean of the two **log** enrichments (floored
    at 0, so below-chance counts as chance), divided by the largest possible log enrichment
    ``log(1 / prevalence)``, where ``prevalence = k / N``: 0 = the top sets overlap no more than
    by chance, 1 = identical top sets. The mean of logs is the geometric mean of the enrichments,
    which makes the asymmetric a->b / b->a pair symmetric.

    Parameters
    ----------
    path : str
        The pairwise correlations CSV.
    k : int
        Top-set size; the file has 100, 1000, 10000 and 100000.

    Returns
    -------
    affinity : pandas.DataFrame
        endpoint x endpoint matrix, diagonal 1, NaN where a pair is absent.
    info : pandas.DataFrame
        As in :func:`load_rho`.
    """
    cols = [
        f"enrich_a_top_in_b_top_k{k}",
        f"enrich_b_top_in_a_top_k{k}",
        f"prevalence_k{k}",
    ]
    df, info, a, b = _read_pairs(path, cols)
    log_ab = np.log(np.maximum(df[cols[0]].to_numpy(), 1.0))
    log_ba = np.log(np.maximum(df[cols[1]].to_numpy(), 1.0))
    aff = 0.5 * (log_ab + log_ba) / np.log(1.0 / df[cols[2]].to_numpy())
    return _symmetric_matrix(info, a, b, np.clip(aff, 0.0, 1.0)), info


def sparse_tail_affinity(
    affinity, endpoints, cache_dir, k, pseudocount=1.0, seed=0, cache_file=None
):
    """Replace the tail affinity of sparse endpoints with one computed from their positive set.

    A sparse endpoint has fewer than ``k`` compounds above its minimum (e.g. a chemical-class flag
    that is 1 for 54 compounds and 0 for the rest). Its top-``k`` set in step 19 is then mostly
    compounds tied at the minimum, drawn at random, so its affinities measure noise (user,
    2026-12-15: keep these columns, but do not place their tiles on noise). Here such an endpoint
    is represented by its positive set S (the compounds above the minimum), and every other
    endpoint by its top-``k`` set (ties broken at random with ``seed``) or, if it is sparse too, by
    its own positive set. For sets S_a and S_b on N compounds:

        E = (|S_a & S_b| + c) / (|S_a| |S_b| / N + c),
        affinity = clip(log(max(E, 1)) / log(N / max(|S_a|, |S_b|)), 0, 1),

    with ``c = pseudocount``. Without ``c`` this is the step 19 formula (for two top-k sets it gives
    the same number), and 1 still means one set lies inside the other. ``c`` shrinks the
    enrichment of very small sets: one positive compound inside another top set gives ~0.14, not 1.
    Only pairs involving a sparse endpoint change; every other value is kept.

    Parameters
    ----------
    affinity : pandas.DataFrame
        Square tail affinity (:func:`load_tail_affinity`).
    endpoints : list of str
        Endpoints to consider (``model:column``), e.g. the columns on the atlas.
    cache_dir : str
        ``data/processed/isaura_endpoint_cache``: ``endpoints_all.csv`` and one ``.npy`` per column,
        all on the same compounds in the same order.
    k : int
        Top-set size, as in :func:`load_tail_affinity`.
    pseudocount : float
        ``c`` above.
    seed : int
        Seed of the random tie-break of the top sets.
    cache_file : str, optional
        CSV of the replaced pairs; reused when it holds exactly the same sparse and partner
        endpoints, written otherwise.

    Returns
    -------
    affinity : pandas.DataFrame
        A copy with the replaced values.
    sparse : pandas.Series
        Size of the positive set of each sparse endpoint.
    """
    meta = pd.read_csv(os.path.join(cache_dir, "endpoints_all.csv"))
    meta = meta[meta["use"]]
    meta.index = meta["model_id"] + ":" + meta["endpoint"]
    endpoints = [e for e in endpoints if e in meta.index and e in affinity.index]
    # Cheap pre-filter on the cache summary; the exact test (fewer than k above the minimum) follows.
    candidates = [
        e
        for e in endpoints
        if not meta.loc[e, "constant"]
        and (meta.loc[e, "share_zero"] >= 0.9 or meta.loc[e, "n_distinct"] < 100)
    ]

    def load(e):
        return np.load(os.path.join(cache_dir, meta.loc[e, "file"]), mmap_mode="r")

    positives = {}
    for e in candidates:
        v = np.asarray(load(e), dtype=float)
        ok = ~np.isnan(v)
        above = ok & (v > np.nanmin(v))
        if 0 < above.sum() < k:
            positives[e] = above
    sparse = pd.Series({e: int(m.sum()) for e, m in positives.items()}, dtype=int)
    out = affinity.copy()
    if not positives:
        return out, sparse

    names = sorted(positives)
    if cache_file and os.path.exists(cache_file):
        cached = pd.read_csv(cache_file)
        same = (
            set(cached["endpoint_a"]) == set(names)
            and set(cached["endpoint_b"]) == set(endpoints)
            and (cached["k"] == k).all()
            and (cached["pseudocount"] == pseudocount).all()
        )
        if same:
            for r in cached.itertuples():
                out.loc[r.endpoint_a, r.endpoint_b] = r.affinity
                out.loc[r.endpoint_b, r.endpoint_a] = r.affinity
            return out, sparse

    n_lib = len(load(names[0]))
    rng = np.random.default_rng(seed)
    rows = []
    for b in endpoints:
        if b in positives:
            set_b = positives[b]
        else:
            v = np.asarray(load(b), dtype=float)
            order = np.lexsort((rng.random(len(v)), np.nan_to_num(v, nan=-np.inf)))
            set_b = np.zeros(len(v), dtype=bool)
            set_b[order[-k:]] = True
        size_b = set_b.sum()
        for a in names:
            if a == b:
                continue
            set_a = positives[a]
            size_a = set_a.sum()
            shared = np.count_nonzero(set_a & set_b)
            enrich = (shared + pseudocount) / (size_a * size_b / n_lib + pseudocount)
            aff = np.log(max(enrich, 1.0)) / np.log(n_lib / max(size_a, size_b))
            rows.append((a, b, float(np.clip(aff, 0.0, 1.0))))
    table = pd.DataFrame(rows, columns=["endpoint_a", "endpoint_b", "affinity"])
    table["k"] = k
    table["pseudocount"] = pseudocount
    if cache_file:
        table.to_csv(cache_file, index=False)
    for r in table.itertuples():
        out.loc[r.endpoint_a, r.endpoint_b] = r.affinity
        out.loc[r.endpoint_b, r.endpoint_a] = r.affinity
    return out, sparse


def embed(rho):
    """Classical MDS of ``1 - affinity`` into 2D (missing values count as 0, i.e. distance 1).

    Returns
    -------
    numpy.ndarray
        (n, 2) coordinates from the two largest eigenvalues of the double-centred squared distances.
    """
    d = 1.0 - np.nan_to_num(rho.to_numpy(), nan=0.0)
    np.fill_diagonal(d, 0.0)
    n = len(d)
    j = np.eye(n) - np.ones((n, n)) / n
    b = -0.5 * j @ (d**2) @ j
    vals, vecs = np.linalg.eigh(b)
    top = np.argsort(vals)[::-1][:2]
    return vecs[:, top] * np.sqrt(np.clip(vals[top], 0, None))


def _to_grid_scale(xy, grid):
    """Min-max scale 2D coordinates (1st-99th percentile clip) onto ``[0, grid - 1]``."""
    lo = np.percentile(xy, 1, axis=0)
    hi = np.percentile(xy, 99, axis=0)
    scaled = (np.clip(xy, lo, hi) - lo) / np.where(hi > lo, hi - lo, 1.0)
    return scaled * (grid - 1)


def _snap(target, cells):
    """Hungarian assignment of points to distinct cells (min total squared distance).

    Returns the index into ``cells`` for each point; ``len(cells) >= len(target)``.
    """
    cost = ((target[:, None, :] - cells[None, :, :]) ** 2).sum(axis=2)
    rows, cols = linear_sum_assignment(cost)
    out = np.empty(len(target), dtype=int)
    out[rows] = cols
    return out


def _snap_compact(slots, owner, cells, pull, iters):
    """Like :func:`_snap`, but each group's slots drift to the centroid of the cells it received.

    Repeating the capacity-constrained assignment with slots re-centred on the groups' own cells
    turns each group into a compact, near-convex region (a balanced Lloyd iteration). ``pull`` is the
    weight kept on the original target (embedding) position, which preserves the correlation layout:
    1 gives plain :func:`_snap`, 0 is pure compactness.
    """
    slots = np.asarray(slots, dtype=float)
    owner = np.asarray(owner)
    base = slots.copy()
    pick = _snap(slots, cells)
    for _ in range(iters):
        for g in np.unique(owner):
            m = owner == g
            centre = cells[pick[m]].mean(axis=0)
            slots[m] = pull * base[m] + (1 - pull) * centre
        pick = _snap(slots, cells)
    return pick


def _all_cells(grid):
    return np.array([(r, c) for r in range(grid) for c in range(grid)], dtype=float)


def correlation_layout(xy, grid):
    """Snap the correlation embedding to distinct cells, ignoring categories (the reference layout).

    Returns
    -------
    numpy.ndarray
        (n, 2) integer ``(row, col)`` cells, all distinct.

    Raises
    ------
    ValueError
        If ``grid**2`` is smaller than the number of endpoints.
    """
    if grid * grid < len(xy):
        raise ValueError(
            f"grid {grid}x{grid} has fewer cells than the {len(xy)} endpoints"
        )
    cells = _all_cells(grid)
    return cells[_snap(_to_grid_scale(xy, grid), cells)].astype(int)


def territory_layout(
    xy,
    countries,
    provinces,
    grid,
    free_country="Unassigned",
    fixed=None,
    pull=1.0,
    iters=0,
    pull_by_country=None,
    first_countries=None,
):
    """Contiguous territories: every country, then every province, gets exactly its endpoint count.

    Capacity-constrained assignment, top-down. The global arrangement still comes from the
    correlation embedding (``xy``, scaled to the grid):

    1. Each country gets as many cells as it has endpoints, chosen by Hungarian assignment of those
       slots to the cells nearest the country's centroid, so each country is a compact blob.
    2. Inside a country, the same step splits its cells among its provinces.
    3. Inside a province, endpoints are placed on its cells by their own embedding position.

    Endpoints of ``free_country`` (not yet categorised) get no territory: they take the cells left
    over, placed by their embedding position, so they never push real countries out of place.

    Parameters
    ----------
    xy : numpy.ndarray
        (n, 2) embedding from :func:`embed`.
    countries, provinces : array-like of str
        Country and province per endpoint. An empty province means "the country itself".
    grid : int
        Grid side; ``grid**2`` must be at least ``n``.
    free_country : str
        Country label that receives the leftover cells.
    fixed : numpy.ndarray or None
        (n, 2) target ``(row, col)`` positions that replace the embedding for some rows (NaN = use
        the embedding). Used to anchor a country that has no embedding, such as Chemical space; the
        embedding is then scaled on the other rows only.
    pull, iters : float, int
        Compactness of countries and provinces (see :func:`_snap_compact`); ``iters=0`` is off.
    pull_by_country : dict or None
        Country -> ``pull`` used when splitting that country into provinces (default ``pull``).
    first_countries : sequence of str, optional
        Countries placed first, before the others share the remaining cells. Default: the countries whose
        endpoints are all pinned (``fixed``). Needed when every country is pinned (territory anchors).

    Returns
    -------
    numpy.ndarray
        (n, 2) integer ``(row, col)`` cells, all distinct.

    Raises
    ------
    ValueError
        If the grid has fewer cells than endpoints.
    """
    n = len(xy)
    if grid * grid < n:
        raise ValueError(f"grid {grid}x{grid} has fewer cells than the {n} endpoints")
    if fixed is None:
        target = _to_grid_scale(xy, grid)
    else:
        fixed = np.asarray(fixed, dtype=float)
        pinned = np.isfinite(fixed[:, 0])
        target = np.zeros((n, 2))
        if (~pinned).any():
            target[~pinned] = _to_grid_scale(xy[~pinned], grid)
        target[pinned] = fixed[pinned]
    countries = np.asarray(countries)
    provinces = np.asarray(provinces)
    cells = _all_cells(grid)
    out = np.full((n, 2), -1, dtype=int)

    real = np.flatnonzero(countries != free_country)
    names = sorted(set(countries[real]))
    # A country whose endpoints are all pinned (``fixed``) is placed first, as a compact blob around its
    # anchor; the others share the remaining cells. Left to the global assignment, a large country
    # outbids a pinned one for the cells it wants and pushes it off its anchor.
    pinned_mask = np.zeros(n, bool) if fixed is None else np.isfinite(fixed[:, 0])
    first = [c for c in names if pinned_mask[real[countries[real] == c]].all()]
    if first_countries is not None:
        first = [c for c in names if c in set(first_countries)]
    country_cells = {}
    open_cells = cells
    for group in (first, [c for c in names if c not in first]):
        slots, owner = [], []
        for c in group:
            members = real[countries[real] == c]
            slots += [target[members].mean(axis=0)] * len(members)
            owner += [c] * len(members)
        owner = np.asarray(owner)
        if not len(slots):
            continue
        pick = _snap_compact(slots, owner, open_cells, pull, iters)
        for c in group:
            country_cells[c] = open_cells[pick[owner == c]]
        used = np.zeros(len(open_cells), bool)
        used[pick] = True
        open_cells = open_cells[~used]
    if country_cells:
        for c in names:
            members = real[countries[real] == c]
            ccells = country_cells[c]
            provs = sorted(set(provinces[members]))
            pslots, powner = [], []
            for p in provs:
                pm = members[provinces[members] == p]
                pslots += [target[pm].mean(axis=0)] * len(pm)
                powner += [p] * len(pm)
            powner = np.asarray(powner)
            ppick = _snap_compact(
                pslots, powner, ccells, (pull_by_country or {}).get(c, pull), iters
            )
            for p in provs:
                pm = members[provinces[members] == p]
                pcells = ccells[ppick[powner == p]]
                out[pm] = pcells[_snap(target[pm], pcells)].astype(int)
    free = np.flatnonzero(out[:, 0] < 0)
    if len(free):
        taken = {tuple(x) for x in out[out[:, 0] >= 0]}
        left = np.array([c for c in cells if tuple(c.astype(int)) not in taken])
        out[free] = left[_snap(target[free], left)].astype(int)
    out = repair_contiguity(out, countries, grid)
    for ctry in sorted(set(countries)):
        inside = countries == ctry
        if len(set(provinces[inside])) > 1:
            keys = np.array([f"{a}||{b}" for a, b in zip(countries, provinces)])
            out = repair_contiguity(out, keys, grid, scope=inside, allow_empty=False)
    return out


def _grow_regions(reference, keys, counts, cells):
    """Give each key ``counts[key]`` of ``cells``, starting from its region in ``reference``.

    Hungarian assignment of slots to cells; a slot of a key costs the squared distance of the cell to the key's
    reference region (0 inside it), plus a small pull to the region's centre so that a shrinking region gives up
    its rim first. Regions keep their reference shape and only move their borders.
    """
    slots, owner = [], []
    rr, cc = cells[:, 0].astype(int), cells[:, 1].astype(int)
    cost_rows = {}
    for k in keys:
        region = reference == k
        if not region.any():
            raise ValueError(f"{k} has no cells in the territory reference")
        dist = distance_transform_edt(~region)
        cy, cx = np.argwhere(region).mean(axis=0)
        cost_rows[k] = dist[rr, cc] ** 2 + 1e-3 * ((rr - cy) ** 2 + (cc - cx) ** 2)
        slots += [k] * counts[k]
    cost = np.stack([cost_rows[k] for k in slots])
    rows, cols = linear_sum_assignment(cost)
    owner = np.asarray(slots, dtype=object)[rows]
    return {k: cells[cols[owner == k]] for k in keys}


def reference_territory_layout(target, countries, provinces, grid, reference, pinned):
    """Territories grown from a reference map: countries and provinces keep the reference's shapes.

    Each country gets its cell count, taken from the cells nearest its reference region; inside it, each province
    the same way; inside a province, endpoints are placed on its cells by their ``target`` position. Rows in
    ``pinned`` (Chemical space) keep the reference cells of their province exactly, so their counts must match.

    Parameters
    ----------
    target : numpy.ndarray
        (n, 2) position per row (sub-cell), on the grid scale.
    countries, provinces : array-like of str
        Per row; an empty province means the country itself.
    grid : int
        Grid side, a multiple of the reference's side.
    reference : numpy.ndarray
        (side, side) object array of ``"country||province"`` per reference cell.
    pinned : numpy.ndarray of bool
        Rows placed on their province's reference cells without growth.

    Returns
    -------
    numpy.ndarray
        (n, 2) integer ``(row, col)`` cells, all distinct.
    """
    countries = np.asarray(countries)
    provinces = np.asarray(provinces)
    factor = grid // reference.shape[0]
    if factor * reference.shape[0] != grid:
        raise ValueError("grid must be a multiple of the reference side")
    ref = np.repeat(np.repeat(reference, factor, axis=0), factor, axis=1)
    ref_country = np.vectorize(lambda k: k.split("||")[0])(ref)
    keys = np.array([f"{c}||{p}" for c, p in zip(countries, provinces)])
    out = np.full((len(keys), 2), -1, dtype=int)
    cells = _all_cells(grid)
    taken = np.zeros(len(cells), bool)
    for k in sorted(set(keys[pinned])):
        rows = np.flatnonzero(keys == k)
        pc = np.argwhere(ref == k).astype(float)
        if len(pc) != len(rows):
            raise ValueError(f"{k}: {len(rows)} rows for {len(pc)} reference cells")
        out[rows] = pc[_snap(target[rows], pc)].astype(int)
        taken[(pc[:, 0] * grid + pc[:, 1]).astype(int)] = True
    free_rows = ~pinned
    names = sorted(set(countries[free_rows]))
    counts = {c: int((countries[free_rows] == c).sum()) for c in names}
    country_cells = _grow_regions(ref_country, names, counts, cells[~taken])
    for c in names:
        inside = free_rows & (countries == c)
        provs = sorted(set(keys[inside]))
        pcount = {k: int((keys[inside] == k).sum()) for k in provs}
        sub = np.where(ref_country == c, ref, "")
        prov_cells = _grow_regions(sub, provs, pcount, country_cells[c])
        for k in provs:
            rows = np.flatnonzero(inside & (keys == k))
            pc = prov_cells[k]
            out[rows] = pc[_snap(target[rows], pc)].astype(int)
    out = repair_contiguity(out, countries, grid)
    for ctry in sorted(set(countries)):
        inside = countries == ctry
        if len(set(provinces[inside])) > 1:
            out = repair_contiguity(out, keys, grid, scope=inside, allow_empty=False)
    return out


def _n_blobs(pos, mask, grid):
    """Number of 4-connected blobs formed by the endpoints selected by ``mask``."""
    g = np.zeros((grid, grid), dtype=int)
    g[pos[mask, 0], pos[mask, 1]] = 1
    return label(g)[1]


def repair_contiguity(pos, labels, grid, scope=None, allow_empty=True, max_moves=400):
    """Greedily make every label one 4-connected blob, moving single endpoints.

    For a label with several blobs, each endpoint outside its largest blob may trade places with an
    endpoint of another label (or step into an empty cell) that touches the largest blob, if that
    lowers the total number of blobs of the two labels involved. The best such move is applied and
    the search restarts, until no label can be improved. Every endpoint keeps a distinct cell and
    every label keeps its endpoint count.

    Parameters
    ----------
    pos : numpy.ndarray
        (n, 2) integer cells.
    labels : array-like
        Label per endpoint (country, or country-and-province key).
    grid : int
        Grid side.
    scope : numpy.ndarray or None
        Boolean (n,); only these endpoints may move or be swapped (default: all).
    allow_empty : bool
        Allow stepping into empty cells (off when the move must stay inside a territory).
    max_moves : int
        Safety cap on the number of applied moves.

    Returns
    -------
    numpy.ndarray
        Repaired (n, 2) cells.
    """
    pos = pos.copy()
    labels = np.asarray(labels)
    n = len(pos)
    scope = np.ones(n, bool) if scope is None else scope
    for _ in range(max_moves):
        best = None
        for lab in np.unique(labels[scope]):
            mask = labels == lab
            g = np.zeros((grid, grid), dtype=int)
            g[pos[mask, 0], pos[mask, 1]] = 1
            comp, k = label(g)
            if k <= 1:
                continue
            main = np.argmax(np.bincount(comp.ravel())[1:]) + 1
            near = binary_dilation(comp == main) & (comp != main)
            frag = [
                i
                for i in np.flatnonzero(mask & scope)
                if comp[pos[i, 0], pos[i, 1]] != main
            ]
            before = k
            for i in frag:
                for j in np.flatnonzero(scope & ~mask & near[pos[:, 0], pos[:, 1]]):
                    trial = pos.copy()
                    trial[[i, j]] = trial[[j, i]]
                    other = labels == labels[j]
                    gain = (before + _n_blobs(pos, other, grid)) - (
                        _n_blobs(trial, mask, grid) + _n_blobs(trial, other, grid)
                    )
                    if gain > 0 and (best is None or gain > best[0]):
                        best = (gain, i, j, None)
                if allow_empty:
                    taken = {tuple(c) for c in pos}
                    for r, c in zip(*np.nonzero(near)):
                        if (r, c) in taken:
                            continue
                        trial = pos.copy()
                        trial[i] = (r, c)
                        gain = before - _n_blobs(trial, mask, grid)
                        if gain > 0 and (best is None or gain > best[0]):
                            best = (gain, i, None, (r, c))
        if best is None:
            break
        _, i, j, cell = best
        if j is not None:
            pos[[i, j]] = pos[[j, i]]
        else:
            pos[i] = cell
    return pos


def territory_contiguity(pos, labels):
    """Share of each label's cells that sit in its largest 4-connected blob.

    Returns
    -------
    dict
        ``{label: fraction}``; 1.0 means one contiguous territory.
    """
    from scipy.ndimage import label as cc_label

    labels = np.asarray(labels)
    size = int(pos.max()) + 1
    res = {}
    for lab in sorted(set(labels)):
        grid = np.zeros((size, size), dtype=int)
        grid[pos[labels == lab, 0], pos[labels == lab, 1]] = 1
        comp, k = cc_label(grid)
        res[lab] = max(np.bincount(comp.ravel())[1:]) / grid.sum() if k else np.nan
    return res


def _pair_table(rho, pos, cats):
    """Upper-triangle pair arrays: |rho|, grid distance, same-category flag (NaN rho removed)."""
    iu = np.triu_indices(len(pos), k=1)
    r = rho.to_numpy()[iu]
    dist = pdist(pos.astype(float))
    same = np.asarray(cats)[iu[0]] == np.asarray(cats)[iu[1]]
    ok = ~np.isnan(r)
    return r[ok], dist[ok], same[ok]


def layout_diagnostics(rho, pos, categories, provinces, max_dist, prefix=""):
    """How well does a grid layout keep correlated endpoints together?

    Metrics (all on the affinity matrix ``rho`` given, e.g. |Spearman| or tail affinity; pairs with
    a missing value are ignored; every key gets ``prefix``):

    - ``baseline``: mean |rho| over all pairs, the floor any layout must beat.
    - ``same_cat``: mean |rho| within a category wherever it sits, the ceiling for category grouping.
    - ``nb_all`` / ``nb_within`` / ``nb_across``: mean |rho| of 4-neighbour cell pairs overall,
      inside one category, and across a category border.
    - ``nb_prov_within`` / ``nb_prov_across``: neighbour |rho| inside one province, and between two
      provinces of the same country.
    - ``lift_d{d}``: mean |rho| at grid distance in [d - 0.5, d + 0.5) divided by ``baseline``.
    - ``mantel``: Spearman between grid distance and ``1 - |rho|`` over all pairs.

    Returns
    -------
    dict
        Metric name to float.
    """
    r, dist, same = _pair_table(rho, pos, categories)
    baseline = r.mean()
    out = {"baseline": baseline, "same_cat": r[same].mean() if same.any() else np.nan}
    nb = np.isclose(dist, 1.0)
    out["nb_all"] = r[nb].mean()
    out["nb_within"] = r[nb & same].mean() if (nb & same).any() else np.nan
    out["nb_across"] = r[nb & ~same].mean() if (nb & ~same).any() else np.nan
    keys = np.asarray([f"{c}||{p}" for c, p in zip(categories, provinces)])
    iu = np.triu_indices(len(pos), k=1)
    ok = ~np.isnan(rho.to_numpy()[iu])
    same_prov = (keys[iu[0]] == keys[iu[1]])[ok]
    out["nb_prov_within"] = (
        r[nb & same_prov].mean() if (nb & same_prov).any() else np.nan
    )
    cross = nb & same & ~same_prov
    out["nb_prov_across"] = r[cross].mean() if cross.any() else np.nan
    for d in range(1, max_dist + 1):
        m = (dist >= d - 0.5) & (dist < d + 0.5)
        out[f"lift_d{d}"] = r[m].mean() / baseline if m.any() else np.nan
    out["mantel"] = spearmanr(dist, 1.0 - r).statistic
    return {prefix + key: val for key, val in out.items()}


def contiguity_diagnostics(pos, categories, provinces):
    """Endpoint-weighted share of each territory's cells in its largest 4-connected blob.

    Returns
    -------
    dict
        ``contig_country`` and ``contig_province`` (1 = every territory contiguous;
        ``Unassigned`` ignored).
    """
    categories = np.asarray(categories)
    keys = np.asarray([f"{c}||{p}" for c, p in zip(categories, provinces)])
    real = categories != "Unassigned"
    res = {}
    for name, labels in (
        ("contig_country", categories[real]),
        ("contig_province", keys[real]),
    ):
        counts = pd.Series(labels).value_counts()
        contig = territory_contiguity(pos[real], labels)
        res[name] = float(sum(contig[c] * counts[c] for c in contig) / counts.sum())
    return res


def coverage_summary(rho, info):
    """Per-endpoint coverage numbers to help decide which endpoints enter the atlas.

    Returns
    -------
    pandas.DataFrame
        One row per endpoint: ``model_id``, ``kind``, ``max_rho_other_model`` (strongest |rho| to an
        endpoint of a different model), ``max_rho_same_model`` and ``n_missing`` (NaN correlations).
        Nothing is filtered; this is a diagnostic table.
    """
    m = rho.to_numpy().copy()
    np.fill_diagonal(m, np.nan)
    models = info["model_id"].to_numpy()
    same_model = models[:, None] == models[None, :]
    other = np.where(same_model, np.nan, m)
    same = np.where(same_model, m, np.nan)
    with np.errstate(all="ignore"):
        return pd.DataFrame(
            {
                "model_id": info["model_id"],
                "kind": info["kind"],
                "max_rho_other_model": np.nanmax(other, axis=1),
                "max_rho_same_model": np.nanmax(same, axis=1),
                "n_missing": np.isnan(m).sum(axis=1),
            },
            index=rho.index,
        )


def assign_categories(info, mapping):
    """Assign country, province and source to every endpoint from ``config/atlas_categories.csv``.

    Rules, first match wins: (1) an endpoint-level row (``model_id`` + ``column_name``); (2) the
    model-level row (blank ``column_name``), which PCA components of that model also inherit;
    (3) ``Unassigned``. Nothing is dropped here: endpoints in the ``Excluded`` country are filtered by
    the caller, so they stay visible in the categories table.

    Parameters
    ----------
    info : pandas.DataFrame
        Indexed by endpoint (``model_id:column``), with a ``model_id`` column.
    mapping : pandas.DataFrame
        The curated CSV (``model_id, column_name, country, province, note``).

    Returns
    -------
    pandas.DataFrame
        Indexed like ``info`` with ``country``, ``province`` and ``source`` columns.
    """
    m = mapping.fillna({"column_name": "", "province": ""})
    by_ep = {
        f"{a}:{b}": (c, p)
        for a, b, c, p in zip(
            m["model_id"], m["column_name"], m["country"], m["province"]
        )
        if b
    }
    by_model = {
        a: (c, p)
        for a, b, c, p in zip(
            m["model_id"], m["column_name"], m["country"], m["province"]
        )
        if not b
    }
    out = []
    for ep, mid in zip(info.index, info["model_id"]):
        if ep in by_ep:
            out.append((*by_ep[ep], "endpoint-row"))
        elif mid in by_model:
            out.append((*by_model[mid], "model-row"))
        else:
            out.append(("Unassigned", "", "no-row"))
    return pd.DataFrame(
        out, index=info.index, columns=["country", "province", "source"]
    )

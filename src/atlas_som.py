"""Endpoints atlas, Chemical space — a self-organizing map of 2D projections, one cell per atlas cell.

The Chemical space country is made of cells like every other country. Here the cells are the lattice
of a self-organizing map (SOM) trained on the 2D projections of the reference library (``eos1klk``:
UMAP, t-SNE and TMAP together, each centred and scaled to unit spread, so a compound is 6 numbers; PCA is left out): each cell
has a weight, a position in that joint space, neighbouring cells are neighbouring regions, and dense
regions get more cells.

A molecule's value in a cell is the closeness rank of the cell among the province's cells (``rank_closeness``: 1 = the
nearest cell, 0 = the farthest), so the terrain always has relief, with its summit near the molecule's best cell. The
earlier value, ``closeness``, is the share of library compounds that lie *farther* from the cell's weight than the
molecule does; it is ~0 everywhere for a molecule far from a reference space and drew one flat pit.

Each projection is centred and scaled by one factor for both axes (its pooled standard deviation), so
distances within a projection are proportional to distances in its drawing, and every projection
counts equally, whatever its outliers or its extent. They are
not chemical distances: neighbours in a 2D embedding are not always neighbours in chemistry. Projections
carry only position, so the terrain is a hill around the molecule's region; the SOM sets its shape and
scale, and using several projections makes the neighbourhoods agree with all of them at once.

Numpy and scipy only. Everything is deterministic given the seed.
"""

import numpy as np
from scipy.spatial import cKDTree
from scipy.stats import rankdata


def standard_frame(xy):
    """Centre 2D coordinates and scale both axes by one common factor, their pooled standard deviation.

    One factor per projection keeps the shape of the drawing; using the spread of the bulk rather than
    the extent means a few far outliers (PCA and UMAP have long tails) do not shrink the bulk of that
    projection next to a compact one (TMAP is a uniform disc).

    Returns
    -------
    numpy.ndarray
        ``(n, 2)`` scaled coordinates.
    """
    mean, scale = standard_frame_params(xy)
    return (xy - mean) / scale


def standard_frame_params(xy):
    """Centre and common scale of :func:`standard_frame`, to put other points (new compounds) in the same frame.

    Returns
    -------
    tuple
        ``(mean, scale)``: the ``(2,)`` column means and the pooled standard deviation (a float).
    """
    mean = xy.mean(axis=0)
    centred = xy - mean
    return mean, np.sqrt((centred**2).mean())


def joint_frame(columns):
    """Join several 2D projections, each in its own standard frame, into one ``(n, 2p)`` array."""
    return np.hstack([standard_frame(xy) for xy in columns])


def train_som(points, lattice, epochs, sigma, train_n, seed):
    """Batch self-organizing map on an arbitrary lattice of cells.

    Weights start on the lattice laid over the plane of the data's two main axes (principal
    components, spread over about two standard deviations, signs fixed so the first axis of each
    component points to larger values of its largest loading). Each epoch assigns every training point to its nearest weight, then moves each weight
    to the mean of the points, weighted by a Gaussian kernel of the lattice distance between the
    weight's cell and the points' best cells. The kernel narrows geometrically from ``sigma[0]`` to
    ``sigma[1]`` cells. A batch SOM has no learning rate and no random order, so with a seeded
    training sample the result is reproducible.

    Parameters
    ----------
    points : numpy.ndarray
        (n, d) library coordinates in the joint frame, d = 2 per projection.
    lattice : numpy.ndarray
        (k, 2) ``(row, col)`` of each cell.
    epochs : int
        Number of passes.
    sigma : tuple of float
        Kernel width at the first and last epoch, in cells.
    train_n : int
        Size of the seeded random sample the map is trained on.
    seed : int
        Random seed of the sample.

    Returns
    -------
    numpy.ndarray
        (k, d) weights, one per cell.
    """
    rng = np.random.default_rng(seed)
    sample = points[rng.choice(len(points), size=min(train_n, len(points)), replace=False)]
    lattice = np.asarray(lattice, dtype=float)
    k = len(lattice)
    d2 = ((lattice[:, None, :] - lattice[None, :, :]) ** 2).sum(-1)
    span = np.maximum(np.ptp(lattice, axis=0), 1.0)
    pos = 2.0 * (lattice - lattice.min(axis=0)) / span - 1.0  # (row, col) in [-1, 1]
    mean = sample.mean(axis=0)
    _, sv, vt = np.linalg.svd(sample - mean, full_matrices=False)
    comps = vt[:2] * (sv[:2, None] / np.sqrt(len(sample)))  # principal axes scaled to one std
    comps = comps * np.sign(comps[np.arange(2), np.abs(comps).argmax(axis=1)])[:, None]
    weights = mean + 2.0 * (pos[:, [1]] * comps[[0]] + (-pos[:, [0]]) * comps[[1]])
    for e in range(epochs):
        s = sigma[0] * (sigma[1] / sigma[0]) ** (e / max(epochs - 1, 1))
        kernel = np.exp(-d2 / (2.0 * s * s))
        best = cKDTree(weights).query(sample)[1]
        count = np.bincount(best, minlength=k).astype(float)
        sums = np.stack(
            [np.bincount(best, weights=sample[:, j], minlength=k) for j in range(sample.shape[1])],
            axis=1,
        )
        den = kernel @ count
        new = (kernel @ sums) / np.maximum(den, 1e-12)[:, None]
        weights = np.where(den[:, None] > 0, new, weights)
    return weights


def som_quality(weights, lattice, points, n=100_000, seed=0):
    """Quantization and topographic error of a map on a sample of the library.

    Quantization error is the mean distance from a compound to its best cell's weight. Topographic
    error is the share of compounds whose two best cells are not neighbours on the lattice
    (distance above 1.5 cells, so diagonal neighbours count as neighbours).

    Returns
    -------
    dict
        ``quantization_error``, ``topographic_error`` and ``empty_cells`` (cells that are nobody's
        best cell on the sample).
    """
    rng = np.random.default_rng(seed)
    sample = points[rng.choice(len(points), size=min(n, len(points)), replace=False)]
    dist, idx = cKDTree(weights).query(sample, k=2)
    lat = np.asarray(lattice, dtype=float)
    gap = np.hypot(*(lat[idx[:, 0]] - lat[idx[:, 1]]).T)
    return {
        "quantization_error": float(dist[:, 0].mean()),
        "topographic_error": float((gap > 1.5).mean()),
        "empty_cells": int(len(weights) - len(np.unique(idx[:, 0]))),
    }


def cell_counts(weights, points):
    """Number of library compounds whose best cell is each cell."""
    best = cKDTree(weights).query(points)[1]
    return np.bincount(best, minlength=len(weights))


def closeness(weights, library, molecules):
    """Distance and closeness percentile of molecules to every cell.

    For each cell, the library's distances to its weight are sorted; a molecule's percentile is the
    share of library compounds that are farther from the weight than it is (ties share, mid-rank).

    Parameters
    ----------
    weights : numpy.ndarray
        (k, d) cell weights.
    library : numpy.ndarray
        (n, d) library coordinates in the joint frame.
    molecules : numpy.ndarray
        (m, d) molecule coordinates in the same frame.

    Returns
    -------
    tuple of numpy.ndarray
        ``(distance, percentile)``, both ``(m, k)``; percentile in [0, 1].
    """
    n = len(library)
    dist = np.empty((len(molecules), len(weights)))
    pct = np.empty_like(dist)
    for j, w in enumerate(weights):
        lib_d = np.sort(np.linalg.norm(library - w, axis=1))
        d = np.linalg.norm(molecules - w, axis=1)
        left = np.searchsorted(lib_d, d, side="left")
        right = np.searchsorted(lib_d, d, side="right")
        dist[:, j] = d
        pct[:, j] = (n - 0.5 * (left + right)) / n
    return dist, pct


def rank_closeness(weights, molecules):
    """Closeness rank of every cell for each molecule, scaled to [0, 1].

    The cell nearest to the molecule gets 1 and the farthest 0 (ties share the mean rank), whatever the
    molecule's absolute distances. A molecule far from every library compound has a percentile near 0 in
    every cell (see :func:`closeness`) and so draws a flat terrain; its ordering of cells is still
    informative (tested against the chemistry of the cells' compounds), and this keeps exactly that ordering.

    Parameters
    ----------
    weights : numpy.ndarray
        (k, d) cell weights.
    molecules : numpy.ndarray
        (m, d) molecule coordinates in the same joint frame.

    Returns
    -------
    numpy.ndarray
        ``(m, k)`` values in [0, 1].
    """
    dist = np.linalg.norm(molecules[:, None, :] - weights[None, :, :], axis=2)
    ranks = np.apply_along_axis(rankdata, 1, dist)
    return 1.0 - (ranks - 1.0) / (len(weights) - 1.0)

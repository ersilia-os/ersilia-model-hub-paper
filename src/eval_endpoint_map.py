"""Computation behind the E. coli endpoint map (step 12): top-N sets, overlap and a 2-D layout.

Everything here works on a plain compounds x endpoints score matrix, so it does not depend on any
earlier step's output apart from the matrix itself (step 07's parquet).
"""

import numpy as np
import pandas as pd


def topn_masks(matrix, n):
    """Boolean membership of each column's ``n`` highest-scoring compounds.

    The selection rule is the one in ``eval_correlations.topn_overlap_matrix`` (``argpartition`` on
    the negated scores, NaN-aware), so an overlap computed from these masks equals that function's.

    Parameters
    ----------
    matrix : pandas.DataFrame
        Compounds x endpoints scores.
    n : int
        Size of the top set.

    Returns
    -------
    masks : numpy.ndarray
        Boolean array, same shape as ``matrix``.
    ties : dict
        Column name -> number of compounds tied with the last member of the top set that were left
        out. A non-zero value means the top-``n`` set is not uniquely defined for that column.
    """
    values = matrix.to_numpy(dtype=np.float32, copy=False)
    n = min(n, values.shape[0])
    masks = np.zeros(values.shape, dtype=bool)
    ties = {}
    for j, name in enumerate(matrix.columns):
        col = values[:, j]
        finite = np.isfinite(col)
        if finite.all():
            idx = np.argpartition(-col, n - 1)[:n]
        else:
            where = np.flatnonzero(finite)
            k = min(n, where.shape[0])
            idx = where[np.argpartition(-col[where], k - 1)[:k]] if k else where[:0]
        masks[idx, j] = True
        if idx.size:
            threshold = col[idx].min()
            left_out = int((col == threshold).sum() - (col[idx] == threshold).sum())
            if left_out:
                ties[name] = left_out
    return masks, ties


def shared_counts(masks, labels):
    """Pairwise number of compounds two top sets have in common, as a labelled matrix."""
    m = masks.astype(np.float32)
    return pd.DataFrame(m.T @ m, index=labels, columns=labels)


def fraction_flagged(masks, flag):
    """Share of each top set whose compounds carry ``flag`` (a 0/1 vector over compounds).

    Compounds without a flag value (NaN) count as not flagged; the second return value is how many
    such compounds fall inside any top set, so a caller can report it.
    """
    flag = np.asarray(flag, dtype=float)
    missing = np.isnan(flag)
    hits = np.where(missing, 0.0, flag)
    share = (masks * hits[:, None]).sum(axis=0) / masks.sum(axis=0)
    return share, int((masks & missing[:, None]).sum())


def jaccard_distance(shared, n):
    """Distance ``1 - s / (2n - s)`` between two top-``n`` sets sharing ``s`` compounds."""
    s = np.asarray(shared, dtype=float)
    d = 1.0 - s / (2 * n - s)
    np.fill_diagonal(d, 0.0)
    return d


def classical_mds(distance, dims=2):
    """Classical multidimensional scaling (PCoA) of a distance matrix.

    Eigen-decomposition of the double-centred squared distances, keeping the ``dims`` largest
    eigenvalues. Deterministic: there is no random start. The sign of an eigenvector is arbitrary and
    can flip when a distance changes by a rounding error, so each axis is turned to make its
    largest-magnitude coordinate negative (the orientation of the 2026-12-07 figure); the map then keeps
    its orientation between runs.
    """
    d2 = np.asarray(distance, dtype=float) ** 2
    n = d2.shape[0]
    centring = np.eye(n) - 1.0 / n
    w, v = np.linalg.eigh(-0.5 * centring @ d2 @ centring)
    order = np.argsort(w)[::-1][:dims]
    xy = v[:, order] * np.sqrt(np.clip(w[order], 0, None))
    anchor = np.abs(xy).argmax(axis=0)
    return xy * -np.sign(xy[anchor, np.arange(xy.shape[1])])


def smacof_layout(distance, seed, dims=2, init="random"):
    """Metric MDS (SMACOF) from one start.

    Unlike :func:`classical_mds` this can depend on the seed: the algorithm only finds a local minimum
    of the stress, so different random starts can give different maps of the same distances.
    ``init="classical_mds"`` starts from the PCoA solution instead, which makes the result
    deterministic (the seed then only breaks ties).

    Returns
    -------
    xy : numpy.ndarray
        ``(n, dims)`` coordinates.
    stress : float
        Normalised stress of the solution (lower is a better fit).
    """
    from sklearn.manifold import MDS

    mds = MDS(
        n_components=dims,
        metric_mds=True,
        metric="precomputed",
        init=init,
        n_init=1,
        max_iter=1000,
        random_state=seed,
        normalized_stress=True,
    )
    xy = mds.fit_transform(np.asarray(distance, dtype=float))
    return xy, float(mds.stress_)


def align_layout(xy, reference):
    """``xy`` centred, scaled to unit norm and rotated or reflected onto ``reference``.

    A layout from MDS is only defined up to rotation and reflection, so two seeds can look different
    only because of how they are turned. This removes that, without changing any distance.
    """
    from scipy.linalg import orthogonal_procrustes

    def unit(a):
        a = np.asarray(a, dtype=float) - np.mean(a, axis=0)
        return a / np.linalg.norm(a)

    xy, reference = unit(xy), unit(reference)
    rotation, _ = orthogonal_procrustes(xy, reference)
    return xy @ rotation

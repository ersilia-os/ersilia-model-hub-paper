"""Exact top-k nearest-neighbour search over a streamed library, for steps x06 and x07.

The library (1,355,109 compounds) never sits in memory: it arrives in batches and each batch is
merged into a running top-k list per query. Distance and library index are packed into one uint64
key — the float32 distance's bit pattern in the high bits, the library index in the low 21 bits — so
one partition orders by distance and breaks ties by library index, exactly and reproducibly. The
bit pattern of a non-negative float32 sorts like the float itself, which is what makes this work.
"""

import numpy as np

METRICS = ("tanimoto", "cosine", "euclidean_z")

INDEX_BITS = 21  # 2**21 = 2,097,152 > 1,355,109 library compounds
INDEX_MASK = np.uint64((1 << INDEX_BITS) - 1)
EMPTY_KEY = np.uint64(np.iinfo(np.uint64).max)
#: Library index written for a neighbour slot that could not be filled.
MISSING_INDEX = np.iinfo(np.uint32).max
#: Mantissa bits of float32 distances ignored when ranking (see :func:`pack`).
DISTANCE_DROP_BITS = 8
DISTANCE_MASK = 0xFFFFFFFF ^ ((1 << DISTANCE_DROP_BITS) - 1)
#: Rows per block when packing or unpacking neighbour lists (bounds the temporary bit arrays).
ROW_BLOCK = 500


def sample_queries(n_library: int, n: int, seed: int) -> np.ndarray:
    """Draw ``n`` distinct library row indices, sorted, reproducibly from ``seed``."""
    rng = np.random.default_rng(seed)
    return np.sort(rng.choice(n_library, size=n, replace=False))


class Transform:
    """Per-metric preprocessing, fitted on the query matrix and applied to every library batch.

    ``euclidean_z`` scales each column with the query sample's mean and standard deviation (a
    random sample of the library, so an unbiased estimate); constant columns are set to zero.
    ``cosine`` scales rows to unit length. ``tanimoto`` expects non-negative values (bits or counts)
    and leaves them as they are.
    """

    def __init__(self, metric: str):
        if metric not in METRICS:
            raise ValueError(f"unknown metric {metric!r}; expected one of {METRICS}")
        self.metric = metric
        self.qc = {}

    def fit(self, Q: np.ndarray) -> "Transform":
        if self.metric == "euclidean_z":
            finite = np.isfinite(Q).all(axis=1)
            self.mean = Q[finite].mean(axis=0, dtype=np.float64).astype(np.float32)
            std = Q[finite].std(axis=0, dtype=np.float64)
            self.constant = std == 0
            self.std = np.where(self.constant, 1.0, std).astype(np.float32)
            self.qc["constant_columns"] = int(self.constant.sum())
        return self

    def apply(self, X: np.ndarray) -> np.ndarray:
        if self.metric == "euclidean_z":
            X = (X - self.mean) / self.std
            X[:, self.constant] = 0.0
            return X
        if self.metric == "cosine":
            norm = np.linalg.norm(X, axis=1, keepdims=True)
            return X / np.where(norm == 0, 1.0, norm)
        return X


def distances(Q: np.ndarray, X: np.ndarray, metric: str, q_sq=None) -> np.ndarray:
    """Distance matrix (len(Q) x len(X), float32, non-negative) between transformed rows."""
    G = Q @ X.T
    if metric == "cosine":
        D = 1.0 - G
    elif metric == "tanimoto":
        # Continuous (count) Tanimoto, q.x / (|q|^2 + |x|^2 - q.x): equal to the usual Tanimoto on
        # 0/1 bits, and computable with matrix products for count fingerprints. Not RDKit's
        # min/max count similarity, which would need an element-wise pass over every pair.
        q2 = (Q * Q).sum(axis=1)[:, None] if q_sq is None else q_sq[:, None]
        union = q2 + (X * X).sum(axis=1)[None, :] - G
        # Two empty fingerprints are identical (distance 0).
        D = np.where(union > 0, 1.0 - G / np.where(union > 0, union, 1.0), 0.0)
        D[np.isnan(union)] = np.nan  # keep missing values missing (NaN > 0 is False above)
    else:  # euclidean_z
        q2 = (Q * Q).sum(axis=1) if q_sq is None else q_sq
        D = q2[:, None] + (X * X).sum(axis=1)[None, :] - 2.0 * G
        np.sqrt(np.maximum(D, 0.0, out=D), out=D)
    D = D.astype(np.float32, copy=False)
    np.maximum(D, 0.0, out=D)  # rounding can leave tiny negatives; the key needs D >= 0
    return D


def pack(D: np.ndarray, idx: np.ndarray) -> np.ndarray:
    """Pack distances (float32 >= 0, NaN treated as +inf) and library indices into sortable keys."""
    D = np.where(np.isnan(D), np.float32(np.inf), D).astype(np.float32, copy=False)
    # Dropping the lowest mantissa bits (~5 significant digits kept, more than the float16 written to
    # disk) makes distances that differ only by float32 rounding tie, so duplicates and near-equal
    # neighbours are ordered by library index rather than by BLAS rounding, which depends on batch
    # layout. Infinity has an all-zero mantissa and is unchanged.
    bits = (D.view(np.uint32) & np.uint32(DISTANCE_MASK)).astype(np.uint64)
    return (bits << np.uint64(INDEX_BITS)) | idx.astype(np.uint64)


def unpack(keys: np.ndarray):
    """Inverse of :func:`pack`: ``(distances float32, library indices uint32)``; empty slots give
    ``inf`` and :data:`MISSING_INDEX`."""
    empty = keys == EMPTY_KEY
    idx = (keys & INDEX_MASK).astype(np.uint32)
    D = (keys >> np.uint64(INDEX_BITS)).astype(np.uint32).view(np.float32)
    idx[empty] = MISSING_INDEX
    D = np.where(empty, np.float32(np.inf), D)
    return D, idx


def pack_indices(idx: np.ndarray) -> np.ndarray:
    """Pack a 2-D array of library indices (< 2**21, or MISSING_INDEX) into 21 bits each.

    Rank order is kept, and every row has the same byte length, so single rows can be decoded
    from a memory-mapped file. Saves 34% over uint32; random indices barely compress further.
    MISSING_INDEX is written as 2**21 - 1, which is not a library index.
    """
    n, k = idx.shape
    out = np.empty((n, -(-k * INDEX_BITS // 8)), dtype=np.uint8)
    shifts = np.arange(INDEX_BITS, dtype=np.uint32)
    for s in range(0, n, ROW_BLOCK):  # blocks keep the bit expansion (21 bytes per index) small
        block = idx[s : s + ROW_BLOCK]
        block = np.where(block == MISSING_INDEX, np.uint32(INDEX_MASK), block).astype(np.uint32)
        bits = ((block[:, :, None] >> shifts) & 1).astype(np.uint8)
        out[s : s + ROW_BLOCK] = np.packbits(bits.reshape(len(block), -1), axis=1)
    return out


def unpack_indices(packed: np.ndarray, k: int) -> np.ndarray:
    """Inverse of :func:`pack_indices` for any block of rows; returns uint32, rows x k."""
    n = packed.shape[0]
    out = np.empty((n, k), dtype=np.uint32)
    weights = np.uint32(1) << np.arange(INDEX_BITS, dtype=np.uint32)
    for s in range(0, n, ROW_BLOCK):
        block = np.asarray(packed[s : s + ROW_BLOCK])
        bits = np.unpackbits(block, axis=1, count=k * INDEX_BITS).reshape(len(block), k, INDEX_BITS)
        out[s : s + ROW_BLOCK] = bits @ weights.astype(np.uint32)
    out[out == np.uint32(INDEX_MASK)] = MISSING_INDEX
    return out


def query_overlaps(lists: list, k_levels, n_library: int) -> np.ndarray:
    """Shared-neighbour counts between models, for every query and neighbour-list depth.

    Parameters
    ----------
    lists : list of numpy.ndarray
        One uint32 array per model, all ``n_queries x k`` (rank order), same queries in the same order.
    k_levels : sequence of int
        Depths to compare at; each must be <= k.
    n_library : int
        Library size (column count of the per-query incidence matrix).

    Returns
    -------
    numpy.ndarray
        ``n_queries x n_levels x n_models x n_models`` int32: ``|top-k(A) ∩ top-k(B)|``. Empty
        slots (``MISSING_INDEX``) never match.
    """
    from scipy import sparse

    n_models, n_q = len(lists), lists[0].shape[0]
    out = np.zeros((n_q, len(k_levels), n_models, n_models), dtype=np.int32)
    for q in range(n_q):
        for li, k in enumerate(k_levels):
            cols = np.concatenate([L[q, :k] for L in lists]).astype(np.int64)
            rows = np.repeat(np.arange(n_models), k)
            keep = cols != MISSING_INDEX
            A = sparse.csr_matrix((np.ones(int(keep.sum()), dtype=np.int32), (rows[keep], cols[keep])),
                                  shape=(n_models, n_library))
            out[q, li] = (A @ A.T).toarray()
    return out


class TopK:
    """Running exact top-k per query over library batches (ties broken by lower library index)."""

    def __init__(self, n_queries: int, k: int):
        self.k = k
        self.keys = np.full((n_queries, k), EMPTY_KEY, dtype=np.uint64)

    def update(self, rows: slice, D: np.ndarray, lib_idx: np.ndarray) -> None:
        """Merge a block of distances (queries ``rows`` x batch) into the running lists.

        Only candidates at or below a query's current k-th distance can enter its list. They are
        found with one float comparison and only they are packed and partitioned; once the lists
        fill up that is ~k / (compounds seen) of the batch, so most of the batch is never sorted.
        The result is identical to merging the whole batch.
        """
        cur = self.keys[rows]
        worst = cur.max(axis=1)
        full = worst != EMPTY_KEY
        cutoff = np.full(len(cur), np.inf, dtype=np.float32)  # lists not yet full accept anything
        cutoff[full] = (worst[full] >> np.uint64(INDEX_BITS)).astype(np.uint32).view(np.float32)
        Dk = np.where(np.isnan(D), np.float32(np.inf), D).astype(np.float32, copy=False)
        Dk = (Dk.view(np.uint32) & np.uint32(DISTANCE_MASK)).view(np.float32)  # as ranked in pack()
        r, c = np.nonzero(Dk <= cutoff[:, None])  # row-major: grouped by row, ascending column
        if len(r) == 0:
            return
        counts = np.bincount(r, minlength=len(cur))
        pos = np.arange(len(r)) - np.repeat(np.cumsum(counts) - counts, counts)
        cand = np.full((len(cur), int(counts.max())), EMPTY_KEY, dtype=np.uint64)
        cand[r, pos] = pack(Dk[r, c], lib_idx[c])
        merged = np.concatenate([cur, cand], axis=1)
        merged.partition(self.k - 1, axis=1)
        self.keys[rows] = merged[:, : self.k]

    def result(self):
        """Sorted neighbour lists: ``(distances float32, library indices uint32)``, n_queries x k."""
        self.keys.sort(axis=1)
        return unpack(self.keys)

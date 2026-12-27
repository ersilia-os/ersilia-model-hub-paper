"""Endpoints atlas, terrain — turn a molecule's endpoint values into a continuous landscape.

A molecule gives one value per endpoint (its percentile against the reference library, or its
deviation from the average molecule). Each value sits at the centre of its endpoint's cell; the
landscape is the Gaussian-weighted average of those values (normalised convolution, so endpoints
without a value do not pull it towards zero). The same smoothing is used for every molecule so maps
are comparable.

Relief follows the molecular-map session: a global soft logistic stretch (fitted once, on the 2nd to
98th percentile of all smoothed fields, so no plateaus and one contrast for all molecules), a
multi-hue palette from violet through teal, lime and orange to a saturated magenta at the highest
summits, and a three-direction soft-light hillshade that leaves flat ground at its exact palette
colour.

Depends on numpy / scipy / matplotlib, on plotting_colors for the terrain colours and on the palette
saturation in ``default.py``.
"""

import numpy as np
from matplotlib.colors import LinearSegmentedColormap, to_rgb
from scipy.ndimage import distance_transform_edt, find_objects, gaussian_filter

from default import ATLAS_TERRAIN_SATURATION
from plotting_colors import ATLAS_TERRAIN_STOPS

#: Terrain colour stops: ATLAS_TERRAIN_STOPS in src/plotting_colors.py.
PALETTE_STOPS = ATLAS_TERRAIN_STOPS
# 4096 steps, not 512: with fewer, the short magenta-to-white ramp showed concentric colour bands with
# jagged edges (checked on 214 molecules, 2026-11-30). Jittering the bump centres or blurring the
# field were tried and rejected: no measurable gain across molecules, and blurring dims the peaks.


def _desaturated(colour, saturation):
    """``colour`` moved ``1 - saturation`` of the way to its own luminance grey."""
    rgb = np.array(to_rgb(colour))
    grey = rgb @ np.array([0.299, 0.587, 0.114])
    return tuple(grey + (rgb - grey) * saturation)


TERRAIN_CMAP = LinearSegmentedColormap.from_list(
    "terrain_atlas",
    [(t, _desaturated(c, ATLAS_TERRAIN_SATURATION)) for t, c in PALETTE_STOPS],
    N=4096,
)


def _shape(grid):
    """``(rows, cols)`` from a grid side or a ``(rows, cols)`` pair."""
    return (grid, grid) if np.isscalar(grid) else tuple(grid)


def terrain_field(layout, values, grid, res, sigma):
    """Smooth endpoint values into a ``(rows*res, cols*res)`` field.

    Parameters
    ----------
    layout : pandas.DataFrame
        ``endpoint``, ``row``, ``col``.
    values : pandas.Series
        value per endpoint id (NaN = no value, left out of the average).
    grid : int or tuple of int
        Grid side, or ``(rows, cols)``.
    res : int
        Fine-raster pixels per cell.
    sigma : float
        Gaussian scale in cells.
    """
    nr, nc = _shape(grid)
    num = np.zeros((nr * res, nc * res))
    den = np.zeros((nr * res, nc * res))
    for e, r, c in zip(layout["endpoint"], layout["row"], layout["col"]):
        v = values.get(e, np.nan)
        if np.isfinite(v):
            y, x = int((r + 0.5) * res), int((c + 0.5) * res)
            num[y, x] = v
            den[y, x] = 1.0
    s = sigma * res
    return gaussian_filter(num, s, mode="constant") / np.maximum(
        gaussian_filter(den, s, mode="constant"), 1e-12
    )


def terrain_field_soft(layout, values, grid, res, sigma, p, neutral):
    """Tail-preserving landscape: a soft maximum of the hills and of the pits around each endpoint.

    A plain Gaussian average flattens isolated extremes: an endpoint at the 100th percentile next
    to median neighbours shows as only mildly high. Here every endpoint is a Gaussian bump of its
    deviation from ``neutral``; the landscape is ``neutral`` plus the p-norm of the positive bumps
    minus the p-norm of the negative ones. At an endpoint's own cell the field is (almost) its value,
    so high percentiles stay strong; where bumps overlap the p-norm (p = 3) blends them smoothly,
    unlike a hard maximum, which leaves angular ridges.

    Parameters
    ----------
    layout : pandas.DataFrame
        ``endpoint``, ``row``, ``col``.
    values : pandas.Series
        value per endpoint id (NaN = no value, ignored).
    grid : int or tuple of int
        Grid side, or ``(rows, cols)``.
    res : int
        Fine-raster pixels per cell.
    sigma : float
        Gaussian scale of each bump in cells.
    p : float
        Norm exponent; larger is closer to a hard maximum.
    neutral : float
        Value shown as flat ground (0.5 for percentiles, 0 for differences from the average).
    """
    nr, nc = _shape(grid)
    ay = (np.arange(nr * res) + 0.5) / res
    ax = (np.arange(nc * res) + 0.5) / res
    pos = np.zeros((nr * res, nc * res))
    neg = np.zeros((nr * res, nc * res))
    for e, r, c in zip(layout["endpoint"], layout["row"], layout["col"]):
        v = values.get(e, np.nan)
        if not np.isfinite(v) or v == neutral:
            continue
        gy = np.exp(-p * (ay - (r + 0.5)) ** 2 / (2 * sigma**2))
        gx = np.exp(-p * (ax - (c + 0.5)) ** 2 / (2 * sigma**2))
        bump = abs(v - neutral) ** p * np.outer(gy, gx)
        if v > neutral:
            pos += bump
        else:
            neg += bump
    return neutral + pos ** (1.0 / p) - neg ** (1.0 / p)


def tile_kernels(label, res, sigma, p, reach=3.0):
    """Hill profile of every tile, computed once and reused for every molecule.

    A tile is a region of the map (a pixel label raster); its hill is flat over the whole region and
    falls off outside it as ``exp(-p d^2 / (2 sigma^2))`` with ``d`` the distance (cells) to the region.
    A one-cell tile therefore gives the bump of the older cell-based atlas, and a larger tile a plateau
    of its own shape.

    Parameters
    ----------
    label : numpy.ndarray
        Integer raster of tile indices, -1 outside every tile.
    res : int
        Pixels per cell of ``label``.
    sigma : float or array-like
        Gaussian scale in cells, one for all tiles or one per tile index.
    p : float
        Norm exponent (as in :func:`terrain_field_soft`).
    reach : float
        The profile is cut off at ``reach`` sigmas from the region.

    Returns
    -------
    list
        One entry per tile index ``0 .. label.max()``: ``(y0, y1, x0, x1, profile)`` or None for a
        tile with no pixels.
    """
    n = int(label.max()) + 1
    sig = np.broadcast_to(np.asarray(sigma, dtype=float), (n,))
    pad = int(np.ceil(reach * sig.max() * res))
    sy, sx = label.shape
    out = [None] * n
    # ``find_objects`` numbers labels from 1, so tile i (label i) is entry i of ``label + 1`` (label -1 is 0).
    objs = find_objects(label + 1)
    for i in range(int(label.max()) + 1):
        sl = objs[i] if i < len(objs) else None
        if sl is None:
            continue
        y0, y1 = max(sl[0].start - pad, 0), min(sl[0].stop + pad, sy)
        x0, x1 = max(sl[1].start - pad, 0), min(sl[1].stop + pad, sx)
        inside = label[y0:y1, x0:x1] == i
        d = distance_transform_edt(~inside) / res
        profile = np.exp(-p * d**2 / (2.0 * sig[i] ** 2)).astype(np.float32)
        profile[d > reach * sig[i]] = 0.0
        out[i] = (y0, y1, x0, x1, profile)
    return out


def terrain_field_tiles(kernels, values, shape, neutral, p, cap=None, smooth_px=0.0):
    """Soft-maximum landscape of one molecule from precomputed tile hills.

    Same field as :func:`terrain_field_soft` (``neutral`` plus the p-norm of the positive hills minus
    the p-norm of the negative ones), with every tile's hill taken from :func:`tile_kernels`.

    Where several hills of similar height overlap, the p-norm adds them up and overshoots every one of
    them: a broad plateau of tiles at the 95th percentile then shows white blobs at the tile junctions
    (a grid-like pattern, user, 2026-12-05). With ``cap`` the deviation is limited to the highest nearby
    tile (``max_i |v_i - neutral| * hill_i ** cap``), so agreeing neighbours merge into a smooth plateau
    while isolated peaks and steep contrasts keep the sharpness of the p-norm.

    Parameters
    ----------
    kernels : list
        From :func:`tile_kernels`.
    values : array-like
        Value per tile, in tile-index order (NaN = no value, ignored).
    shape : tuple of int
        ``(rows * res, cols * res)`` of the raster the kernels were built on.
    neutral : float
        Value shown as flat ground.
    p : float
        Norm exponent.
    cap : float, optional
        Exponent of the hill in the limit above; None keeps the plain p-norm field.
    smooth_px : float
        Gaussian scale in pixels that removes the crease where the limit takes over (0 = none).
    """
    pos = np.zeros(shape, dtype=np.float32)
    neg = np.zeros(shape, dtype=np.float32)
    lim_pos = np.zeros(shape, dtype=np.float32)
    lim_neg = np.zeros(shape, dtype=np.float32)
    for k, v in zip(kernels, values):
        if k is None or not np.isfinite(v) or v == neutral:
            continue
        y0, y1, x0, x1, prof = k
        d = abs(v - neutral)
        up = v > neutral
        target, lim = (pos, lim_pos) if up else (neg, lim_neg)
        target[y0:y1, x0:x1] += (d**p) * prof
        if cap is not None:
            np.maximum(lim[y0:y1, x0:x1], d * prof**cap, out=lim[y0:y1, x0:x1])
    up, down = pos ** (1.0 / p), neg ** (1.0 / p)
    if cap is not None:
        up, down = np.minimum(up, lim_pos), np.minimum(down, lim_neg)
    field = neutral + up - down
    if cap is not None and smooth_px > 0:
        field = gaussian_filter(field, smooth_px)
    return field


def terrain_field_average(
    label_tile, label_province, values, res, sigma, neutral, stride=4
):
    """Province-bounded Gaussian average of tile values: the only smoothing of the map (user, 2026-12-16).

    Every pixel shows the Gaussian-weighted mean of the values of the pixels of its own province around
    it (normalised convolution: pixels of other provinces, the sea and tiles without a value get no
    weight, so borders stay sharp and empty tiles do not pull towards ``neutral``). A tile weighs by
    its area. Computed on every ``stride``-th pixel and upsampled linearly, which is exact to well
    under one percentile point at widths of a cell or more.

    Parameters
    ----------
    label_tile, label_province : numpy.ndarray
        Fine rasters of tile and province indices (-1 = none).
    values : numpy.ndarray
        One value per tile index (NaN = no value).
    res : int
        Pixels per grid cell of the fine rasters.
    sigma : float or numpy.ndarray
        Width in grid cells, or one width per province index.
    neutral : float
        Value of pixels with no province or no valued neighbour.
    stride : int
        Subsampling of the convolution.

    Returns
    -------
    numpy.ndarray
        Field of the shape of ``label_tile``.
    """
    from scipy.ndimage import zoom

    lab = label_tile[::stride, ::stride]
    prov = label_province[::stride, ::stride]
    v = np.asarray(values, float)
    pix = np.where(lab >= 0, v[np.clip(lab, 0, None)], np.nan)
    ok = np.isfinite(pix) & (prov >= 0)
    n_prov = int(label_province.max()) + 1
    widths = np.broadcast_to(np.asarray(sigma, float), (n_prov,))
    num = np.zeros(lab.shape)
    den = np.zeros(lab.shape)
    for p in range(n_prov):
        m = prov == p
        if not m.any():
            continue
        w = (ok & m).astype(float)
        s = widths[p] * res / stride
        num_p = gaussian_filter(np.where(w > 0, pix, 0.0) * w, s, mode="constant")
        den_p = gaussian_filter(w, s, mode="constant")
        num[m] = num_p[m]
        den[m] = den_p[m]
    shape = label_tile.shape
    factor = (shape[0] / lab.shape[0], shape[1] / lab.shape[1])
    # Upsample numerator and denominator (not their ratio) and restrict to the fine province mask.
    num_f = zoom(num, factor, order=1)[: shape[0], : shape[1]]
    den_f = zoom(den, factor, order=1)[: shape[0], : shape[1]]
    with np.errstate(invalid="ignore", divide="ignore"):
        field = num_f / den_f
    field = np.where((den_f > 1e-6) & (label_province >= 0), field, neutral)
    return field


def fit_stretch(samples):
    """Logistic centre and scale from pooled field values: 2nd percentile -> 0.05, 98th -> 0.95."""
    lo, mid, hi = np.percentile(samples, [2, 50, 98])
    return float(mid), float((hi - lo) / (2.0 * np.log(19.0)))


def stretch(field, centre, scale):
    """Soft logistic stretch of a field to (0, 1)."""
    return 1.0 / (1.0 + np.exp(-(field - centre) / scale))


def hillshade(z, azimuth_deg, altitude_deg=45.0, exaggeration=3.0, res=1):
    """Standard hillshade in [0, 1] of height ``z`` (slopes per cell, ``res`` pixels per cell)."""
    dy, dx = np.gradient(z * exaggeration * res)
    slope = np.arctan(np.hypot(dx, dy))
    aspect = np.arctan2(-dx, dy)
    az, alt = np.radians(360.0 - azimuth_deg + 90.0), np.radians(altitude_deg)
    shade = np.sin(alt) * np.cos(slope) + np.cos(alt) * np.sin(slope) * np.cos(
        az - aspect
    )
    return np.clip(shade, 0.0, 1.0)


def relief_rgb(t, res, strength=1.3):
    """Palette colours of the stretched field ``t`` lit by three soft-light directions.

    Flat ground keeps its exact palette colour; slopes facing the lights are warmed, the others
    shaded.
    """
    base = TERRAIN_CMAP(t)[..., :3]
    flat = np.sin(np.radians(45.0))
    shade = np.mean([hillshade(t, az, res=res) for az in (315.0, 45.0, 180.0)], axis=0)
    s = np.clip(0.5 + strength * (shade - flat), 0.0, 1.0)[..., None]
    lit = np.where(
        s < 0.5,
        2 * base * s + base**2 * (1 - 2 * s),
        2 * base * (1 - s) + np.sqrt(base) * (2 * s - 1),
    )
    return np.clip(lit, 0.0, 1.0)

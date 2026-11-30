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

Depends only on numpy / scipy / matplotlib.
"""

import numpy as np
from matplotlib.colors import LinearSegmentedColormap
from scipy.ndimage import gaussian_filter

#: Violet -> blue -> teal -> lime -> yellow -> orange -> red -> magenta -> white. White is reached at
#: 0.975 on the stretched scale, just where the highest values peak (a 100th-percentile endpoint
#: sits at about 0.96-0.97), so only the true summits glow pale while high ground stays vivid magenta
#: (user decision, 2026-11-30: a magenta-only top lost the summit landmark that the white gave).
PALETTE_STOPS = [
    (0.00, "#4B2C99"),
    (0.14, "#2F55D4"),
    (0.28, "#1FA2D8"),
    (0.42, "#25C6A5"),
    (0.55, "#9BD94A"),
    (0.66, "#F5E050"),
    (0.78, "#F59E2E"),
    (0.88, "#E8472E"),
    (0.95, "#D6249F"),
    (0.975, "#FFFFFF"),
    (1.00, "#FFFFFF"),
]
# 4096 steps, not 512: with fewer, the short magenta-to-white ramp showed concentric colour bands with
# jagged edges (checked on 214 molecules, 2026-11-30). Jittering the bump centres or blurring the
# field were tried and rejected: no measurable gain across molecules, and blurring dims the peaks.
TERRAIN_CMAP = LinearSegmentedColormap.from_list("terrain_atlas", PALETTE_STOPS, N=4096)


def terrain_field(layout, values, grid, res, sigma):
    """Smooth endpoint values into a ``(grid*res, grid*res)`` field.

    Parameters
    ----------
    layout : pandas.DataFrame
        ``endpoint``, ``row``, ``col``.
    values : pandas.Series
        value per endpoint id (NaN = no value, left out of the average).
    grid, res : int
        Grid side and fine-raster pixels per cell.
    sigma : float
        Gaussian scale in cells.
    """
    size = grid * res
    num = np.zeros((size, size))
    den = np.zeros((size, size))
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
    grid, res : int
        Grid side and fine-raster pixels per cell.
    sigma : float
        Gaussian scale of each bump in cells.
    p : float
        Norm exponent; larger is closer to a hard maximum.
    neutral : float
        Value shown as flat ground (0.5 for percentiles, 0 for differences from the average).
    """
    size = grid * res
    ax = (np.arange(size) + 0.5) / res
    pos = np.zeros((size, size))
    neg = np.zeros((size, size))
    for e, r, c in zip(layout["endpoint"], layout["row"], layout["col"]):
        v = values.get(e, np.nan)
        if not np.isfinite(v) or v == neutral:
            continue
        gy = np.exp(-p * (ax - (r + 0.5)) ** 2 / (2 * sigma**2))
        gx = np.exp(-p * (ax - (c + 0.5)) ** 2 / (2 * sigma**2))
        bump = abs(v - neutral) ** p * np.outer(gy, gx)
        if v > neutral:
            pos += bump
        else:
            neg += bump
    return neutral + pos ** (1.0 / p) - neg ** (1.0 / p)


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

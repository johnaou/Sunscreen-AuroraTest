"""Grid -> station points: bilinear interpolation, computed once, applied many times.

Every gridded model in the benchmark (Aurora, AIFS, WeatherNext, ...) ends the
same way: its 10 m u and v fields are interpolated to the 66 station locations
and written as point forecasts (see bench.py). This module is that last step.

The weights depend only on the grid and the stations, so they are computed once
per run and applied to every forecast step as a cheap gather and weighted sum.

Interpolate the COMPONENTS u and v, never speed and direction. Direction wraps
at 360 and speed is not linear in the components, so interpolating them
directly gives nonsense between cells with different directions.

Pure numpy; no torch, no model.
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np


@dataclass(frozen=True)
class PointWeights:
    """For each point: the four surrounding cells and their bilinear weights."""
    iy0: np.ndarray
    iy1: np.ndarray
    ix0: np.ndarray
    ix1: np.ndarray
    wy: np.ndarray  # weight of row iy1 (0 -> all iy0, 1 -> all iy1)
    wx: np.ndarray  # weight of column ix1

    def apply(self, field: np.ndarray) -> np.ndarray:
        """(H, W) field -> (N,) values at the points."""
        f00 = field[self.iy0, self.ix0]
        f01 = field[self.iy0, self.ix1]
        f10 = field[self.iy1, self.ix0]
        f11 = field[self.iy1, self.ix1]
        top = f00 * (1 - self.wx) + f01 * self.wx
        bot = f10 * (1 - self.wx) + f11 * self.wx
        return top * (1 - self.wy) + bot * self.wy


def _bracket(axis: np.ndarray, values: np.ndarray):
    """Indices (i0, i1) and weight w of `values` on a monotonic 1-D `axis`.

    Works for ascending or descending axes: ERA5 latitude DEScends from +90,
    and an ascending-only searchsorted would silently pick the wrong rows.
    """
    asc = axis[0] < axis[-1]
    a = axis if asc else axis[::-1]
    if np.any(values < a[0]) or np.any(values > a[-1]):
        raise ValueError(f"points outside the grid axis range [{a[0]}, {a[-1]}]")
    j1 = np.clip(np.searchsorted(a, values, side="right"), 1, len(a) - 1)
    j0 = j1 - 1
    w = (values - a[j0]) / (a[j1] - a[j0])
    if not asc:  # map back to indices on the original (descending) axis
        n = len(axis) - 1
        j0, j1 = n - j0, n - j1
    return j0, j1, w


def bilinear_weights(lat: np.ndarray, lon360: np.ndarray,
                     pt_lat, pt_lon) -> PointWeights:
    """Weights for points (signed longitudes) on a regular lat/lon grid (0..360 lon).

    Longitude is periodic: a point between the last column (359.75) and 0 is
    interpolated across the seam. NorCal never hits it, but a wrong answer there
    would be silent, so it is handled rather than assumed away.
    """
    pt_lat = np.asarray(pt_lat, dtype=float)
    pt_lon = np.asarray(pt_lon, dtype=float) % 360.0
    lat = np.asarray(lat, dtype=float)
    lon360 = np.asarray(lon360, dtype=float)

    iy0, iy1, wy = _bracket(lat, pt_lat)

    # Extend the longitude axis by one wrapped column so the seam is a normal interval.
    step = lon360[1] - lon360[0]
    lon_ext = np.append(lon360, lon360[0] + 360.0)
    if not np.isclose(lon_ext[-1] - lon_ext[-2], step):
        raise ValueError("longitude axis is not a full, regular 0..360 circle")
    ix0, ix1, wx = _bracket(lon_ext, pt_lon)
    ix0, ix1 = ix0 % len(lon360), ix1 % len(lon360)

    return PointWeights(iy0, iy1, ix0, ix1, wy, wx)


def axis_weights(y_axis: np.ndarray, x_axis: np.ndarray, pt_y, pt_x) -> PointWeights:
    """Weights for points on any regular, NON-periodic grid with 1-D axes.

    For grids that are not global lat/lon: HRRR's Lambert conformal x/y in
    metres, or a regional lat/lon cut-out (signed longitudes, no seam).
    Either axis may ascend or descend.
    """
    iy0, iy1, wy = _bracket(np.asarray(y_axis, dtype=float), np.asarray(pt_y, dtype=float))
    ix0, ix1, wx = _bracket(np.asarray(x_axis, dtype=float), np.asarray(pt_x, dtype=float))
    return PointWeights(iy0, iy1, ix0, ix1, wy, wx)


@dataclass(frozen=True)
class TriangleWeights:
    """For each point: the three corners of its Delaunay triangle and their weights."""
    idx: np.ndarray  # (N, 3) indices into the flat field
    w: np.ndarray    # (N, 3) barycentric weights, rows sum to 1

    def apply(self, field: np.ndarray) -> np.ndarray:
        """(n_grid,) flat field -> (N,) values at the points."""
        return (np.asarray(field)[self.idx] * self.w).sum(axis=1)


def triangle_weights(grid_lat, grid_lon, pt_lat, pt_lon, margin_deg: float = 2.0) -> TriangleWeights:
    """Linear interpolation from SCATTERED grid points (e.g. AIFS's N320 reduced
    Gaussian grid, one flat array per field) to the points.

    Triangulates only the grid points within `margin_deg` of the points, in a
    local lon/lat plane (longitudes taken to (-180, 180], so the 0/360 seam
    cannot split the region). Exact for fields linear in lon/lat.
    """
    from scipy.spatial import Delaunay
    glat = np.asarray(grid_lat, float)
    glon = (np.asarray(grid_lon, float) + 180.0) % 360.0 - 180.0
    plat = np.asarray(pt_lat, float)
    plon = (np.asarray(pt_lon, float) + 180.0) % 360.0 - 180.0
    near = np.where((glat > plat.min() - margin_deg) & (glat < plat.max() + margin_deg)
                    & (glon > plon.min() - margin_deg) & (glon < plon.max() + margin_deg))[0]
    if len(near) < 3:
        raise ValueError("no grid points near the stations")
    tri = Delaunay(np.column_stack([glon[near], glat[near]]))
    pts = np.column_stack([plon, plat])
    simplex = tri.find_simplex(pts)
    if np.any(simplex < 0):
        raise ValueError("points outside the triangulated grid")
    T = tri.transform[simplex]                       # (N, 3, 2)
    b = np.einsum("nij,nj->ni", T[:, :2], pts - T[:, 2])
    w = np.column_stack([b, 1.0 - b.sum(axis=1)])
    return TriangleWeights(near[tri.simplices[simplex]], w)

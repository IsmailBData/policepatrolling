"""Score candidate locations: risk mass inside each circle, per time slot.

Vectorized version of the notebook's per-pixel loops (identical result,
including the integer scaling used by the MiniZinc model).
"""
from __future__ import annotations

import numpy as np

from .config import Config
from .geometry import cell_center_grids


def circle_sums(image: np.ndarray, centers, bounds, radius: float) -> list:
    """Sum of the raster values of the cells contained in each circle.

    Implements the article's G_i = {(p,q) | g_pq subset of c_i}: a cell counts
    only when it lies entirely inside the circle, which holds exactly when its
    farthest corner does. Cells straddling the boundary are excluded.

    centers: list of (lon, lat). Returns one scaled int per center,
    using the same scaling as the original pipeline:
    int(int(sum * 1e6) / 1e4).
    """
    LON, LAT = cell_center_grids(bounds, image.shape)
    n_rows, n_cols = image.shape
    lon_min, lon_max, lat_min, lat_max = bounds
    half_w = (lon_max - lon_min) / n_cols / 2
    half_h = (lat_max - lat_min) / n_rows / 2

    sums = []
    for lon, lat in centers:
        # distance from the circle center to the cell's farthest corner
        dx = np.abs(LON - lon) + half_w
        dy = np.abs(LAT - lat) + half_h
        mask = dx ** 2 + dy ** 2 <= radius ** 2
        s = float(image[mask].sum())
        sums.append(int(int(s * 10**6) / 10000))
    return sums


def points_matrix(frames: np.ndarray, centers, cfg: Config) -> list:
    """points[c][t] = scaled risk mass of candidate c during slot t.

    frames: (num_slots, size, size). Plain sum of the forecast entries inside
    each circle, as in Algorithm 4 of the article.
    """
    per_slot = []
    for image in frames:
        per_slot.append(circle_sums(image, centers, cfg.area.bounds, cfg.grid.circle_radius))
    # transpose: rows = candidates, columns = slots
    return [list(row) for row in np.array(per_slot).T]

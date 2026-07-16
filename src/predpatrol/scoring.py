"""Score candidate locations: risk mass inside each circle, per time slot.

Vectorized version of the notebook's per-pixel loops (identical result,
including the integer scaling used by the MiniZinc model).
"""
from __future__ import annotations

import numpy as np

from .config import Config
from .geometry import cell_center_grids


def filter_below_percentile(image: np.ndarray, percentile: float) -> np.ndarray:
    threshold = np.percentile(image, percentile)
    return np.where(image < threshold, 0, image)


def circle_sums(image: np.ndarray, centers, bounds, radius: float) -> list:
    """Sum of raster values whose cell center lies inside each circle.

    centers: list of (lon, lat). Returns one scaled int per center,
    using the same scaling as the original pipeline:
    int(int(sum * 1e6) / 1e4).
    """
    LON, LAT = cell_center_grids(bounds, image.shape)
    sums = []
    for lon, lat in centers:
        mask = (LAT - lat) ** 2 + (LON - lon) ** 2 < radius ** 2
        s = float(image[mask].sum())
        sums.append(int(int(s * 10**6) / 10000))
    return sums


def points_matrix(frames: np.ndarray, centers, cfg: Config) -> list:
    """points[c][t] = scaled risk mass of candidate c during slot t.

    frames: (num_slots, size, size). Each frame is filtered at the hotspot
    percentile before summing (low-risk background contributes 0).
    """
    per_slot = []
    for image in frames:
        filtered = filter_below_percentile(image, cfg.hotspots.threshold_percentile)
        per_slot.append(circle_sums(filtered, centers, cfg.area.bounds, cfg.grid.circle_radius))
    # transpose: rows = candidates, columns = slots
    return [list(row) for row in np.array(per_slot).T]

"""Turn predicted risk frames into candidate patrol locations.

For each frame: threshold at a percentile, split into connected components,
polygonize each component via a contour line, then keep every grid-circle
center whose circle intersects a hotspot polygon.
"""
from __future__ import annotations

import matplotlib
import matplotlib.pyplot as plt
import numpy as np
from scipy.ndimage import label
from shapely.geometry import Polygon

from .config import Config
from .geometry import create_circle


def feature_polygons(mask: np.ndarray, level: float, bounds) -> list:
    """Polygonize a boolean component mask via a matplotlib contour line."""
    fig = plt.figure()
    ax = fig.add_subplot()
    cs = ax.contour(mask.astype(float), levels=[level], extent=tuple(bounds), origin="upper")
    segs = cs.allsegs[0] if cs.allsegs else []
    plt.close(fig)
    polygons = []
    for verts in segs:
        if len(verts) >= 3:
            polygons.append(Polygon(verts))
    return polygons


def extract_hotspot_centers(
    frames: np.ndarray,
    grid_centers: list,
    cfg: Config,
    skip_slots=(),
) -> list:
    """Candidate patrol locations for one episode.

    frames: (num_slots, size, size) risk maps of the episode.
    grid_centers: (lon, lat) circle-grid centers covering the study area.
    skip_slots: slot indices whose (noisy) predictions are ignored.

    Returns unique (lon, lat) centers in discovery order.
    """
    selected, taken = [], set()
    for slot_idx, image in enumerate(frames):
        if slot_idx in skip_slots:
            continue
        threshold = np.percentile(image, cfg.hotspots.threshold_percentile)
        labeled, n_features = label(image > threshold)
        for j in range(1, n_features + 1):
            polys = feature_polygons(labeled == j, cfg.hotspots.contour_level, cfg.area.bounds)
            if not polys:
                continue
            polygon = polys[0]
            for center in grid_centers:
                if center in taken:
                    continue
                if polygon.intersects(create_circle(center, cfg.grid.circle_radius)):
                    taken.add(center)
                    selected.append(center)
    return selected

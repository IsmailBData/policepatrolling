"""City-wide candidate locations for the objective-free (satisfy) baseline."""
from __future__ import annotations

from pathlib import Path

from .config import Config
from .geometry import bounds_polygon, create_circle, generate_circle_grid


def city_candidate_centers(cfg: Config, root: Path = Path(".")) -> list:
    """(lon, lat) circle centers covering the city — the actual boundary
    shapefile when available, otherwise the bounding box."""
    _, _, grid_centers = generate_circle_grid(
        bounds_polygon(cfg.area.bounds), cfg.grid.circle_radius
    )
    shp = root / cfg.baseline.shapefile
    if not shp.exists():
        return grid_centers
    try:
        import geopandas as gpd
    except ImportError:
        print("[baseline] geopandas not installed — using bounding-box grid "
              "instead of the city shapefile (pip install -e '.[geo]')")
        return grid_centers

    city = gpd.read_file(shp)
    selected, taken = [], set()
    for geom in city.geometry:
        for center in grid_centers:
            if center not in taken and geom.intersects(
                create_circle(center, cfg.grid.circle_radius)
            ):
                taken.add(center)
                selected.append(center)
    return selected
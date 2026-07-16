"""Circle / polygon helpers shared by the whole pipeline."""
from __future__ import annotations

import numpy as np
from shapely.geometry import Point, Polygon


def create_circle(center, radius: float) -> Polygon:
    """center = (lon, lat)."""
    return Point(center).buffer(radius)


def bounds_polygon(bounds) -> Polygon:
    min_lon, max_lon, min_lat, max_lat = bounds
    return Polygon([
        (min_lon, min_lat),
        (max_lon, min_lat),
        (max_lon, max_lat),
        (min_lon, max_lat),
        (min_lon, min_lat),
    ])


def generate_circle_grid(polygon: Polygon, radius: float):
    """Tile the polygon's bounding box with touching circles of the given radius.

    Returns (all_circles, intersecting_circles, intersecting_centers) where
    centers are (lon, lat) tuples of circles that intersect the polygon.
    """
    minx, miny, maxx, maxy = polygon.bounds
    xs = np.arange(minx, maxx + 2 * radius, 2 * radius)
    ys = np.arange(miny, maxy + 2 * radius, 2 * radius)

    all_circles, hit_circles, hit_centers = [], [], []
    for xi in xs:
        for yi in ys:
            center = (xi, yi)
            circle = create_circle(center, radius)
            all_circles.append(circle)
            if polygon.intersects(circle):
                hit_circles.append(circle)
                hit_centers.append(center)
    return all_circles, hit_circles, hit_centers


def cell_center_grids(bounds, shape):
    """Longitude/latitude of every raster cell center for a frame of given shape.

    Returns (LON, LAT) meshgrids matching the image layout used everywhere in
    the project: row 0 is the northern edge (origin='upper').
    """
    n_rows, n_cols = shape
    lon_min, lon_max, lat_min, lat_max = bounds
    lon_edges = np.linspace(lon_min, lon_max, n_cols + 1)
    lat_edges = np.linspace(lat_max, lat_min, n_rows + 1)  # reversed: north first
    lon_mid = (lon_edges[:-1] + lon_edges[1:]) / 2
    lat_mid = (lat_edges[:-1] + lat_edges[1:]) / 2
    return np.meshgrid(lon_mid, lat_mid)

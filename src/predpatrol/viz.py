"""Diagnostic figures: hotspot maps and per-window patrol routes."""
from __future__ import annotations

from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np

from .config import Config
from .geometry import create_circle


def plot_hotspot_maps(frames, metas, crime_frames, centers, cfg: Config):
    """One row of risk maps (with real crimes) plus the selected circles."""
    n = len(frames)
    fig, axes = plt.subplots(1, n, figsize=(4 * n, 4))
    for ax, image, meta, crimes in zip(np.atleast_1d(axes), frames, metas, crime_frames):
        ax.imshow(image, extent=tuple(cfg.area.bounds), cmap="YlOrBr")
        if len(crimes.points):
            ax.scatter(crimes.points[:, 0], crimes.points[:, 1], s=2, color="black")
        for center in centers:
            circle = create_circle(center, cfg.grid.circle_radius)
            x, y = circle.exterior.xy
            ax.plot(x, y, color="blue", linewidth=0.5)
        ax.set_title(meta.title(), fontsize=8)
    fig.tight_layout()
    return fig


def plot_routes(frames, metas, crime_frames, windows, locations_map, cfg: Config):
    """One subplot per time window with vehicle routes over the risk map."""
    n = cfg.patrol.num_slots
    fig, axes = plt.subplots(n, 1, figsize=(8, 6 * n))
    for w, ax in enumerate(np.atleast_1d(axes)):
        image, meta, crimes = frames[w], metas[w], crime_frames[w]
        ax.imshow(image, extent=tuple(cfg.area.bounds))
        if len(crimes.points):
            ax.scatter(crimes.points[:, 0], crimes.points[:, 1], s=5, color="black")
            for (lon, lat), minute in zip(crimes.points, crimes.minutes):
                ax.text(lon, lat, str(minute), fontsize=7, ha="right", color="white")
        ax.set_title(f"{meta.title()} — window {w * cfg.patrol.slot_length}"
                     f"-{(w + 1) * cfg.patrol.slot_length - 1} min")

        for vehicle_id, info in windows.get(w, {}).items():
            lons, lats = [], []
            for loc, arr in zip(info["locations"], info["arrivals"]):
                lon, lat = locations_map[loc]
                lons.append(lon)
                lats.append(lat)
                circle = create_circle((lon, lat), cfg.grid.circle_radius)
                x, y = circle.exterior.xy
                ax.plot(x, y, color="blue", linewidth=0.5)
                ax.text(lon + 0.01, lat, str(arr), fontsize=8, ha="right", color="brown")
            if lons:
                ax.plot(lons, lats, marker="o", linewidth=2,
                        color=f"C{vehicle_id % 10}", label=f"Vehicle {vehicle_id}")
        if windows.get(w):
            ax.legend(loc="upper right", fontsize=8)
    fig.tight_layout()
    return fig


def save_episode_figures(plot_dir: Path, episode, frames, metas, crime_frames,
                         centers, windows, locations_map, cfg: Config):
    fig = plot_hotspot_maps(frames, metas, crime_frames, centers, cfg)
    fig.savefig(plot_dir / f"ep{episode:03d}_hotspots.png", dpi=120)
    plt.close(fig)

    fig = plot_routes(frames, metas, crime_frames, windows, locations_map, cfg)
    fig.savefig(plot_dir / f"ep{episode:03d}_routes.png", dpi=120)
    plt.close(fig)

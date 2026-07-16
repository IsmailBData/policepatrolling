"""Deterrence evaluation: how many real crimes fell inside a patrolled circle
while a vehicle was actually there."""
from __future__ import annotations

from dataclasses import dataclass, field

from shapely.geometry import Point

from .config import Config
from .geometry import create_circle


@dataclass
class EpisodeMetrics:
    episode: int
    n_candidates: int
    n_crimes: int
    deterred: int
    total_points: object = None      # solver objective, if reported
    per_window: list = field(default_factory=list)

    @property
    def deterrence_rate(self) -> float:
        return self.deterred / self.n_crimes if self.n_crimes else 0.0


def evaluate_episode(windows, locations_map, crime_frames, cfg: Config):
    """Count deterred crimes for one episode.

    windows: parse_solution() output — per-window vehicle visits with
             absolute (minute-of-day) arrival/departure times.
    locations_map: {location index (1-based, 1 = depot): (lon, lat)}.
    crime_frames: list of CrimeFrame, one per slot of the episode.

    A crime is deterred if it happened inside a visited location's circle
    between that visit's arrival and departure. Each crime counts once.
    """
    deterred_total = 0
    per_window = []

    for w, crimes in enumerate(crime_frames):
        counted = set()
        window_deterred = 0
        for info in windows.get(w, {}).values():
            for loc, arr, dep in zip(info["locations"], info["arrivals"], info["departures"]):
                circle = create_circle(locations_map[loc], cfg.grid.circle_radius)
                for (lon, lat), minute in zip(crimes.points, crimes.minutes):
                    if (lon, lat) in counted:
                        continue
                    if circle.contains(Point(lon, lat)) and arr <= minute <= dep:
                        counted.add((lon, lat))
                        window_deterred += 1
        per_window.append(window_deterred)
        deterred_total += window_deterred

    return deterred_total, per_window

"""MiniZinc interface: write .dzn instances, run the solver, parse routes."""
from __future__ import annotations

import re
import subprocess
from collections import defaultdict
from pathlib import Path

from .config import Config

_VEHICLE_RE = re.compile(
    r"Vehicle\s+(\d+)\s+Route:\s*\[([^\]]*)\]"
    r"\s*\|\s*Arrival Times:\s*\[([^\]]*)\]"
    r"\s*\|\s*Waiting Times:\s*\[([^\]]*)\]"
    r"\s*\|\s*Departure Times:\s*\[([^\]]*)\]",
    re.MULTILINE,
)


def travel_time_matrix(locations, travel_times: dict) -> list:
    """locations: list of (lon, lat), depot first. Times come from the
    precomputed dict keyed by ((lon1, lat1), (lon2, lat2))."""
    matrix = []
    for a in locations:
        row = []
        for b in locations:
            row.append(0 if a == b else travel_times[(a, b)])
        matrix.append(row)
    return matrix


def write_dzn(path, num_vehicles: int, travel_time, points, cfg: Config) -> None:
    """Instance file for solver/patrol_routing.mzn.

    travel_time: (L x L) matrix, depot = location 1.
    points: (L-1 x num_slots) matrix for customers 2..L.
    """
    num_locations = len(travel_time)
    service_time = [cfg.patrol.service_time] * num_locations
    service_time[0] = 1  # depot

    with open(path, "w") as f:
        f.write(f"num_locations = {num_locations};\n")
        f.write("depot = 1;\n")
        f.write(f"num_vehicles = {num_vehicles};\n")
        f.write(f"num_time_periods = {cfg.patrol.num_slots};\n")
        f.write(f"period_length = {cfg.patrol.slot_length};\n\n")

        f.write("LOCATIONS = 1..num_locations;\n")
        f.write("CUSTOMERS = 2..num_locations;\n\n")

        flat_tt = ", ".join(str(v) for row in travel_time for v in row)
        f.write(f"travel_time = array2d(LOCATIONS, LOCATIONS, [\n{flat_tt}]);\n\n")

        flat_points = ", ".join(str(v) for row in points for v in row)
        f.write(f"points = array2d(CUSTOMERS, 1..num_time_periods, [\n{flat_points}]);\n\n")

        f.write("service_time = [" + ", ".join(map(str, service_time)) + "];\n")


def solve(dzn_path, cfg: Config, root: Path = Path(".")) -> str:
    """Run MiniZinc on one instance and return its raw text output."""
    cmd = [
        "minizinc",
        "--solver", cfg.solver.name,
        "--time-limit", str(cfg.solver.time_limit_s * 1000),
        "-p", str(cfg.solver.processes),
        str(root / cfg.solver.model_file),
        str(dzn_path),
    ]
    result = subprocess.run(cmd, capture_output=True, text=True)
    if result.returncode != 0 and not result.stdout.strip():
        raise RuntimeError(f"MiniZinc failed:\n{result.stderr}")
    return result.stdout


def parse_solution(output: str, first_slot_number: int, cfg: Config):
    """Parse solver output into per-window visits with absolute times.

    first_slot_number: day-slot number (1..48) of the episode's first frame;
    it anchors the episode's offset within the day, so arrival/departure
    times become minutes-of-day comparable with crime timestamps.

    Returns (total_points, windows) where
    windows[w][vehicle_id] = {'locations': [...], 'arrivals': [...], 'departures': [...]}
    """
    episode_minutes = cfg.patrol.episode_minutes
    offset = ((first_slot_number - 1) // cfg.patrol.num_slots) * episode_minutes

    m = re.search(r"Total Points Collected:\s*(\d+)", output)
    total_points = int(m.group(1)) if m else None

    windows = defaultdict(dict)
    for m in _VEHICLE_RE.finditer(output):
        vehicle_id = int(m.group(1))
        route = [int(x) for x in m.group(2).split(",") if x.strip()]
        arrivals = [int(x) for x in m.group(3).split(",") if x.strip()]
        departures = [int(x) for x in m.group(5).split(",") if x.strip()]

        for loc, arr, dep in zip(route, arrivals, departures):
            w = arr // cfg.patrol.slot_length
            if w >= cfg.patrol.num_slots:
                continue
            entry = windows[w].setdefault(
                vehicle_id, {"locations": [], "arrivals": [], "departures": []}
            )
            entry["locations"].append(loc)
            entry["arrivals"].append(arr + offset)
            entry["departures"].append(dep + offset)

    return total_points, dict(windows)

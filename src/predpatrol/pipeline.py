"""Experiment orchestration: run one episode or a whole model/vehicle sweep."""
from __future__ import annotations

import json
from dataclasses import asdict
from pathlib import Path

from .baseline import city_candidate_centers
from .config import Config
from .data import Dataset, load_dataset
from .evaluation import EpisodeMetrics, evaluate_episode
from .geometry import bounds_polygon, generate_circle_grid
from .hotspots import extract_hotspot_centers
from .routing import parse_solution, solve, travel_time_matrix, write_dzn
from .scoring import points_matrix


def candidate_pool(cfg: Config, root: Path = Path(".")):
    """Locations the solver may choose from, per cfg.candidates.source.

    "city": the fixed circles covering Chicago (paper Algorithm 4) — the same
    set the satisfy baseline uses, so every strategy optimizes over identical
    locations. "hotspots": the full circle grid over the bounding box, from
    which each cycle then selects by percentile thresholding.
    """
    if cfg.candidates.source == "city":
        return city_candidate_centers(cfg, root=root)
    if cfg.candidates.source != "hotspots":
        raise ValueError(
            f"candidates.source must be 'city' or 'hotspots', got {cfg.candidates.source!r}"
        )
    _, _, grid_centers = generate_circle_grid(
        bounds_polygon(cfg.area.bounds), cfg.grid.circle_radius
    )
    return grid_centers


def run_episode(
    cfg: Config,
    dataset: Dataset,
    grid_centers,
    episode: int,
    num_vehicles: int,
    solver_output: str = None,
    work_dir: Path = Path("results/work"),
    root: Path = Path("."),
    plot_dir: Path = None,
):
    """Run one 3-hour episode end to end.

    If solver_output is given (cached run), the optimization step is skipped.
    Returns (EpisodeMetrics, solver_output).
    """
    n_slots = cfg.patrol.num_slots
    start = episode * n_slots
    frames = dataset.frames[start : start + n_slots]
    metas = dataset.meta[start : start + n_slots]
    crime_frames = [dataset.crimes_in_frame(m) for m in metas]
    n_crimes = sum(len(cf.minutes) for cf in crime_frames)

    if cfg.candidates.source == "city":
        # Fixed city-wide deployment locations: identical every cycle, so no
        # per-frame thresholding and no `exceptions` are involved.
        centers = list(grid_centers)
    else:
        skip_slots = cfg.exceptions.get(start, set())
        centers = extract_hotspot_centers(frames, grid_centers, cfg, skip_slots=skip_slots)

    # 1-based location indices; 1 = depot, then candidates in discovery order
    locations = [tuple(cfg.area.depot)] + centers
    locations_map = {i + 1: loc for i, loc in enumerate(locations)}

    if solver_output is None:
        points = points_matrix(frames, centers, cfg)
        matrix = travel_time_matrix(locations, dataset.travel_times)
        work_dir.mkdir(parents=True, exist_ok=True)
        dzn_path = work_dir / f"{cfg.model}_v{num_vehicles}_ep{episode:03d}.dzn"
        write_dzn(dzn_path, num_vehicles, matrix, points, cfg)
        solver_output = solve(dzn_path, cfg, root=root)

    total_points, windows = parse_solution(solver_output, metas[0].slot_number, cfg)
    deterred, per_window = evaluate_episode(windows, locations_map, crime_frames, cfg)

    if plot_dir is not None:
        from . import viz
        plot_dir.mkdir(parents=True, exist_ok=True)
        viz.save_episode_figures(
            plot_dir, episode, frames, metas, crime_frames,
            centers, windows, locations_map, cfg,
        )

    metrics = EpisodeMetrics(
        episode=episode,
        n_candidates=len(centers),
        n_crimes=n_crimes,
        deterred=deterred,
        total_points=total_points,
        per_window=per_window,
    )
    return metrics, solver_output


def run_experiment(
    cfg: Config,
    num_vehicles: int,
    cached_results: list = None,
    root: Path = Path("."),
    plot: bool = False,
    episodes: list = None,
):
    """Run all requested episodes for one (model, num_vehicles) pair.

    cached_results: optional list of raw solver-output strings indexed by
    episode (the legacy '<model><K>.json' format) — skips MiniZinc entirely.
    """
    dataset = load_dataset(cfg, root=root)

    grid_centers = candidate_pool(cfg, root=root)
    if cfg.candidates.source == "city":
        print(f"{len(grid_centers)} fixed deployment locations covering the city")

    n_available = len(dataset) // cfg.patrol.num_slots
    n_episodes = cfg.experiment.episodes or n_available
    n_episodes = min(n_episodes, n_available)
    episodes = episodes if episodes is not None else list(range(n_episodes))

    results_dir = root / cfg.experiment.results_dir
    results_dir.mkdir(parents=True, exist_ok=True)
    plot_dir = results_dir / "figures" / f"{cfg.model}_v{num_vehicles}" if plot else None

    all_metrics, solutions = [], {}
    total_deterred = total_crimes = 0

    for ep in episodes:
        cached = cached_results[ep] if cached_results and ep < len(cached_results) else None
        metrics, output = run_episode(
            cfg, dataset, grid_centers, ep, num_vehicles,
            solver_output=cached,
            work_dir=results_dir / "work",
            root=root,
            plot_dir=plot_dir,
        )
        all_metrics.append(metrics)
        solutions[ep] = output
        total_deterred += metrics.deterred
        total_crimes += metrics.n_crimes
        print(
            f"[{cfg.model} v={num_vehicles}] episode {ep:3d}  "
            f"candidates={metrics.n_candidates:3d}  crimes={metrics.n_crimes:4d}  "
            f"deterred={metrics.deterred:3d}  (cumulative {total_deterred}/{total_crimes})"
        )

    tag = f"{cfg.model}_v{num_vehicles}"
    with open(results_dir / f"{tag}_solutions.json", "w") as f:
        json.dump([solutions.get(ep, "") for ep in range(max(solutions) + 1)], f)

    summary = {
        "model": cfg.model,
        "num_vehicles": num_vehicles,
        "episodes": [asdict(m) for m in all_metrics],
        "total_crimes": total_crimes,
        "total_deterred": total_deterred,
        "deterrence_rate": total_deterred / total_crimes if total_crimes else 0.0,
    }
    with open(results_dir / f"{tag}_summary.json", "w") as f:
        json.dump(summary, f, indent=2)

    print(
        f"\n== {tag}: deterred {total_deterred}/{total_crimes} crimes "
        f"({summary['deterrence_rate']:.2%}) — results in {results_dir} =="
    )
    return summary

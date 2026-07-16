#!/usr/bin/env python
"""MiniZinc satisfy baseline: the exact routing constraint model with the
objective stripped out (solver/patrol_routing_satisfy.mzn), city-wide
candidate locations and a zeroed points matrix — no predictions, no risk
prioritization. Deterrence is evaluated exactly like the optimized runs.

The candidate list is shuffled per episode (seedable) so the solver's
"first feasible solution" differs between episodes; otherwise every episode
would get the identical instance and thus the identical routes.

Examples:
    python scripts/run_satisfy_baseline.py --vehicles 2
    python scripts/run_satisfy_baseline.py --vehicles 2 4 8 --seed 42
    python scripts/run_satisfy_baseline.py --vehicles 2 --episodes 0:5
"""
import argparse
import json
import random
import sys
from dataclasses import asdict
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from predpatrol.baseline import city_candidate_centers
from predpatrol.config import load_config
from predpatrol.data import load_dataset
from predpatrol.evaluation import EpisodeMetrics, evaluate_episode
from predpatrol.routing import parse_solution, solve, write_dzn


def parse_episodes(spec):
    if spec is None:
        return None
    if ":" in spec:
        a, b = spec.split(":")
        return list(range(int(a or 0), int(b)))
    return [int(x) for x in spec.split(",")]


def travel_matrix_with_fallback(locations, travel_times):
    """Like routing.travel_time_matrix but missing pairs fall back to 0
    (city-wide grid centers are not all guaranteed to be in the dict).
    Returns (matrix, n_missing)."""
    matrix, missing = [], 0
    for a in locations:
        row = []
        for b in locations:
            if a == b:
                row.append(0)
            else:
                t = travel_times.get((a, b))
                if t is None:
                    missing += 1
                    t = 0
                row.append(t)
        matrix.append(row)
    return matrix, missing


def main():
    p = argparse.ArgumentParser(description=__doc__,
                                formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--vehicles", type=int, nargs="+", default=[8])
    p.add_argument("--seed", type=int, default=None)
    p.add_argument("--episodes", type=str, default=None,
                   help="e.g. '0:10' or '3,7,12' (default: all)")
    p.add_argument("--model", default=None,
                   help="only used to pick which labels/crimes to load")
    p.add_argument("--mzn", default="solver/patrol_routing_satisfy.mzn",
                   help="objective-free MiniZinc model to solve")
    p.add_argument("-o", "--override", action="append", default=[])
    args = p.parse_args()

    cfg = load_config(config_dir=ROOT / "configs", model=args.model,
                      overrides=args.override)
    cfg.solver.model_file = args.mzn

    dataset = load_dataset(cfg, root=ROOT)
    candidates = city_candidate_centers(cfg, root=ROOT)
    print(f"{len(candidates)} candidate locations covering the city")

    n_slots = cfg.patrol.num_slots
    n_available = len(dataset) // n_slots
    n_episodes = min(cfg.experiment.episodes or n_available, n_available)
    episodes = parse_episodes(args.episodes) or list(range(n_episodes))

    results_dir = ROOT / cfg.experiment.results_dir
    work_dir = results_dir / "work"
    work_dir.mkdir(parents=True, exist_ok=True)

    for k in args.vehicles:
        rng = random.Random(args.seed)
        tag = f"satisfy_v{k}"
        all_metrics, solutions, ep_locations = [], {}, {}
        total_deterred = total_crimes = 0

        for ep in episodes:
            start = ep * n_slots
            metas = dataset.meta[start : start + n_slots]
            crime_frames = [dataset.crimes_in_frame(m) for m in metas]
            n_crimes = sum(len(cf.minutes) for cf in crime_frames)

            shuffled = candidates[:]
            rng.shuffle(shuffled)
            locations = [tuple(cfg.area.depot)] + shuffled
            locations_map = {i + 1: loc for i, loc in enumerate(locations)}

            matrix, missing = travel_matrix_with_fallback(locations, dataset.travel_times)
            if ep == episodes[0] and missing:
                print(f"[warn] {missing} location pairs missing from "
                      f"travel_times.pkl — using 0 minutes for those")

            # no risk prioritization: every candidate is worth 0 in every slot
            points = [[0] * n_slots for _ in shuffled]

            dzn_path = work_dir / f"{tag}_ep{ep:03d}.dzn"
            write_dzn(dzn_path, k, matrix, points, cfg)
            output = solve(dzn_path, cfg, root=ROOT)

            _, windows = parse_solution(output, metas[0].slot_number, cfg)
            deterred, per_window = evaluate_episode(windows, locations_map, crime_frames, cfg)

            all_metrics.append(EpisodeMetrics(
                episode=ep, n_candidates=len(shuffled), n_crimes=n_crimes,
                deterred=deterred, total_points=None, per_window=per_window,
            ))
            solutions[ep] = output
            ep_locations[ep] = locations
            total_deterred += deterred
            total_crimes += n_crimes
            print(f"[satisfy v={k}] episode {ep:3d}  crimes={n_crimes:4d}  "
                  f"deterred={deterred:3d}  (cumulative {total_deterred}/{total_crimes})")

        with open(results_dir / f"{tag}_solutions.json", "w") as f:
            json.dump([solutions.get(ep, "") for ep in range(max(solutions) + 1)], f)
        # location order is episode-specific (shuffled), so store it too —
        # without it the route indices in the solutions file are meaningless
        with open(results_dir / f"{tag}_locations.json", "w") as f:
            json.dump({ep: locs for ep, locs in ep_locations.items()}, f)

        summary = {
            "model": "satisfy",
            "num_vehicles": k,
            "seed": args.seed,
            "episodes": [asdict(m) for m in all_metrics],
            "total_crimes": total_crimes,
            "total_deterred": total_deterred,
            "deterrence_rate": total_deterred / total_crimes if total_crimes else 0.0,
        }
        with open(results_dir / f"{tag}_summary.json", "w") as f:
            json.dump(summary, f, indent=2)

        print(f"\n== {tag}: deterred {total_deterred}/{total_crimes} crimes "
              f"({summary['deterrence_rate']:.2%}) — results in {results_dir} ==\n")


if __name__ == "__main__":
    main()
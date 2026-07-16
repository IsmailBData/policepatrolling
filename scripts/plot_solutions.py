#!/usr/bin/env python
"""Plot already-solved solutions — no MiniZinc, nothing re-solved, and the
results JSONs are never touched. Reads a solutions file (new
'<model>_vK_solutions.json' or legacy '<model><K>.json' format: a JSON list
of raw solver-output strings, one per episode) and renders the figures.

Examples:
    python scripts/plot_solutions.py results/predrnnpp_v10_solutions.json --model predrnnpp
    python scripts/plot_solutions.py results/mean_v2_solutions.json --model mean --episodes 0:5
"""
import argparse
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

import matplotlib
matplotlib.use("Agg")

from predpatrol.config import load_config
from predpatrol.data import load_dataset
from predpatrol.geometry import bounds_polygon, generate_circle_grid
from predpatrol.pipeline import run_episode


def parse_episodes(spec):
    if spec is None:
        return None
    if ":" in spec:
        a, b = spec.split(":")
        return list(range(int(a or 0), int(b)))
    return [int(x) for x in spec.split(",")]


def main():
    p = argparse.ArgumentParser(description=__doc__,
                                formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("solutions", type=Path, help="JSON list of solver-output strings")
    p.add_argument("--model", required=True,
                   help="model whose predictions produced these solutions "
                        "(needed to redraw the risk maps and hotspot circles)")
    p.add_argument("--episodes", type=str, default=None,
                   help="e.g. '0:5' or '3,7,12' (default: every solved episode)")
    p.add_argument("--out", type=Path, default=None,
                   help="figure directory (default: results/figures/<solutions filename>)")
    p.add_argument("-o", "--override", action="append", default=[])
    args = p.parse_args()

    cfg = load_config(config_dir=ROOT / "configs", model=args.model,
                      overrides=args.override)

    with open(args.solutions) as f:
        solutions = json.load(f)

    episodes = parse_episodes(args.episodes)
    if episodes is None:
        episodes = [ep for ep, s in enumerate(solutions) if s.strip()]
    else:
        episodes = [ep for ep in episodes
                    if ep < len(solutions) and solutions[ep].strip()]
    if not episodes:
        sys.exit("No solved episodes to plot in this file.")

    plot_dir = args.out or (ROOT / cfg.experiment.results_dir / "figures" / args.solutions.stem)
    print(f"Plotting {len(episodes)} episode(s) -> {plot_dir}")

    dataset = load_dataset(cfg, root=ROOT)
    _, _, grid_centers = generate_circle_grid(
        bounds_polygon(cfg.area.bounds), cfg.grid.circle_radius
    )

    for ep in episodes:
        metrics, _ = run_episode(
            cfg, dataset, grid_centers, ep,
            num_vehicles=cfg.patrol.num_vehicles,   # display only, nothing is solved
            solver_output=solutions[ep],
            root=ROOT,
            plot_dir=Path(plot_dir),
        )
        print(f"episode {ep:3d}: crimes={metrics.n_crimes:4d} "
              f"deterred={metrics.deterred:3d} -> ep{ep:03d}_hotspots.png / ep{ep:03d}_routes.png")


if __name__ == "__main__":
    main()

#!/usr/bin/env python
"""Run the full prediction -> hotspots -> routing -> deterrence pipeline.

Examples:
    python scripts/run_experiment.py --model simvp --vehicles 8
    python scripts/run_experiment.py --model predrnnpp --vehicles 2 4 6 8 10
    python scripts/run_experiment.py --model simvp --vehicles 8 \
        --cached-results results/simvp_v8_solutions.json
    python scripts/run_experiment.py --model convlstm --vehicles 8 \
        -o hotspots.threshold_percentile=90 -o solver.time_limit_s=300
"""
import argparse
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from predpatrol.config import load_config
from predpatrol.pipeline import run_experiment


def parse_args():
    p = argparse.ArgumentParser(description=__doc__,
                                formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--model", default=None,
                   help="prediction model name (configs/models/<model>.yaml)")
    p.add_argument("--vehicles", type=int, nargs="+", default=None,
                   help="one or more vehicle counts to run (default: from config)")
    p.add_argument("--episodes", type=str, default=None,
                   help="episode selection, e.g. '0:10' or '3,7,12' (default: all)")
    p.add_argument("--cached-results", type=Path, default=None,
                   help="JSON list of stored solver outputs; skips MiniZinc")
    p.add_argument("--plot", action="store_true", help="save diagnostic figures")
    p.add_argument("-o", "--override", action="append", default=[],
                   help="config override, dotted.key=value (repeatable)")
    return p.parse_args()


def parse_episodes(spec):
    if spec is None:
        return None
    if ":" in spec:
        a, b = spec.split(":")
        return list(range(int(a or 0), int(b)))
    return [int(x) for x in spec.split(",")]


def main():
    args = parse_args()
    cfg = load_config(config_dir=ROOT / "configs", model=args.model,
                      overrides=args.override)

    cached = None
    if args.cached_results:
        with open(args.cached_results) as f:
            cached = json.load(f)

    vehicle_counts = args.vehicles or [cfg.patrol.num_vehicles]
    episodes = parse_episodes(args.episodes)

    for k in vehicle_counts:
        run_experiment(cfg, num_vehicles=k, cached_results=cached,
                       root=ROOT, plot=args.plot, episodes=episodes)


if __name__ == "__main__":
    main()

"""Typed experiment configuration loaded from YAML with CLI overrides.

Merge order (later wins):
    configs/default.yaml  <  configs/models/<model>.yaml  <  -o key=value overrides
"""
from __future__ import annotations

import ast
from dataclasses import dataclass, field
from pathlib import Path
from typing import Optional

import yaml


@dataclass
class AreaConfig:
    bounds: tuple  # (min_lon, max_lon, min_lat, max_lat)
    depot: tuple   # (lon, lat)


@dataclass
class GridConfig:
    size: int = 100
    circle_radius: float = 0.018


@dataclass
class HotspotConfig:
    threshold_percentile: float = 88.5
    contour_level: float = 0.2


@dataclass
class CandidatesConfig:
    """Which deployment locations are offered to the solver.

    "city"     — the fixed set of circles covering Chicago (paper Algorithm 4).
                 Identical for every cycle and shared with the satisfy
                 baseline, so all strategies optimize over the same locations.
    "hotspots" — legacy behaviour of the conference version: per-frame
                 percentile thresholding + contour polygons, so the candidate
                 set differs from cycle to cycle.
    """
    source: str = "city"


@dataclass
class PatrolConfig:
    num_vehicles: int = 8
    service_time: int = 20
    num_slots: int = 6
    slot_length: int = 30

    @property
    def episode_minutes(self) -> int:
        return self.num_slots * self.slot_length


@dataclass
class SolverConfig:
    name: str = "cp-sat"
    time_limit_s: int = 600
    processes: int = 20
    model_file: str = "solver/patrol_routing.mzn"


@dataclass
class DataConfig:
    root: str = "data"
    predictions: str = "preds_by_{model}.npy"
    labels: str = "ytest_label.npy"
    crimes: str = "crimes.csv"
    travel_times: str = "travel_times.pkl"

    def predictions_path(self, model: str) -> Path:
        return Path(self.root) / self.predictions.format(model=model)


@dataclass
class ExperimentSection:
    episodes: Optional[int] = None
    results_dir: str = "results"


@dataclass
class BaselineConfig:
    deterrence_radius: float = 0.018
    shapefile: str = "assets/shapefiles/sh.shp"


@dataclass
class Config:
    model: str
    area: AreaConfig
    grid: GridConfig = field(default_factory=GridConfig)
    hotspots: HotspotConfig = field(default_factory=HotspotConfig)
    candidates: CandidatesConfig = field(default_factory=CandidatesConfig)
    patrol: PatrolConfig = field(default_factory=PatrolConfig)
    solver: SolverConfig = field(default_factory=SolverConfig)
    data: DataConfig = field(default_factory=DataConfig)
    experiment: ExperimentSection = field(default_factory=ExperimentSection)
    baseline: BaselineConfig = field(default_factory=BaselineConfig)
    # {episode start-frame index: set of slot indices to skip in hotspot extraction}
    exceptions: dict = field(default_factory=dict)

    @classmethod
    def from_dict(cls, d: dict) -> "Config":
        return cls(
            model=d["model"],
            area=AreaConfig(bounds=tuple(d["area"]["bounds"]), depot=tuple(d["area"]["depot"])),
            grid=GridConfig(**d.get("grid", {})),
            hotspots=HotspotConfig(**d.get("hotspots", {})),
            candidates=CandidatesConfig(**d.get("candidates", {})),
            patrol=PatrolConfig(**d.get("patrol", {})),
            solver=SolverConfig(**d.get("solver", {})),
            data=DataConfig(**d.get("data", {})),
            experiment=ExperimentSection(**d.get("experiment", {})),
            baseline=BaselineConfig(**d.get("baseline", {})),
            exceptions={int(k): set(v) for k, v in (d.get("exceptions") or {}).items()},
        )


def _deep_merge(base: dict, extra: dict) -> dict:
    out = dict(base)
    for key, value in extra.items():
        if isinstance(value, dict) and isinstance(out.get(key), dict):
            out[key] = _deep_merge(out[key], value)
        else:
            out[key] = value
    return out


def _apply_override(d: dict, dotted: str) -> None:
    """Apply one 'a.b.c=value' override in place, parsing value as a Python literal."""
    key, _, raw = dotted.partition("=")
    if not _:
        raise ValueError(f"Override must look like key=value, got: {dotted!r}")
    try:
        value = ast.literal_eval(raw)
    except (ValueError, SyntaxError):
        value = raw  # plain string
    node = d
    parts = key.strip().split(".")
    for part in parts[:-1]:
        node = node.setdefault(part, {})
    node[parts[-1]] = value


def load_config(
    config_dir: str = "configs",
    model: Optional[str] = None,
    overrides: Optional[list] = None,
) -> Config:
    config_dir = Path(config_dir)
    with open(config_dir / "default.yaml") as f:
        merged = yaml.safe_load(f)

    model = model or merged["model"]
    model_file = config_dir / "models" / f"{model}.yaml"
    if model_file.exists():
        with open(model_file) as f:
            merged = _deep_merge(merged, yaml.safe_load(f) or {})
    merged["model"] = model

    for dotted in overrides or []:
        _apply_override(merged, dotted)

    return Config.from_dict(merged)

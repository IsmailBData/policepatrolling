"""Loading and chronological sorting of prediction frames, crimes and travel times."""
from __future__ import annotations

import pickle
from dataclasses import dataclass
from datetime import datetime
from pathlib import Path

import numpy as np
import pandas as pd

from .config import Config

DAYS_ORDER = ["Lundi", "Mardi", "Mercredi", "Jeudi", "Vendredi", "Samedi", "Dimanche"]


@dataclass(frozen=True)
class FrameMeta:
    id: object
    week: str   # "week 12"
    day: str    # "Jeudi"
    slot: str   # "slot 7"

    @property
    def slot_number(self) -> int:
        return int(self.slot.split()[1])

    def title(self) -> str:
        return f"{self.week} {self.day} {self.slot}"


@dataclass
class CrimeFrame:
    """Ground-truth crimes that occurred during one frame."""
    points: np.ndarray   # (n, 2) of (lon, lat)
    minutes: np.ndarray  # (n,) minute-of-day of each crime


@dataclass
class Dataset:
    frames: np.ndarray       # (n_frames, size, size) predicted risk, chronological
    meta: list               # list[FrameMeta], aligned with frames
    crimes: pd.DataFrame
    travel_times: dict       # ((lon1,lat1),(lon2,lat2)) -> minutes

    def __len__(self) -> int:
        return len(self.meta)

    def crimes_in_frame(self, meta: FrameMeta) -> CrimeFrame:
        df = self.crimes
        sel = df[(df["week"] == meta.week) & (df["day"] == meta.day) & (df["slot"] == meta.slot)]
        minutes = np.array([
            _minute_of_day(t) for t in sel["time_column"]
        ], dtype=int) if len(sel) else np.empty(0, dtype=int)
        return CrimeFrame(points=sel[["Longitude", "Latitude"]].to_numpy(), minutes=minutes)


def _minute_of_day(hhmmss: str) -> int:
    t = datetime.strptime(hhmmss, "%H:%M:%S")
    return t.hour * 60 + t.minute


def _chronological_order(labels: np.ndarray) -> list:
    """Sort frame indices by (week, day-of-week, slot)."""
    def key(i):
        _, week, day, slot = labels[i, 0]
        return (int(week.split()[1]), DAYS_ORDER.index(day), int(slot.split()[1]))
    return sorted(range(len(labels)), key=key)


def load_dataset(cfg: Config, root: Path = Path(".")) -> Dataset:
    data_root = root / cfg.data.root

    preds = np.load(root / cfg.data.predictions_path(cfg.model))
    labels = np.load(data_root / cfg.data.labels, allow_pickle=True)

    n = preds.shape[0]
    if n != len(labels):
        # some models (e.g. convlstm_spoplus) only cover the first weeks
        print(f"[data] {cfg.model}: {n} frames vs {len(labels)} labels — using first {n}")
        labels = labels[:n]
    size = cfg.grid.size
    frames = preds.reshape(n, size, size).astype(np.float64)

    order = _chronological_order(labels)
    frames = frames[order]
    meta = [FrameMeta(*labels[i, 0]) for i in order]

    crimes = pd.read_csv(data_root / cfg.data.crimes)

    with open(data_root / cfg.data.travel_times, "rb") as f:
        travel_times = pickle.load(f)

    return Dataset(frames=frames, meta=meta, crimes=crimes, travel_times=travel_times)

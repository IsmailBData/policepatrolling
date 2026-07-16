#!/usr/bin/env python
"""Build the historical-average risk frames ("mean" approach).

No prediction model involved: for each test frame, the risk surface is the
pixel-wise mean of the 10 *observed* KDE frames that precede it at the same
time slot (the exact same 10-frame history the neural models receive as
input). Saved as data/preds_by_mean.npy in the standard (N, 1, 1, 100, 100)
predictions format so the whole pipeline works unchanged:

    python scripts/build_mean_frames.py
    python scripts/run_experiment.py --model mean --vehicles 8

Inputs (see data/README.md):
    data/inputs.npy       (N, 10, 1, 100, 100)  historical input sequences
    data/Xtest_label.npy  (N, 10, 4)            labels of those sequences
    data/ytest_label.npy  (N, 1, 4)             labels of the target frames
"""
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]

DAYS_ORDER = ["Lundi", "Mardi", "Mercredi", "Jeudi", "Vendredi", "Samedi", "Dimanche"]


def slot_major_position(label_row) -> int:
    """Position of a (id, week, day, slot) label in slot-major order
    (slot outermost, then week, then day) — the ordering in which the
    10-frame input histories were built."""
    _, week, day, slot = label_row
    week_i = int(week.split()[1]) - 1
    slot_i = int(slot.split()[1]) - 1
    return (slot_i * 53 + week_i) * 7 + DAYS_ORDER.index(day)


def main():
    data = ROOT / "data"
    inputs = np.load(data / "inputs.npy")               # (N, 10, 1, 100, 100)
    x_labels = np.load(data / "Xtest_label.npy", allow_pickle=True)  # (N, 10, 4)
    y_labels = np.load(data / "ytest_label.npy", allow_pickle=True)  # (N, 1, 4)

    n = inputs.shape[0]
    assert len(x_labels) == n and len(y_labels) == n, "input/label lengths differ"

    # Verify alignment: sample i's input frames must be the 10 slot-major
    # predecessors of its target frame.
    bad = 0
    for i in range(n):
        target = slot_major_position(y_labels[i, 0])
        for k in range(10):
            if slot_major_position(x_labels[i, k]) != target - (10 - k):
                bad += 1
                break
    if bad:
        sys.exit(f"ERROR: {bad}/{n} samples have misaligned input histories — "
                 "inputs.npy does not match ytest_label.npy")
    print(f"alignment OK: all {n} input histories precede their targets")

    mean_frames = inputs.mean(axis=1, keepdims=True)    # (N, 1, 1, 100, 100)
    out = data / "preds_by_mean.npy"
    np.save(out, mean_frames.astype(np.float32))
    print(f"saved {out}  shape={mean_frames.shape}")


if __name__ == "__main__":
    main()
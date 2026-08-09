#!/usr/bin/env python
"""Build the historical-average risk frames ("mean" approach).

No prediction model involved: for each evaluation frame, the risk surface is
the pixel-wise mean of the 10 *observed* KDE frames that precede it at the
same time slot — the exact 10-frame history the neural models receive as
input. Saved as data/preds_by_mean.npy in the standard (N, 1, 1, 100, 100)
predictions format so the whole pipeline works unchanged:

    python scripts/build_mean_frames.py
    python scripts/run_experiment.py --model mean --vehicles 8

The 10-frame histories are rebuilt here directly from the notebook's output,
applying the same windowing and scaling as training/train.py, so neither a
training run nor the (undistributed) data/inputs.npy is needed.

Inputs (see data/README.md):
    data/slot_sequences.npy  (48, 364, 2)  per-slot chronological sequences
                                           of ((id, week, day, slot), frame),
                                           produced by constructing data.ipynb
    data/ytest_label.npy     (N, 1, 4)     labels of the target frames

Optionally, --inputs uses a precomputed data/inputs.npy instead, which is
what training/train.py writes to work_dirs/custom_exp/saved/inputs.npy.
"""
import argparse
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]

DAYS_ORDER = ["Lundi", "Mardi", "Mercredi", "Jeudi", "Vendredi", "Samedi", "Dimanche"]

# Must match training/train.py: quantile levels 0..19 are mapped onto [0,1)
CLASSES = 20
INPUT_LENGTH = 10
OUTPUT_LENGTH = 1
EVAL_WEEK = "week 49"


def slot_major_position(label_row) -> int:
    """Position of a (id, week, day, slot) label in slot-major order
    (slot outermost, then week, then day) — the ordering in which the
    10-frame input histories were built."""
    _, week, day, slot = label_row
    week_i = int(week.split()[1]) - 1
    slot_i = int(slot.split()[1]) - 1
    return (slot_i * 53 + week_i) * 7 + DAYS_ORDER.index(day)


def build_histories(slot_sequences):
    """Rebuild the evaluation-week input histories from the notebook output.

    Mirrors the windowing of training/train.py: over each slot sequence, slide
    a window of INPUT_LENGTH frames predicting the next OUTPUT_LENGTH, and keep
    those whose target falls in the evaluation week. Frames are divided by
    CLASSES so the result is on the same [0,1) scale as data/preds_by_*.npy.

    Returns (inputs, x_labels, y_labels) with shapes
    (N, 10, 1, 100, 100), (N, 10, 4) and (N, 1, 4).
    """
    inputs, x_labels, y_labels = [], [], []
    span = INPUT_LENGTH + OUTPUT_LENGTH

    for sequence in slot_sequences:
        labels = np.array([entry[0] for entry in sequence])
        frames = np.array([entry[1] for entry in sequence], dtype=np.float32)

        for start in range(len(sequence) - span + 1):
            target = labels[start + INPUT_LENGTH : start + span]
            if target[0][1] != EVAL_WEEK:
                continue
            x_labels.append(labels[start : start + INPUT_LENGTH])
            y_labels.append(target)
            inputs.append(frames[start : start + INPUT_LENGTH])

    if not inputs:
        sys.exit(f"ERROR: no window in slot_sequences.npy targets {EVAL_WEEK!r}")

    # (N, 10, 100, 100) -> (N, 10, 1, 100, 100), scaled like training/train.py
    inputs = np.expand_dims(np.array(inputs, dtype=np.float32), axis=2) / CLASSES
    return inputs, np.array(x_labels), np.array(y_labels)


def check_alignment(x_labels, y_labels) -> None:
    """Every sample's inputs must be the INPUT_LENGTH slot-major predecessors
    of its target frame."""
    n = len(y_labels)
    bad = 0
    for i in range(n):
        target = slot_major_position(y_labels[i, 0])
        for k in range(INPUT_LENGTH):
            if slot_major_position(x_labels[i, k]) != target - (INPUT_LENGTH - k):
                bad += 1
                break
    if bad:
        sys.exit(f"ERROR: {bad}/{n} samples have misaligned input histories")
    print(f"alignment OK: all {n} input histories precede their targets")


def main():
    p = argparse.ArgumentParser(description=__doc__,
                                formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--inputs", action="store_true",
                   help="read a precomputed data/inputs.npy instead of rebuilding "
                        "the histories from data/slot_sequences.npy")
    args = p.parse_args()

    data = ROOT / "data"
    y_labels = np.load(data / "ytest_label.npy", allow_pickle=True)  # (N, 1, 4)

    if args.inputs:
        path = data / "inputs.npy"
        if not path.exists():
            sys.exit(f"ERROR: {path} not found — it is not distributed with the "
                     "repository. Either drop the copy written by "
                     "training/train.py (work_dirs/custom_exp/saved/inputs.npy) "
                     "here, or omit --inputs to rebuild the histories from "
                     "data/slot_sequences.npy.")
        inputs = np.load(path)                                      # (N,10,1,100,100)
        x_labels = np.load(data / "Xtest_label.npy", allow_pickle=True)
        if not (len(inputs) == len(x_labels) == len(y_labels)):
            sys.exit("ERROR: inputs.npy, Xtest_label.npy and ytest_label.npy "
                     "have different lengths")
    else:
        path = data / "slot_sequences.npy"
        if not path.exists():
            sys.exit(f"ERROR: {path} not found — run the last cell of "
                     "'constructing data.ipynb' first, or pass --inputs to use "
                     "a precomputed data/inputs.npy")
        print(f"rebuilding {EVAL_WEEK} input histories from {path.name} ...")
        inputs, x_labels, rebuilt_y = build_histories(
            np.load(path, allow_pickle=True)
        )
        if len(rebuilt_y) != len(y_labels):
            sys.exit(f"ERROR: rebuilt {len(rebuilt_y)} windows but "
                     f"ytest_label.npy has {len(y_labels)} — slot_sequences.npy "
                     "does not match the committed labels")
        y_labels = rebuilt_y

    check_alignment(x_labels, y_labels)

    mean_frames = inputs.mean(axis=1, keepdims=True)    # (N, 1, 1, 100, 100)
    out = data / "preds_by_mean.npy"
    np.save(out, mean_frames.astype(np.float32))
    print(f"saved {out}  shape={mean_frames.shape}")


if __name__ == "__main__":
    main()

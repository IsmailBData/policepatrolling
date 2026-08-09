# PredPatrol — From Crime Forecasting to Smart Patrol Deployment: An Inductive Constraint Programming Approach

Simulation code and data for the paper:

> **From Crime Forecasting to Smart Patrol Deployment: An Inductive Constraint
> Programming Approach**
> Ismail Elabbassi and Younes Mechqrane
> Ai movement, University Mohammed VI Polytechnic, Rabat, Morocco

Extended version of the CP 2025 conference paper
[*From Prediction to Action: A Constraint-Based Approach to Predictive
Policing*](https://doi.org/10.4230/LIPIcs.CP.2025.29).

- **Repository:** https://github.com/IsmailBData/policepatrolling
- **Corresponding author:** Ismail Elabbassi — ismail.elabbassi@um6p.ma
- **License:** MIT (see [LICENSE](LICENSE))

### Table of Contents

1. [Description](#description)
2. [Dataset Information](#dataset-information)
3. [Code Information](#code-information)
   - [Deployment locations: `candidates.source`](#deployment-locations-candidatessource)
4. [Requirements](#requirements)
5. [Usage Instructions](#usage-instructions)
   - [Installation](#installation)
   - [Checking the installation](#checking-the-installation)
   - [Running the three deployment strategies](#running-the-three-deployment-strategies)
   - [Reproducing the paper's tables](#reproducing-the-papers-tables)
   - [Training the forecasting models](#training-the-forecasting-models)
   - [Adding a new prediction model](#adding-a-new-prediction-model)
6. [Methodology](#methodology)
   - [Data processing — `World-to-ML`](#data-processing--world-to-ml-constructing-dataipynb)
   - [The constraint programming model](#the-constraint-programming-model)
   - [Evaluation metric](#evaluation-metric)
   - [Reproducibility notes](#reproducibility-notes)
7. [Citations](#citations)
8. [License & Contribution Guidelines](#license--contribution-guidelines)

---

## Description

The paper presents an integrated framework that couples **machine learning**
(spatiotemporal crime forecasting) with **constraint programming** (patrol
route optimization) through the **Inductive Constraint Programming loop
(ICON loop)** paradigm, evaluated on the City of Chicago Crime Dataset.

This repository contains the **ICON loop simulation**: it takes crime-risk
frames (predicted by deep models, averaged from history, or none at all),
converts them into discrete deployment locations, solves a constraint-based
vehicle routing problem with MiniZinc/CP-SAT, and measures how many real
crimes each patrol strategy would have "deterred".

**Scope.** The repository covers the whole pipeline, from raw incident
records to patrol routes. Three stages are versioned here:

| stage | code | required to reproduce the paper? |
|---|---|---|
| Data preparation (`World-to-ML`) | [`constructing data.ipynb`](constructing%20data.ipynb) | no — its output is committed |
| Forecast model training | [`training/train.py`](training/train.py) | no — the predictions are committed |
| ICON loop simulation | `src/predpatrol/`, `scripts/` | **yes** |

Because each stage's output is committed, any stage can be re-run on its
own, and the tables and figures of the paper are reproduced from the
committed artifacts without re-running the two upstream stages. Retraining
the forecasting models is therefore optional, but fully supported — see
[Training the forecasting models](#training-the-forecasting-models).

As stated in the paper (Section *Training Protocol*), all four
spatiotemporal architectures — `convLSTM`, `PredRNN`, `PredRNN++`, and
`SimVP` — were trained with the publicly available implementations from the
[OpenSTL repository](https://github.com/chengtan9907/OpenSTL), keeping each
model's default architecture and training configuration except that the
number of recurrent layers was raised from four to six. Every model
minimises a cell-wise MSE loss, with input length `l_input = 10` and output
length `l_output = 1` (single-step prediction). OpenSTL's own code is not
included in this repository and is cloned separately;
[`training/train.py`](training/train.py) is the driver that builds the
learning problem and launches it, and the resulting test-set predictions
are stored in `data/preds_by_<model>.npy`.

## Dataset Information

### Third-party source data

The raw crime observations come from the **"Crimes – 2023" dataset**
curated and published by the **City of Chicago** on the City of Chicago
Data Portal:

> https://data.cityofchicago.org/Public-Safety/Crimes-2023/xguy-4ndq

No DOI is issued for this dataset. After cleaning, the processed data
amount to **260,237 reported incidents** from 2023; only latitude,
longitude, and time of occurrence are retained.

### Files in `data/`

Everything needed to reproduce the paper's results is committed to the
repository (see also [data/README.md](data/README.md)):

| file | content |
|---|---|
| `preds_by_<model>.npy` | model test-set predictions from OpenSTL, shape `(336, 1, 1, 100, 100)` — the 336 frames of the evaluation week (week 49 of 2023: 7 days × 48 slots), for `predrnnpp`, `predrnn`, `convlstm`, `simvp` |
| `preds_by_mean.npy` | historical-average frames (Historical Hotspots approach, no prediction model), built by `scripts/build_mean_frames.py` |
| `ytest_label.npy` | frame metadata `(336, 1, 4)` = (id, week, day, slot) |
| `Xtest_label.npy` | labels of the 10-frame input histories `(336, 10, 4)` |
| `crimes.csv` | processed ground-truth Chicago crimes with `week`, `day`, `slot`, `Longitude`, `Latitude`, `time_column` |
| `travel_times.pkl` | dict `((lon1,lat1),(lon2,lat2)) -> travel minutes` (precomputed with OSMnx, constant speed 60 km/h) |

Two large files are **not** committed (see [data/README.md](data/README.md)
for how to obtain them); neither is needed to reproduce the paper's tables:

| file | role |
|---|---|
| `inputs.npy` (~128 MB) | 10-frame observed histories `(336, 10, 1, 100, 100)`, written by `training/train.py`. Not distributed and not needed: `scripts/build_mean_frames.py` reconstructs these histories from `slot_sequences.npy` instead (see [data/README.md](data/README.md)) |
| `Crimes_-_2023.csv` (~61 MB) | raw export of the Chicago Data Portal dataset above; only needed to re-run `constructing data.ipynb` |

Experimental setup from the paper: 100×100 grid over Chicago's bounding
box; deployment circles of radius 2 km (0.018°), 76 of which lie within or
touch the city boundary; 20-minute service time per location; 48 half-hour
slots per day.

## Code Information

The repository is `policepatrolling`; the importable Python package it
installs is `predpatrol` (see `src/` below).

```
policepatrolling/
├── constructing data.ipynb     # World-to-ML: builds the training data
├── configs/
│   ├── default.yaml            # every knob of the simulation, documented
│   └── models/                 # one small override file per risk-frame source
│       ├── convlstm.yaml
│       ├── predrnn.yaml
│       ├── predrnnpp.yaml
│       ├── simvp.yaml
│       └── mean.yaml           # historical-average approach (no model)
├── data/                       # inputs (committed; see data/README.md)
├── results/                    # solver outputs + metrics (git-ignored)
├── assets/shapefiles/          # Chicago boundary shapefile (city clipping)
├── solver/
│   ├── patrol_routing.mzn      # CP model: constraints (1)-(8) + objective (9)
│   └── patrol_routing_satisfy.mzn  # objective-free variant for the baseline
├── src/predpatrol/
│   ├── config.py               # typed config dataclasses + YAML loading + overrides
│   ├── data.py                 # load & chronologically sort frames, crimes, travel times
│   ├── geometry.py             # circles, circle grids, bounding polygon
│   ├── hotspots.py             # legacy candidate selection (candidates.source: hotspots)
│   ├── scoring.py              # ML-to-CP: per-circle risk values r(i,s) (vectorized)
│   ├── routing.py              # .dzn writing, MiniZinc invocation, output parsing
│   ├── evaluation.py           # routes + real crimes -> deterrence metrics
│   ├── baseline.py             # the fixed 76 city-wide deployment locations
│   ├── pipeline.py             # one ICON cycle / full simulation orchestration
│   └── viz.py                  # hotspot maps and route plots
├── scripts/
│   ├── run_experiment.py       # Predicted / Historical Hotspots CLI
│   ├── run_satisfy_baseline.py # Constraint Satisfaction baseline CLI
│   ├── build_mean_frames.py    # builds the Historical Hotspots frames
│   └── plot_solutions.py       # re-plot stored solver outputs (no re-solving)
└── training/
    └── train.py                # OpenSTL driver: dataloaders + model config
```

Every component of the paper's framework (Algorithm 1) corresponds to
concrete code in this repository:

| Paper component | Paper role | Code |
|---|---|---|
| `World-to-ML` (Algorithm 2) | Segment raw crimes by (week, day, slot), estimate KDE, integrate over grid cells, apply q-quantile transform (q = 20), reorganize into slot-specific sequences | [`constructing data.ipynb`](constructing%20data.ipynb) |
| ML module / `applyXLearn` (Algorithm 3) | Train and run the spatiotemporal forecasting models | [`training/train.py`](training/train.py) — builds the learning problem and drives **OpenSTL** (cloned separately, not part of this repository); outputs saved as `data/preds_by_<model>.npy` |
| `ML-to-CP` (Algorithm 4) | Offline: lay a circle grid over the city and keep the 76 circles within or touching its boundary. Per cycle: compute per-circle risk values r(i,s) from the predicted frames | [`src/predpatrol/baseline.py`](src/predpatrol/baseline.py) (`city_candidate_centers`), [`src/predpatrol/scoring.py`](src/predpatrol/scoring.py) |
| CP module (constraints 1–8, objective 9) | Team-orienteering VRP: maximize risk coverage under travel/service-time constraints | [`solver/patrol_routing.mzn`](solver/patrol_routing.mzn), driven by [`src/predpatrol/routing.py`](src/predpatrol/routing.py) |
| `Apply-to-World` / evaluation | Count deterred crimes (crime inside a visited circle during the visit) | [`src/predpatrol/evaluation.py`](src/predpatrol/evaluation.py) |
| ICON loop cycle | One 3-hour planning horizon = 6 consecutive 30-minute slots | [`src/predpatrol/pipeline.py`](src/predpatrol/pipeline.py) (`run_episode`) |

### Deployment locations: `candidates.source`

Which locations the solver may choose from is set by `candidates.source` in
[`configs/default.yaml`](configs/default.yaml):

| value | behaviour |
|---|---|
| `city` (default) | The fixed set of **76** circles within or touching Chicago's boundary, identical at every cycle and shared with the Constraint Satisfaction baseline. This is the `ML-to-CP` channel of the article (Algorithm 4): all three strategies optimize over the same locations and differ only in the risk values attached to them. |
| `hotspots` | Legacy behaviour of the CP 2025 conference version: each cycle thresholds its predicted frames at `hotspots.threshold_percentile`, polygonizes the connected components, and keeps only the circles intersecting them — so the candidate set changes from cycle to cycle (typically ~50 circles). Implemented in [`src/predpatrol/hotspots.py`](src/predpatrol/hotspots.py); this is the only mode in which the `exceptions` of `configs/models/<model>.yaml` are read. |

Both modes score circles identically: `r(i,s)` is the plain sum of the
forecast entries falling inside circle `i` during slot `s`, exactly as in
Algorithm 4 of the article — no thresholding is applied when scoring.
`hotspots.threshold_percentile` therefore affects candidate *selection*
only, and so has no effect at all under the default `candidates.source:
city`. Switch modes from the CLI with `-o candidates.source=hotspots`.

Note that stored solver outputs record location *indices*, not coordinates,
so a solutions file must be replayed under the same `candidates.source` that
produced it — otherwise `--cached-results` silently scores the wrong circles.

One "episode" in the code = one ICON loop cycle in the paper: 3 hours,
6 slots, 8 cycles per day, 56 cycles over the evaluation week (week 49 of
2023, unseen during training).

## Requirements

**Python** ≥ 3.9 with the following packages (installed automatically by
`pip install -e .`, see [`pyproject.toml`](pyproject.toml)):

- `numpy`, `pandas`, `scipy` — data handling and KDE
- `shapely` ≥ 2.0 — circle/polygon geometry
- `matplotlib` — plots
- `pyyaml` — configuration files
- optional: `geopandas` (`pip install -e ".[geo]"`) for shapefile-based
  city clipping in the baseline

`pyproject.toml` leaves these versions open so the package stays usable
with other releases. For an exact, known-good environment use
[`requirements.txt`](requirements.txt), which pins the versions the whole
pipeline was verified to run on:

| component | verified version |
|---|---|
| Python | 3.14.5 |
| numpy | 2.4.6 |
| pandas | 3.0.3 |
| scipy | 1.17.1 |
| shapely | 2.1.2 |
| matplotlib | 3.10.9 |
| PyYAML | 6.0.3 |
| geopandas (optional) | 1.1.4 |
| MiniZinc | 2.8.7 |
| OR-Tools CP-SAT (bundled with MiniZinc) | 9.11.4210 |

**MiniZinc** — the [MiniZinc CLI](https://www.minizinc.org/software.html)
must be installed separately and be on your PATH, with the `cp-sat`
(OR-Tools) solver, in order to solve routing instances yourself. CP-SAT is
bundled with the official MiniZinc distribution from version 2.6 onwards;
no separate OR-Tools installation is needed. Check both with:

```bash
minizinc --version           # expect 2.8.7 (or newer)
minizinc --solvers | findstr /I "CP-SAT"   # expect "OR Tools CP-SAT 9.11.4210 (cp-sat, cp-sat, cp, lcg, int)"
```

Re-evaluating stored solver outputs (`--cached-results`) needs no MiniZinc.

**Not needed here:** PyTorch / OpenSTL / a GPU — model training happened
externally (see [Description](#description)); its outputs are committed in
`data/`. The simulation itself runs on an ordinary CPU (the paper used an
Intel Core i7-12700H with 32 GB RAM under Windows 64-bit).

## Usage Instructions

### Installation

```bash
git clone https://github.com/IsmailBData/policepatrolling.git
cd policepatrolling
pip install -e .
# optional, for shapefile-based city clipping in the baseline:
pip install -e ".[geo]"
```

To reproduce the exact environment the pipeline was verified on, install
the pinned versions before the package itself:

```bash
git clone https://github.com/IsmailBData/policepatrolling.git
cd policepatrolling
pip install -r requirements.txt
pip install -e .
```

MiniZinc is not a Python package and is not installed by either command —
see [Requirements](#requirements).

### Checking the installation

Solve a single deployment cycle to confirm that the data, the Python
package and MiniZinc all work together:

```bash
python scripts/run_experiment.py --model predrnnpp --vehicles 2 \
    --episodes 0:1 -o solver.time_limit_s=45 -o solver.processes=4
```

**Expect this to take several minutes, and to print nothing at all until it
finishes.** `solver.time_limit_s` caps only the search; before that, loading
the 82 MB `crimes.csv` and — dominating everything — MiniZinc's flattening
of the model (77 locations: the 76 deployment circles plus the depot) both
run silently. A run that looks frozen is
normal; interrupting it produces a `KeyboardInterrupt` traceback that is not
an error.

Expected output:

```
76 fixed deployment locations covering the city
[predrnnpp v=2] episode   0  candidates= 76  crimes=  89  deterred=  7  (cumulative 7/89)

== predrnnpp_v2: deterred 7/89 crimes (7.87%) — results in .../results ==
```

`candidates=76` and `crimes=89` are computed before the solver runs and
should match exactly; if they do, the data files and the `ML-to-CP` stage
are healthy. **`deterred` may differ by a few units** — it depends on which
feasible schedule CP-SAT returns, and CP-SAT under a time limit with
parallel workers is not deterministic (see
[Reproducibility notes](#reproducibility-notes)). A `MiniZinc failed` error
here means the solver is missing or not on your PATH.

### Running the three deployment strategies

The paper compares three approaches (Section *ICON loop Simulation
Protocol*). All three are runnable here, sharing the same CP model, travel
times, service times, and deterrence metric. Everything is parametrable
from the CLI; anything not given falls back to `configs/default.yaml`
merged with the chosen model's YAML.

**1. Predicted Hotspots** — risk frames come from a trained forecasting
model. For each 3-hour cycle the model's predictions for the 6 upcoming
slots are transformed into per-circle risk values and the CP solver
maximizes total risk coverage:

```bash
python scripts/run_experiment.py --model predrnnpp --vehicles 10
```

**2. Historical Hotspots** — no prediction model: each frame is the
element-wise average of the same slot over the past 10 days (the exact
history the neural models receive as input). The frames are already
committed (`data/preds_by_mean.npy`), so nothing has to be built first. To
regenerate them, run `python scripts/build_mean_frames.py`: it rebuilds the
10-frame histories from `data/slot_sequences.npy` (the notebook's output),
applying the same windowing and `[0,1)` scaling as `training/train.py`, so
no training run is required. Then:

```bash
python scripts/run_experiment.py --model mean --vehicles 10
```

**3. Constraint Satisfaction (baseline)** — the same 76 deployment
locations and the same constraint model, but with the objective stripped
out (`solve satisfy`) and no risk information: the solver returns an
arbitrary feasible patrol schedule.

```bash
python scripts/run_satisfy_baseline.py --vehicles 10 --seed 42
```

### Reproducing the paper's tables

```bash
# sweep fleet sizes (paper Table 2: 2, 4, 6, 8, 10)
python scripts/run_experiment.py --model predrnnpp --vehicles 2 4 6 8 10

# compare all architectures (paper Table 3)
python scripts/run_experiment.py --model simvp     --vehicles 10
python scripts/run_experiment.py --model convlstm  --vehicles 10
python scripts/run_experiment.py --model predrnn   --vehicles 10
python scripts/run_experiment.py --model predrnnpp --vehicles 10

# re-evaluate previously stored solver outputs (no MiniZinc needed)
python scripts/run_experiment.py --model predrnnpp --vehicles 10 \
    --cached-results results/predrnnpp_v10_solutions.json

# subset of cycles, config overrides, diagnostic figures
python scripts/run_experiment.py --model predrnnpp --vehicles 10 \
    --episodes 0:8 -o solver.time_limit_s=300 --plot
```

Outputs land in `results/`:

- `<model>_v<K>_solutions.json` — raw solver output strings, one per cycle.
- `<model>_v<K>_summary.json` — per-cycle and total deterrence metrics.

To render hotspot maps and per-window route plots from stored solutions:

```bash
python scripts/plot_solutions.py results/predrnnpp_v10_solutions.json --model predrnnpp
```

### Training the forecasting models

Training is **not required** to reproduce any table or figure: the trained
models' predictions are committed as `data/preds_by_<model>.npy` and the
simulation consumes them directly. This section is for verifying the
learning half of the pipeline, and needs a GPU (the paper used an NVIDIA
A100).

The models are trained with the third-party
[OpenSTL](https://github.com/chengtan9907/OpenSTL) framework. **Its code is
not included in this repository — you clone it yourself** (step 2 below).
Keeping it out is deliberate: it carries its own git history, is
distributed under Apache-2.0 rather than this repository's MIT licence, and
its `work_dirs/` grows to several GB. What *is* versioned is our driver
script,
[`training/train.py`](training/train.py): it builds the learning problem
from the notebook's output, defines the dataloaders, and launches OpenSTL.

```bash
# 1. produce the input array (last cell of constructing data.ipynb)
#    -> data/slot_sequences.npy   (~1.4 GB, git-ignored)

# 2. clone OpenSTL v0.3.0 INTO this repository (git-ignored, never committed).
#    v0.3.0 is a branch, not a tag; the repository's default branch is
#    OpenSTL-Lightning and is not the version used here.
git clone --branch OpenSTLv0.3.0 https://github.com/chengtan9907/OpenSTL.git

# 3. place the driver in OpenSTL's ROOT directory
cp training/train.py OpenSTL/

# 4. run it FROM INSIDE OpenSTL/
cd OpenSTL
python train.py
```

**Both steps 3 and 4 matter.** `openstl` is never installed as a package, so
`from openstl.api import BaseExperiment` only resolves because Python puts
the *script's own* directory on `sys.path` — which is why `train.py` has to
sit in the directory containing `openstl/` (step 3). And the data path on
line 9 is written relative to that directory, as
`../data/slot_sequences.npy`, so the working directory must be `OpenSTL/`
too (step 4). If you prefer to launch from the repository root with
`python OpenSTL/train.py`, the import still works but line 9 has to become
`data/slot_sequences.npy`.

OpenSTL pins older versions of PyTorch and its ecosystem, so installing its
`requirements.txt` wholesale can downgrade an existing CUDA-enabled PyTorch.
Run the script first and install only what it reports as missing.

What the script does:

| stage | detail |
|---|---|
| windows | sliding windows of `l_input = 10` frames predicting `l_output = 1` |
| split | every window whose **target** falls in week 49 becomes the test set (336 windows, matching `data/ytest_label.npy`); the remainder is split 90/10 into train/validation by `train_test_split(..., random_state=42, shuffle=True)` |
| scaling | frames are divided by `CLASSES = 20`, mapping the 20 quantile levels onto `[0,1)` |
| layout | transposed to `(N, T, C, H, W)`, OpenSTL's expected order |
| model | `custom_model_config['method']` selects the architecture; `num_hidden` sets the recurrent layers (`'128,128,128,128,128,128'` = six) |

Outputs are written under `work_dirs/custom_exp/`, relative to the working
directory — so `OpenSTL/work_dirs/custom_exp/` when run as above:

| file | content |
|---|---|
| `saved/preds.npy` | **the model's test-set predictions**, shape `(336, 1, 1, 100, 100)` |
| `saved/trues.npy` | the matching ground-truth frames |
| `saved/inputs.npy` | the 10-frame input histories (~128 MB; see [data/README.md](data/README.md)) |
| `saved/metrics.npy` | the metrics listed in `custom_training_config['metrics']` |
| `checkpoint.pth`, `checkpoints/` | trained weights (hundreds of MB) |
| `model_param.json` | the fully resolved configuration |
| `train_*.log`, `test_*.log` | per-run logs |

`work_dirs/` is git-ignored, so none of this enters the repository on its
own. **To feed a freshly trained model into the simulation, copy its
predictions into `data/` under the name the pipeline expects:**

```bash
cp work_dirs/custom_exp/saved/preds.npy ../data/preds_by_predrnnpp.npy
```

Substitute the matching model name (`predrnn`, `convlstm`, `simvp`, or a new
one — see [Adding a new prediction model](#adding-a-new-prediction-model)).
Verify the shape is `(336, 1, 1, 100, 100)` before copying; anything else
means the run did not cover the full 48 slot sequences. Note that this
**overwrites the committed predictions**, so the simulation will no longer
reproduce the published numbers unless the run matches the paper's
configuration.

**The committed script is configured as used for the paper**: all 48 slot
sequences, `'epoch': 300`, and six recurrent layers
(`'num_hidden': '128,128,128,128,128,128'`). A full run therefore takes
hours on a GPU. Two adjustments are worth knowing about:

- **Metrics.** `'metrics'` is set to `['mse', 'mae']`. Add `'psnr'`,
  `'rmse'`, `'ssim'` and `'lpips'` to obtain every column of the paper's
  prediction-quality table; they are commented out on that line.
- **Architecture.** Only the `PredRNN++` configuration is present. The
  other three architectures are obtained by changing `'method'` to
  `ConvLSTM`, `PredRNN` or `SimVP`.

To try the pipeline quickly without a full training run, slice the input
array after loading it — e.g. `casio = casio[[0, -1], :, :]` keeps 2 of the
48 slot sequences — and set `'epoch'` to 1. This produces meaningless
models, but exercises every stage in minutes.

### Adding a new prediction model

1. Train it (e.g. in OpenSTL) and export the test-set predictions as
   `data/preds_by_<name>.npy` with shape `(336, 1, 1, 100, 100)`.
2. Create `configs/models/<name>.yaml`:

```yaml
model: <name>
```

That is the whole file: the fixed 76 deployment locations are model-independent,
so nothing else has to be declared. (An `exceptions` block may optionally be
added, but it is read only under `candidates.source: hotspots` — see
[Deployment locations](#deployment-locations-candidatessource).)

3. `python scripts/run_experiment.py --model <name> --vehicles 10`

## Methodology

### Data processing — `World-to-ML` (`constructing data.ipynb`)

The notebook implements the paper's `World-to-ML` channel (Algorithm 2) and
produces the dataset the models were trained on in OpenSTL:

1. **Cleaning & indexing.** Raw incidents from the City of Chicago Data
   Portal (2023; 260,237 records after cleaning) are tagged with ISO week
   (`week 1`–`week 52`), day of week, and one of 48 half-hour slots.
   Records dated 2023-01-01 are excluded: ISO places that Sunday in week 52
   of 2022, so keeping only the week number would merge it with 2023-12-31.
2. **Density estimation.** For every interval t = (week, day, slot), a
   Gaussian KDE is fitted on the incidents' coordinates and **integrated
   over each grid cell** to obtain the probability matrix P^t.
3. **Quantile transform.** Each P^t is replaced by its q-quantile matrix
   Q^t (q = 20): raw probabilities become rank-based classes, capturing
   relative risk differences despite the mostly near-zero raw values.
4. **Slot sequences.** The 17,472 matrices (52 weeks × 7 days × 48 slots)
   are reorganized into 48 slot-specific chronological sequences — crime
   patterns have strong daily cycles, so each model input is a sequence of
   the *same* daily slot over consecutive days.

The resulting sequences were fed to OpenSTL for training; this repository
picks up again where the trained models' test predictions come out.

### The constraint programming model

[`solver/patrol_routing.mzn`](solver/patrol_routing.mzn) implements the
formulation of the paper's *Constraint Programming Formulation* section:

- vehicles may start at any location at time 0 (pre-positioned patrols) — constraint (1);
- unused route positions are zeroed — constraint (2); no depot visits — (3);
- departure = arrival + service + waiting — (4); arrival at the next stop =
  departure + travel time — (5); routes finish within T_max — (6);
- the service slot is derived from the arrival time — (7);
- no two vehicles serve the same location simultaneously — (8);
- objective (9): maximize the total risk collected, `max Σ r(x_{v,k}, η_{v,k})`.

Solved with OR-Tools **CP-SAT** through MiniZinc (default: 600 s per cycle,
20 parallel workers — configurable in `configs/default.yaml`).

### Evaluation metric

A crime is counted as **deterred** if it occurred inside a visited
deployment circle *during* the visit — i.e. `dist(crime, location) ≤ r` and
`arrival ≤ t(crime) ≤ departure` (paper, Section *ICON loop Simulation
Protocol*). Each crime is counted at most once. The **hit rate** of a cycle
is `deterred / total crimes in the cycle`; summaries report per-cycle and
aggregate rates. Prediction quality itself is assessed in the paper with
MSE, RMSE, PSNR, SSIM, and LPIPS on the held-out test set (Section
*Comparison of Prediction Models on the Test Set*); those numbers come from
the external OpenSTL training runs, not from this simulation.

### Reproducibility notes

- CP-SAT under a wall-clock time limit with parallel workers is not
  deterministic: re-solving the same instance can return a different
  (equally good or slightly different) schedule. Stored solutions plus
  `--cached-results` give fully reproducible evaluation.
- Circle risks are the plain sum of the forecast entries inside each circle
  (Algorithm 4). The original research notebooks additionally zeroed every
  cell below a per-frame percentile before summing — and reused the
  threshold of the last processed frame while doing so; neither step is
  performed here.
- Circle-risk scoring is vectorized (~100× faster than the notebook loops)
  and reproduces the notebook's integer scaling exactly.
- [`scripts/build_mean_frames.py`](scripts/build_mean_frames.py) rebuilds
  its 10-frame histories from `data/slot_sequences.npy` and verifies that
  each one is precisely the slot-major predecessor sequence of its target
  frame before averaging, aborting otherwise. Run against the
  `slot_sequences.npy` used for this study it reproduces the committed
  `data/preds_by_mean.npy` bit for bit.

## Citations

If you use this code or data, please cite the conference version:

```bibtex
@inproceedings{mechqrane2025prediction,
  title     = {From Prediction to Action: A Constraint-Based Approach to
               Predictive Policing},
  author    = {Mechqrane, Younes and Elabbassi, Ismail},
  booktitle = {31st International Conference on Principles and Practice of
               Constraint Programming (CP 2025)},
  series    = {Leibniz International Proceedings in Informatics (LIPIcs)},
  volume    = {340},
  pages     = {29:1--29:18},
  year      = {2025},
  publisher = {Schloss Dagstuhl -- Leibniz-Zentrum f{\"u}r Informatik},
  doi       = {10.4230/LIPIcs.CP.2025.29},
}
```

This repository accompanies the extended article *From Crime Forecasting to
Smart Patrol Deployment: An Inductive Constraint Programming Approach*
(Elabbassi and Mechqrane), which is not yet published. Until it appears,
please cite the conference version above; this section will be updated with
the full reference on publication.

Third-party data:

> City of Chicago (2023). *Crimes – 2023* [dataset]. City of Chicago Data
> Portal. https://data.cityofchicago.org/Public-Safety/Crimes-2023/xguy-4ndq

Model implementations:

> OpenSTL: A Comprehensive Benchmark of Spatio-Temporal Predictive Learning.
> https://github.com/chengtan9907/OpenSTL

Method references:

> Bessiere, C., De Raedt, L., Guns, T., Kotthoff, L., Nanni, M., Nijssen, S.,
> O'Sullivan, B., Paparrizou, A., Pedreschi, D., and Simonis, H. (2017).
> The inductive constraint programming loop. *IEEE Intelligent Systems*,
> 32(5):44–52. https://doi.org/10.1109/MIS.2017.3711637

> Boeing, G. (2017). OSMnx: New methods for acquiring, constructing,
> analyzing, and visualizing complex street networks. *Computers,
> Environment and Urban Systems*, 65:126–139.
> https://doi.org/10.1016/j.compenvurbsys.2017.05.004

## License & Contribution Guidelines

This project is released under the **MIT License** — see
[LICENSE](LICENSE). The Chicago crime data are subject to the
[City of Chicago Data Portal terms of use](https://www.chicago.gov/city/en/narr/foia/data_disclaimer.html).

Contributions are welcome: please open an issue or pull request on
[GitHub](https://github.com/IsmailBData/policepatrolling). For questions about
the paper, contact ismail.elabbassi@um6p.ma.

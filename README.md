# PredPatrol: From Crime Forecasting to Smart Patrol Deployment — simulation code

Simulation code and data for the paper:

> **From Crime Forecasting to Smart Patrol Deployment: An Inductive Constraint
> Programming Approach**
> Ismail Elabbassi and Younes Mechqrane
> Ai movement, University Mohammed VI Polytechnic, Rabat, Morocco

Extended version of the CP 2025 conference paper
[*From Prediction to Action: A Constraint-Based Approach to Predictive
Policing*](https://doi.org/10.4230/LIPIcs.CP.2025.29).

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

**Scope — model training is NOT done here.** As stated in the paper
(Section *Training Protocol*), all four spatiotemporal architectures —
`convLSTM`, `PredRNN`, `PredRNN++`, and `SimVP` — were trained using the
publicly available implementations from the
[OpenSTL repository](https://github.com/chengtan9907/OpenSTL), with the
default architecture and training configuration, except that the number of
recurrent layers was increased from four to six. All models were trained
with cell-wise MSE loss for 300 epochs on an NVIDIA A100 GPU, using an
80%–15%–5% train/validation/test split, input length `l_input = 10` and
output length `l_output = 1` (single-step prediction). The only
training-related artifact kept here is
[`constructing data.ipynb`](constructing%20data.ipynb), which prepares the
training data (see [Methodology](#methodology)). The trained models'
test-set outputs are stored in `data/preds_by_<model>.npy` and are consumed
directly by the simulation.

Headline result (paper Table 2, PredRNN++, 10 patrol units): **26%** hit
rate for Predicted Hotspots vs **13%** for Historical Hotspots vs **4%**
for the Constraint Satisfaction baseline. The ranking of models by hit rate
(Table 3) exactly mirrors their ranking by prediction accuracy (Table 1),
with PredRNN++ best.

## Dataset Information

### Third-party source data

The raw crime observations come from the **"Crimes – 2023" dataset**
curated and published by the **City of Chicago** on the City of Chicago
Data Portal:

> https://data.cityofchicago.org/Public-Safety/Crimes-2023/xguy-4ndq

No DOI is issued for this dataset. After cleaning, the processed data
amount to **261,798 reported incidents** from 2023; only latitude,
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
| `inputs.npy` (~128 MB) | 10-frame observed histories `(336, 10, 1, 100, 100)`; only needed to *rebuild* the already-committed `preds_by_mean.npy` |
| `Crimes_-_2023.csv` (~61 MB) | raw export of the Chicago Data Portal dataset above; only needed to re-run `constructing data.ipynb` |

Experimental setup from the paper: 100×100 grid over Chicago's bounding
box; deployment circles of radius 2 km (0.018°), 76 of which lie within or
touch the city boundary; 20-minute service time per location; 48 half-hour
slots per day.

## Code Information

```
predpatrol/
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
│   ├── hotspots.py             # ML-to-CP stage 1: frames -> candidate deployment circles
│   ├── scoring.py              # ML-to-CP stage 2: per-circle risk values (vectorized)
│   ├── routing.py              # .dzn writing, MiniZinc invocation, output parsing
│   ├── evaluation.py           # routes + real crimes -> deterrence metrics
│   ├── baseline.py             # city-wide candidate locations (76 circles)
│   ├── pipeline.py             # one ICON cycle / full simulation orchestration
│   └── viz.py                  # hotspot maps and route plots
└── scripts/
    ├── run_experiment.py       # Predicted / Historical Hotspots CLI
    ├── run_satisfy_baseline.py # Constraint Satisfaction baseline CLI
    ├── build_mean_frames.py    # builds the Historical Hotspots frames
    └── plot_solutions.py       # re-plot stored solver outputs (no re-solving)
```

Every component of the paper's framework (Algorithm 1) corresponds to
concrete code in this repository:

| Paper component | Paper role | Code |
|---|---|---|
| `World-to-ML` (Algorithm 2) | Segment raw crimes by (week, day, slot), estimate KDE, integrate over grid cells, apply q-quantile transform (q = 20), reorganize into slot-specific sequences | [`constructing data.ipynb`](constructing%20data.ipynb) |
| ML module / `applyXLearn` (Algorithm 3) | Train and run the spatiotemporal forecasting models | **External — OpenSTL** (outputs saved as `data/preds_by_<model>.npy`) |
| `ML-to-CP` (Algorithm 4) | Threshold predictions into hotspots, generate candidate circles, compute per-circle risk values r(i,s) | [`src/predpatrol/hotspots.py`](src/predpatrol/hotspots.py), [`src/predpatrol/scoring.py`](src/predpatrol/scoring.py) |
| CP module (constraints 1–8, objective 9) | Team-orienteering VRP: maximize risk coverage under travel/service-time constraints | [`solver/patrol_routing.mzn`](solver/patrol_routing.mzn), driven by [`src/predpatrol/routing.py`](src/predpatrol/routing.py) |
| `Apply-to-World` / evaluation | Count deterred crimes (crime inside a visited circle during the visit) | [`src/predpatrol/evaluation.py`](src/predpatrol/evaluation.py) |
| ICON loop cycle | One 3-hour planning horizon = 6 consecutive 30-minute slots | [`src/predpatrol/pipeline.py`](src/predpatrol/pipeline.py) (`run_episode`) |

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

**MiniZinc** — the [MiniZinc CLI](https://www.minizinc.org/) must be on
your PATH with the `cp-sat` (OR-Tools) solver to solve routing instances
yourself. Re-evaluating stored solver outputs (`--cached-results`) needs no
MiniZinc.

**Not needed here:** PyTorch / OpenSTL / a GPU — model training happened
externally (see [Description](#description)); its outputs are committed in
`data/`. The simulation itself runs on an ordinary CPU (the paper used an
Intel Core i7-12700H with 32 GB RAM under Windows 64-bit).

## Usage Instructions

### Installation

```bash
git clone https://github.com/IsmailBData/predpatrol.git
cd predpatrol
pip install -e .
# optional, for shapefile-based city clipping in the baseline:
pip install -e ".[geo]"
```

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
committed (`data/preds_by_mean.npy`); to rebuild them from `inputs.npy`
run `python scripts/build_mean_frames.py`. Then:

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

### Adding a new prediction model

1. Train it (e.g. in OpenSTL) and export the test-set predictions as
   `data/preds_by_<name>.npy` with shape `(336, 1, 1, 100, 100)`.
2. Create `configs/models/<name>.yaml`:

```yaml
model: <name>
# optional: cycles whose noisy slots should be skipped during hotspot
# extraction — {cycle start frame: [slot indices 0-5]}
exceptions:
  102: [4, 5]
```

3. `python scripts/run_experiment.py --model <name> --vehicles 10`

## Methodology

### Data processing — `World-to-ML` (`constructing data.ipynb`)

The notebook implements the paper's `World-to-ML` channel (Algorithm 2) and
produces the dataset the models were trained on in OpenSTL:

1. **Cleaning & indexing.** Raw incidents from the City of Chicago Data
   Portal (2023; 261,798 records after cleaning) are tagged with ISO week
   (`week 1`–`week 52`), day of week, and one of 48 half-hour slots.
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
- The scoring threshold (88.5th percentile) is computed **per frame**; the
  original research notebooks accidentally reused the threshold of the last
  processed frame.
- Circle-risk scoring is vectorized (~100× faster than the notebook loops)
  and reproduces the notebook's integer scaling exactly.
- [`scripts/build_mean_frames.py`](scripts/build_mean_frames.py) verifies
  that every 10-frame history is precisely the slot-major predecessor
  sequence of its target frame before averaging.

## Citations

If you use this code or data, please cite the extended article and/or the
conference version:

```bibtex
@article{elabbassi2026predpatrol,
  title   = {From Crime Forecasting to Smart Patrol Deployment:
             An Inductive Constraint Programming Approach},
  author  = {Elabbassi, Ismail and Mechqrane, Younes},
  year    = {2026},
  note    = {Under review at PeerJ Computer Science},
}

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

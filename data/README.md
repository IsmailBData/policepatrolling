# Data directory

Everything needed to reproduce the paper's results is committed to the
repository:

| file | size | description |
|---|---|---|
| `preds_by_predrnnpp.npy` | ~13 MB | PredRNN++ predicted risk frames `(336, 1, 1, 100, 100)` — the 336 frames of the evaluation week (week 49 of 2023) |
| `preds_by_predrnn.npy` | ~13 MB | PredRNN predictions |
| `preds_by_convlstm.npy` | ~13 MB | convLSTM predictions |
| `preds_by_simvp.npy` | ~13 MB | SimVP predictions |
| `preds_by_mean.npy` | ~13 MB | historical-average frames (Historical Hotspots approach) built by `scripts/build_mean_frames.py` — no prediction model |
| `crimes.csv` | ~81 MB | processed ground-truth Chicago crimes: `ID`, `week`, `day`, `slot`, `Longitude`, `Latitude`, `time_column` |
| `ytest_label.npy` | 113 KB | frame metadata `(336, 1, 4)`: (id, week, day, slot) |
| `Xtest_label.npy` | ~1.1 MB | labels of the 10-frame input histories `(336, 10, 4)` |
| `travel_times.pkl` | 254 KB | dict `((lon1, lat1), (lon2, lat2)) -> travel minutes` (OSMnx, 60 km/h) |

Two files are **not** committed:

| file | size | why / where to get it |
|---|---|---|
| `inputs.npy` | ~128 MB | exceeds GitHub's 100 MB per-file limit. The 10-frame observed histories `(336, 10, 1, 100, 100)`, written by `training/train.py` as `work_dirs/custom_exp/saved/inputs.npy`. **Not distributed, and not needed for any result**: `preds_by_mean.npy` is already committed, and `scripts/build_mean_frames.py` reconstructs the same histories directly from `slot_sequences.npy` (verified to reproduce `preds_by_mean.npy` bit for bit). Pass `--inputs` to that script to use a copy of this file instead. |
| `Crimes_-_2023.csv` | ~61 MB | raw export of the ["Crimes - 2023" dataset](https://data.cityofchicago.org/Public-Safety/Crimes-2023/xguy-4ndq) from the City of Chicago Data Portal; only needed to re-run `constructing data.ipynb`. |


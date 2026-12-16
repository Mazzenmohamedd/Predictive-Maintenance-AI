# Predictive Maintenance AI (NASA C-MAPSS)

## How to run

From a fresh clone, in the project folder (Python 3.11 or newer):

```bash
python -m venv .venv
.venv\Scripts\activate              # Windows; on Linux / macOS: source .venv/bin/activate
pip install -r requirements.txt     # everything: models, API, dashboard and tests
python download_data.py             # the C-MAPSS data into data/processed/
python run.py                       # starts the API and the dashboard together
```

- Dashboard: http://localhost:8501
- API docs (try every endpoint in the browser): http://127.0.0.1:8000/docs
- `Ctrl+C` stops both.

The trained models are in `models/`, so nothing has to be trained first. The first request for a dataset takes a few seconds while its data is prepared.

To run the two parts on their own instead: `uvicorn api.main:app` and, in a second terminal, `streamlit run app/main.py`.

Tests: `python -m pytest -q`.

## Data

We use the cleaned C-MAPSS version on Hugging Face:
https://huggingface.co/datasets/SoyVitou/NASA-C-MAPSS-Turbofan-Engine

Download the `processed/` folder and put it in `data/` so the paths look like this:

```
data/processed/FD001/train.parquet
data/processed/FD001/test.parquet
data/processed/FD002/...
data/processed/FD004/...
```

Or just run (on Colab add `!` before it):

```bash
python download_data.py
```

## Usage

```python
from windows import get_dataloaders
train_loader, val_loader, test_loader = get_dataloaders("FD002")
```

Every dataset gives `X = (n_windows, 50, 14)` and `y = (n_windows,)`.


## XGBoost Baseline

`models/XGBoostBaseline.ipynb` trains one XGBoost regressor per dataset (FD001, FD002, FD004) as a classical reference for the deep learning models.

- Each sensor in the window is summarised by its last value, mean and slope (14 x 3 = 42 features).
- RUL is capped at 125 for train, validation **and test**, so every model is scored the same way.
- Early stopping on the validation set (lr 0.05, max_depth 4, up to 4000 trees).

Test results (val and test are saved to `evaluation/xgboost_results/xgb_metrics.csv`):

| Dataset | MAE | RMSE | NASA Score |
|---|---|---|---|
| FD001 | 9.49 | 12.86 | 263.10 |
| FD002 | 9.93 | 13.89 | 807.57 |
| FD004 | 10.55 | 14.99 | 1119.27 |

XGBoost does best on FD001 (one operating condition) and is weaker on FD002 and FD004 (six operating conditions), where sequence models are expected to do better.

Run the notebook top to bottom. Models are saved to `artifacts/xgboost/` (not committed).

## Evaluation

All models are scored with the same function, `evaluation/evaluate.py`:

```python
from evaluate import evaluate
table = evaluate(val_pred, test_pred, "FD001")   # predictions for the val and test windows
```

It loads the true RUL of the dataset's validation and test windows (in the order `windows.py` builds them) and returns a table with one row per split: `Dataset, Split, MAE, RMSE, NASA Score`. The metrics themselves are in `evaluation/metrics.py`. The validation NASA score is a sum over thousands of windows, so it is much larger than the test score (one window per engine) and should only be compared between models, not with the test score.

Tests: `pytest tests/test_evaluate.py`.

## LSTM

`models.py` has the LSTM (2 layers, hidden size 64, dropout 0.2). `train.py` trains any model with early stopping (patience 10), keeps the best epoch and draws the loss curves. It uses the GPU when there is one.

**Ensemble:** every model is trained 5 times with seeds 42-46 and the final prediction is the average of the 5. One training run moves the test RMSE by up to about 0.6, and averaging cancels much of that noise.

```bash
python train.py lstm       # LSTM on FD001, FD002 and FD004
python train.py lstm FD001 # one dataset
```

Tests: `pytest tests/test_models.py`. Val and test metrics come from `evaluate.py`. The report section is in `reports/lstm_section.md`.

Each `models/lstm_FD00X.pt` holds the 5 models of the ensemble with their settings; results and loss plots go to `evaluation/lstm_results/`. To use a saved ensemble:

```python
import train
models = train.load_ensemble("models/lstm_FD001.pt")   # works on CPU and GPU
rul = train.predict_ensemble(models, loader)
```

Test results:

| Dataset | MAE | RMSE | NASA Score |
|---|---|---|---|
| FD001 | 9.22 | 13.09 | 304.39 |
| FD002 | 9.30 | 12.71 | 674.07 |
| FD004 | 9.72 | 13.57 | 828.66 |

The LSTM beats XGBoost on FD002 and FD004 (six operating conditions) and is worse on FD001 (one condition), where the XGBoost summary features are already enough.

## GRU

`models.py` also has a GRU with the same interface and the same settings as the LSTM (2 layers, hidden size 64, dropout 0.2), trained by the same `train.py`:

```bash
python train.py gru        # GRU on FD001, FD002 and FD004
python train.py gru FD004  # one dataset
```

It is also a 5-seed ensemble. Models are saved to `models/gru_FD00X.pt`, results and loss plots to `evaluation/gru_results/`.

Test results (RMSE / NASA score) for all three models:

| Dataset | XGBoost | LSTM | GRU |
|---|---|---|---|
| FD001 | **12.86** / **263.10** | 13.09 / 304.39 | 13.16 / 311.07 |
| FD002 | 13.89 / 807.57 | 12.71 / 674.07 | **12.45** / **662.73** |
| FD004 | 14.99 / 1119.27 | 13.57 / **828.66** | **13.56** / 865.60 |

The LSTM and the GRU are about equal: the gaps between them (0.01 to 0.26 RMSE) are small. Both beat XGBoost on FD002 and FD004 (six operating conditions); XGBoost is still best on FD001 (one condition), where its summary features are already enough, although the ensemble closed most of the gap (from 0.96 to 0.23 RMSE for the LSTM).

### Ensemble and scheduler experiment

Before adding the ensemble we compared, for both models, one run (seed 42), the average of 5 seeds, and the same with a learning-rate scheduler (ReduceLROnPlateau, factor 0.5, patience 3). Decisions were made on validation RMSE.

| Model | Dataset | Val RMSE one run | Val RMSE ensemble | Val RMSE ensemble + scheduler | Test RMSE one run | Test RMSE ensemble |
|---|---|---|---|---|---|---|
| LSTM | FD001 | 12.01 | 11.82 | 11.67 | 13.82 | 13.09 |
| LSTM | FD002 | 14.26 | 13.67 | 13.76 | 12.63 | 12.71 |
| LSTM | FD004 | 12.75 | 12.52 | 12.55 | 14.21 | 13.57 |
| GRU | FD001 | 11.56 | 11.34 | 11.30 | 13.34 | 13.16 |
| GRU | FD002 | 13.67 | 13.46 | 13.47 | 12.62 | 12.45 |
| GRU | FD004 | 12.62 | 12.33 | 12.33 | 13.89 | 13.56 |

- The ensemble improved validation RMSE in all 6 cases and test RMSE in 5 of 6, so it was kept.
- The scheduler did not help on validation (better in 2 cases, worse in 3, equal in 1), probably because early stopping already keeps the best epoch, so it was left out.

## Model comparison

`compare.py` loads the saved XGBoost, LSTM and GRU models, scores them all with `evaluate.py` and draws the actual vs predicted plots:

```bash
python compare.py
```

It needs `models/lstm_*.pt`, `models/gru_*.pt` and `artifacts/xgboost/xgb_*.json` (run the XGBoost notebook first; `artifacts/` is not committed).

- `results/comparison.csv`: one row per dataset, model and split (`Dataset, Model, Split, MAE, RMSE, NASA Score`).
- `results/plots/FD00X_test_actual_vs_predicted.png`: predicted vs actual RUL of every test engine, one panel per model. Points above the grey line are late predictions, which are the risky ones.
- `results/plots/FD00X_engines_actual_vs_predicted.png`: predicted RUL along the whole life of 4 validation engines (short to long life) against the true RUL.

What the plots show:

- All three models follow the true RUL closely in the last ~50 cycles before failure, which is where it matters most.
- Errors are largest early in the life, while the true RUL is still flat at the 125 cap and the sensors barely change. Test engines whose true RUL is at the cap are often predicted too low (down to about 70-80), which is the safe direction.
- XGBoost's curve is more jagged; the LSTM and GRU ensembles are smoother.

Tests: `pytest tests/test_compare.py`.

## Backend (FastAPI + SQLite)

```bash
uvicorn api.main:app --reload        # from the project folder (or python run.py for API + dashboard)
```

Interactive docs (try every endpoint in the browser): http://127.0.0.1:8000/docs

- `predict.py`: `predict_rul(window, dataset)` loads the saved ensemble of that dataset and returns the RUL; `health_status(rul)` turns it into `Healthy` / `Warning` / `Critical`; `predict_engine(dataset, engine, cycle)` cuts the window of a test engine at any cycle and predicts it. Test engines are prepared exactly like in training (same conditions, scalers and padding), so the API gives the same numbers as `comparison.csv`.
- `api/database.py`: SQLite file `maintai.db` (not committed) with two tables, `predictions` (every prediction) and `alerts`.
- `api/main.py`: the endpoints below. Every endpoint takes the dataset name; the model is `gru` by default (`config.API_MODEL`) and `?model=lstm` switches it.

| Endpoint | Returns |
|---|---|
| `GET /datasets` | `["FD001", "FD002", "FD004"]` |
| `GET /settings` | window size, RUL cap, health thresholds, default model |
| `GET /datasets/{dataset}/engines` | test engines and how many cycles each has |
| `GET /datasets/{dataset}/engines/{engine}/sensors` | raw sensor readings per cycle (for charts) |
| `GET /datasets/{dataset}/engines/{engine}/predict?cycle=120` | `rul`, `status`, `true_rul`, `new_alert` at that cycle (default: last cycle); saved in the database |
| `POST /datasets/{dataset}/predict` | prediction from a window you send (`{"window": [[...], ...]}`, 50 x n_sensors, scaled) |
| `GET /comparison?dataset=FD001` | rows of `results/comparison.csv` |
| `GET /predictions?dataset=&engine=` | latest saved predictions |
| `GET /alerts?dataset=&engine=&status=` | latest alerts |

**Health status** (set in `config.py`): RUL > 70 is `Healthy`, 30 < RUL <= 70 is `Warning`, RUL <= 30 is `Critical`. They are a project choice, not an official standard. We started from the C-MAPSS health states of Dong et al., *A Multi-Class Predictive Maintenance Framework for Jet Engines Using the C-MAPSS Dataset*, Machines 2026, 14(6), 695 (30 / 80), then compared several thresholds on our GRU's predictions:

| Thresholds (Critical / Warning) | Status accuracy, test | Status accuracy, val | Critical engines caught (test) | Predicted healthier than reality (test) |
|---|---|---|---|---|
| **30 / 70 (chosen)** | **91.5%** | 90.5% | 94.4% | **4.5%** |
| 30 / 80 (Dong et al.) | 88.6% | 89.2% | 94.4% | 6.1% |
| 40 / 90 | 86.1% | 85.7% | **95.8%** | 8.0% |
| 20 / 70 | 91.1% | **91.3%** | 85.4% | 5.6% |

30 / 70 catches Critical engines exactly as well as 30 / 80 but makes fewer mistakes overall and fewer dangerous ones, because our models are most accurate at low RUL. Details in `reports/backend_section.md`.

**Alerts:** a prediction creates an alert only when the engine enters `Warning` or `Critical` (its status differs from its last alert), so a simulation that predicts every cycle does not create an alert per cycle.

**For the simulation page:** call `/predict?cycle=c` for c = 1, 2, 3 ... The backend cuts the window and pads the first 49 cycles, so the dashboard never needs to know the window size or the scaling. One prediction takes about 25 ms.

Tests: `pytest tests/test_backend.py` (one of them checks that the API reproduces the FD001 test RMSE from `comparison.csv`). The report section is in `reports/backend_section.md`.

## Dashboard (Streamlit)

```bash
python run.py                        # the API and the dashboard, http://localhost:8501
```

A dark, interactive dashboard on top of the API, with a top bar for the pages and one dataset and model choice that every page uses. Every number on it comes from the API.

**01 · Overview.** It shows fleet health for the chosen dataset:
- KPI cards: fleet health, total engines, the Healthy / Warning / Critical counts and the average predicted RUL.
- The predicted RUL of every engine, coloured by status. Click a bar to open that engine in the simulator.
- The engines that need attention, the recent alerts, and the models' test RMSE.

**02 · 3D Engine Simulator.** This page is an interactive 3D turbofan built with three.js (fan, LPC, HPC, combustor, HPT, LPT):
- Drag to rotate, scroll to zoom, and click a part to see its live sensor readings.
- Play, pause and step through the engine's life cycle by cycle, at several speeds. The predicted RUL, status and RUL chart update as it plays, and an alert pops up when the status changes.
- An exploded view slides the parts apart, and the part names can be shown or hidden.
- The side panel keeps three things apart: (1) the **RUL prediction**, the only model output, which alone sets Healthy / Warning / Critical; (2) the **dataset fault context**, the fault modes the dataset simulates (HPC; HPC or fan in FD004), with no per-engine label; (3) **sensor degradation indicators**, how far each part's sensors have moved from the engine's first 30 cycles, compared with how far they move by failure on the training engines (`health.py`).
- The whole engine takes the colour of the predicted status (green Healthy, amber Warning, red Critical), changing smoothly as the life plays, and pulses while Critical. The model predicts one RUL for the whole engine, so no part is coloured on its own; the per-part sensor drift stays as violet bars in the side panel, labelled as a heuristic, not a diagnosis.

**03 · Sensor Analytics.** It has four tabs:
- **Sensor trends:** raw readings with a 10-cycle average, shaded where the status was Warning or Critical.
- **Operating conditions:** raw vs normalised readings coloured by condition, which shows why FD002 and FD004 are scaled per condition.
- **Degradation curves:** predicted vs true RUL, and the drift of each part over the engine's life.
- **Sensor comparison:** one sensor across several engines, lined up at their latest reading.

**04 · Live Monitoring.** It follows a live monitoring run (see *Integration and live monitoring* below):
- Start and Stop the replay of every test engine of the chosen dataset, at 1 to 100 cycles per second.
- While it runs, the page updates once a second: progress, live status counts, one marker per engine coloured and shaped by status, the alerts as they arrive (with a toast) and the fleet's status over the run.
- "Mark as seen" acknowledges the run's alerts.

**05 · Upload CSV.** Upload the raw readings of one engine (C-MAPSS columns, one engine per file) and get its predicted RUL, status and recommended action, with charts of its sensors. The ten files in `samples/` are real test engines (Healthy, Warning, Critical and a short history), and the page can use or download them in one click. Pick the matching dataset at the top first: each dataset has its own scalers.

The Overview also has a **Download maintenance report** button (CSV for Excel: every engine, most urgent first, with its action and alert count).

The API gained four things for the dashboard:
- `GET /components`: the engine parts and their sensors.
- `GET /datasets/{dataset}/fleet`: every engine at its last cycle, in one batch. The first call also logs these predictions and their alerts.
- `GET /datasets/{dataset}/engines/{engine}/trajectory`: RUL, status and part drift at every cycle.
- `?scaled=true` on `/sensors`.

three.js r147 (MIT) is bundled in `app/static/three/`, so the 3D view works without internet. Tests: `pytest tests/test_dashboard.py`; they also run each page once. The report section is in `reports/dashboard_section.md`.

## Window size

We tried windows of 30, 40 and 50 cycles (LSTM with 3 seeds each, and XGBoost). To compare them fairly, every window size was scored on the same validation windows (windows ending at cycle 50 or later). Window 50 was best for both models on all three datasets, so `config.WINDOW_SIZE = 50`. With 50, test engines shorter than 50 cycles are padded (7 in FD001, 24 in FD002, 20 in FD004).

## Integration and live monitoring

`requirements.txt` holds every dependency, and `run.py` starts the API and the dashboard with one command (see *How to run* at the top).

### Live fleet monitoring

The API replays every test engine of a dataset from its first cycle, as if the sensors sent one new reading per engine every `1/speed` seconds. Each reading is predicted (all engines in one batch), saved with the run's id, and creates an alert when the engine's status changes, with the same rule as above. It runs in a background thread (`api/monitor.py`), so the API keeps answering other requests; one run at a time. When every engine reaches its last cycle the run ends on its own.

| Endpoint | Returns |
|---|---|
| `POST /monitor/start` `{"dataset": "FD001", "model": "gru", "speed": 5}` | `run_id`. 409 if a run is already going, 404 for an unknown dataset |
| `POST /monitor/stop` | stops the run after the current cycle |
| `GET /monitor/status` | `running`, `run_id`, `dataset`, `model`, `speed`, `error`, every engine's `cycle` / `last_cycle` / `rul` / `status`, and `counts` per status |
| `GET /monitor/events?since_id=0` | alerts of the current run with an id above `since_id`, oldest first (the dashboard polls it) |

A full run ends with the same RUL as `/fleet` for every engine, and makes exactly one alert per status change (both checked by `tests/test_monitor.py` with the real model). A full FD001 run saves about 13,000 predictions.

The database gained a `monitor_runs` table (`dataset`, `model`, `speed`, `started_at`, `stopped_at`), a `run_id` column in `predictions` and `alerts` (empty outside monitoring) and an `acknowledged` column in `alerts`. An older `maintai.db` gets the new columns when the API opens it, without losing its rows.

### Other endpoints

| Endpoint | Returns |
|---|---|
| `POST /datasets/{dataset}/predict-file?model=gru` | RUL and status from an uploaded CSV of one engine's raw readings (C-MAPSS columns: `unit_id`, `cycle`, `setting_1-3` and the sensors). It is prepared exactly like the test data, so a test engine gives the same RUL as `/predict`. 422 for an empty file, a missing column, a non-numeric value, a repeated cycle or more than one engine. Not saved |
| `PATCH /alerts/{id}` | marks an alert as seen (404 if there is no such alert) |
| `PATCH /alerts` `{"ids": [1, 2, 3]}` | marks several alerts as seen in one call; returns how many were found |
| `GET /alerts/summary?dataset=FD001` | `{"Warning": {"seen": n, "unseen": n}, "Critical": {...}}` (all datasets without `dataset`) |
| `GET /reports/maintenance?dataset=FD001&model=gru` | CSV download of every test engine at its last cycle, lowest RUL first: `engine, cycles, predicted_rul, status, action, alerts`. The action is `maintain now` (Critical), `plan within N cycles` (Warning, N = cycles left before it turns Critical) or `no action` (Healthy) |

Tests: `pytest tests/test_end_to_end.py tests/test_monitor.py`. The end-to-end tests run on all three datasets with the real models: a Healthy then a Critical prediction gives exactly one alert, `/fleet` reproduces the test RMSE of `comparison.csv`, the CSV upload gives the same RUL as `/predict`, and the report matches the fleet. The report section is in `reports/integration_monitoring_section.md`.

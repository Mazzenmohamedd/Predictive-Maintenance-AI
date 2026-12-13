# Backend: prediction, API and database (member 6)

## Goal

Serve the trained models to the dashboard: for any dataset, engine and cycle, return the predicted RUL and a health status, save every prediction, and keep a list of alerts.

## Prediction (`predict.py`)

- `predict_rul(window, dataset, model_name="gru") -> float`: loads the saved 5-seed ensemble of that dataset once (cached) and returns the average prediction for one window of 50 cycles x n sensors.
- `health_status(rul) -> str`: `Critical` if RUL <= 30, `Warning` if RUL <= 70, otherwise `Healthy`. The thresholds are in `config.py` and are our own rules for this project, not an official standard.
- `predict_engine(dataset, engine, cycle)`: takes the last 50 cycles of a test engine up to `cycle` and predicts them. Engines that have run fewer than 50 cycles are padded by repeating their first reading, the same way the test windows were built in training.
- The test data goes through the same functions as in training (`load_and_clean`, `split_and_scale`), so the operating conditions, dropped sensors and scalers are identical. Check: predicting the last cycle of all 100 FD001 test engines through the API gives an RMSE of 13.16, the same as the GRU result in `comparison.csv`.
- The GRU is the default model because it was best or equal-best on FD002 and FD004; `?model=lstm` switches to the LSTM. XGBoost is not served, because its model files are in `artifacts/` and are not committed.

## API (`api/main.py`, FastAPI)

| Endpoint | Purpose |
|---|---|
| `GET /datasets`, `GET /settings` | dataset list; window size, RUL cap, thresholds |
| `GET /datasets/{dataset}/engines` | test engines and their number of cycles |
| `GET /datasets/{dataset}/engines/{engine}/sensors` | raw sensor readings for the charts |
| `GET /datasets/{dataset}/engines/{engine}/predict?cycle=` | RUL, status and true RUL at a cycle; saved |
| `POST /datasets/{dataset}/predict` | prediction from a window sent by the client |
| `GET /comparison` | XGBoost vs LSTM vs GRU metrics |
| `GET /predictions`, `GET /alerts` | saved predictions and alerts, filterable by dataset, engine and status |

Wrong input gives a clear error: an unknown dataset or engine returns 404, and a cycle outside the engine's life or an unknown model returns 422. One prediction takes about 25 ms.

## Database (`api/database.py`, SQLite)

Two tables, `predictions` and `alerts`, each with time, dataset, engine, cycle, model, RUL and status. An alert is saved only when an engine's status becomes Warning or Critical and differs from its previous alert, so a cycle-by-cycle simulation creates one alert per status change instead of one per cycle. The database file (`maintai.db`) is created on first use and is not committed.

## Tests (`tests/test_backend.py`)

- Health status at and around both thresholds.
- Every prediction is saved; alerts are created only on a status change; filters work.
- Every endpoint returns the expected data, and bad requests return 404 / 422.
- Sensors are returned unscaled; a window sent with POST gives the same RUL as the engine endpoint.
- Simulating an engine that wears out (FD001 engine 31) ends in a Critical alert, with no repeated alerts in a row.
- The API reproduces the FD001 GRU test RMSE from `comparison.csv`.

The API tests use a temporary database, so they never touch the real one.

## Limitations

- The engines come from the test set, which stops before failure, so some engines never reach Warning or Critical. Engines with a small final RUL (for example FD001 engines 31 and 34) are good for a demo.
- The thresholds (30 / 70) are a team choice and can be changed in `config.py` without touching the code.
- No authentication: the API is meant to run locally next to the dashboard.

# Integration and Live Monitoring

## 1. Overview

This section covers the integration and monitoring features implemented for the MaintAI Predictive Maintenance System.

The main goal is to provide a complete execution workflow, support real-time engine monitoring simulation, expose prediction and alert APIs, and generate maintenance reports.

## 2. Project Setup and Execution

### Dependencies

A root-level `requirements.txt` file is provided to install the project dependencies.

Install dependencies using:

```bash
python -m pip install -r requirements.txt
```

### Running the Application

The project can be started using a single command:

```bash
python run.py
```

The run script:
- Starts the FastAPI backend using Uvicorn.
- Waits for the API to become available.
- Starts the Streamlit dashboard.
- Stops both processes when Ctrl+C is pressed.

Application URLs:

- Dashboard: http://localhost:8501
- API: http://127.0.0.1:8000
- API Documentation: http://127.0.0.1:8000/docs

## 3. Live Monitoring

Live Monitoring simulates the operation of all engines in a selected test dataset.

For every monitoring cycle, the system:
1. Retrieves the next sensor reading for each active engine.
2. Builds the corresponding input windows.
3. Predicts RUL values using the selected model.
4. Calculates the health status.
5. Saves predictions in the SQLite database.
6. Generates alerts when the engine status changes.

Predictions are processed in batches using `predict.engine_windows` and `predict.predict_windows`.

The monitoring process runs in a background thread, allowing the API to remain responsive. The thread keeps one database connection for the whole run and commits once per cycle, after all the engines of that cycle are saved.

### Monitoring API Endpoints

| Method | Endpoint | Description |
|---|---|---|
| POST | `/monitor/start` | Start a monitoring run |
| POST | `/monitor/stop` | Stop the current run |
| GET | `/monitor/status` | Retrieve monitoring status |
| GET | `/monitor/events` | Retrieve new monitoring alerts |

Example start request:

```json
{
  "dataset": "FD001",
  "model": "gru",
  "speed": 5
}
```

The start endpoint returns a unique `run_id`.

The system prevents multiple monitoring runs from running simultaneously (a second start returns HTTP 409) and automatically stops when all engines reach their final cycle. A stop request ends the run after the current cycle, and the next start gets a new `run_id`.

A full FD001 run with the GRU was checked against the rest of the system:

- The last RUL of every engine equals the RUL from `/datasets/FD001/fleet` (largest difference 0.03 cycles, from batching).
- The number of alerts equals the number of status changes (69 of 69).
- The run saves one prediction per engine per cycle, about 13,000 rows for FD001.

## 4. Database Integration

The SQLite database stores predictions, alerts, and monitoring runs.

### Database Tables

- `predictions`: Stores engine predictions and their associated monitoring run IDs.
- `alerts`: Stores health-status alerts, run IDs, and acknowledgement information.
- `monitor_runs`: Stores monitoring run details, including dataset, model, speed, start time, and stop time.

Database migrations add the required columns while preserving existing records.

## 5. CSV Prediction Upload

A CSV upload endpoint allows users to submit sensor readings for a single engine.

Endpoint:

`POST /datasets/{dataset}/predict-file`

The endpoint:
- Validates the uploaded CSV file.
- Checks the required sensor and setting columns.
- Rejects empty files, missing columns, non-numeric values, repeated cycles and files containing multiple engines (HTTP 422).
- Prepares the readings with `predict.window_from_raw`, the same operating conditions, scalers and padding as the test data.
- Predicts RUL with the chosen model (`?model=gru` by default, or `lstm`) and returns the health status.

Uploading the raw readings of a test engine gives the same RUL as `/datasets/{dataset}/engines/{engine}/predict` (checked on engines of FD001, FD002 and FD004, with both models).

## 6. Alert Management

### Acknowledge an Alert

`PATCH /alerts/{id}`

Marks an alert as acknowledged.

Returns HTTP 404 if the alert does not exist.

### Alert Summary

`GET /alerts/summary?dataset=FD001`

Returns Warning and Critical alert counts, divided into:

- Seen (acknowledged).
- Unseen (not acknowledged).

## 7. Maintenance Report

Endpoint:

`GET /reports/maintenance?dataset=FD001&model=gru`

Generates a downloadable CSV maintenance report of every test engine at its last cycle. The RUL and status come from the same batch prediction as `/fleet` (`predict.predict_fleet`), so the report is complete and current even when nothing was predicted before or a monitoring run was stopped early. Only the alert count comes from the database.

| Column | Content |
|---|---|
| `engine`, `cycles` | Engine ID and the number of cycles it has run |
| `predicted_rul`, `status` | Predicted RUL and health status |
| `action` | `maintain now` (Critical), `plan within N cycles` (Warning, N = cycles left before it turns Critical), `no action` (Healthy) |
| `alerts` | Number of alerts of the engine for this dataset and model |

Results are sorted by predicted RUL in ascending order (most urgent first).

## 8. Testing and Validation

`tests/test_monitor.py` (13 tests):
- Monitoring logic with a fake model: start, no two runs at once, stop, alerts, invalid dataset, model and speed, the run saved in `monitor_runs`.
- An older database gets the new columns without losing its rows.
- Alert acknowledgement and summary through the API, and the input checks of the monitoring endpoints.
- With the real GRU: a full FD001 run ends at the `/fleet` RUL of every engine with one alert per status change, while the API keeps answering; a run can be stopped early and restarted with a new `run_id`.

`tests/test_end_to_end.py` (16 tests, on FD001, FD002 and FD004 with the real models):
- An engine predicted Healthy and then Critical through the API creates exactly one alert.
- The RMSE of `/fleet` reproduces the test RMSE of `results/comparison.csv` for both models.
- The CSV upload gives the same RUL as `/predict`, also for a history shorter than the window, and rejects bad files with HTTP 422.
- The maintenance report lists every engine with the current fleet prediction and the right action, and counts alerts.

### Test Results

Full project test suite: `73 passed`.

## 9. Conclusion

The integration work connects the prediction pipeline, FastAPI backend, SQLite database, and Streamlit dashboard into a unified application.

The system supports background engine monitoring, automated prediction storage, alert management, CSV-based predictions, and downloadable maintenance reports.

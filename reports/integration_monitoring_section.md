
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

The monitoring process runs in a background thread, allowing the API to remain responsive.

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

The system prevents multiple monitoring runs from running simultaneously and automatically stops when all engines reach their final cycle.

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
- Rejects empty files.
- Rejects files containing multiple engines.
- Applies the same preprocessing pipeline and saved artifacts.
- Predicts RUL and returns the health status.

Invalid input returns HTTP 422.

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

Generates a downloadable CSV maintenance report.

The report contains:

- Engine ID
- Number of cycles
- Predicted RUL
- Health status
- Recommended maintenance action
- Number of alerts

Results are sorted by predicted RUL in ascending order.

## 8. Testing and Validation

The monitoring functionality is covered by automated tests in:

`tests/test_monitor.py`

The tests cover:
- Starting a monitoring run.
- Preventing multiple simultaneous runs.
- Stopping monitoring.
- Creating alerts.
- Invalid dataset validation.
- Invalid model validation.
- Invalid speed validation.

CSV upload validation was also tested for:
- Valid single-engine CSV.
- Multiple-engine CSV.
- Empty CSV.
- Missing required columns.

### Test Results

Monitoring tests:

`7 passed`

Full project test suite:

`49 passed, 2 skipped`

The API, dashboard, CSV prediction endpoint, and monitoring functionality were also manually tested.

## 9. Conclusion

The integration work connects the prediction pipeline, FastAPI backend, SQLite database, and Streamlit dashboard into a unified application.

The system supports background engine monitoring, automated prediction storage, alert management, CSV-based predictions, and downloadable maintenance reports.

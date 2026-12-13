# Backend: prediction, API and database (member 6)

## Goal

Serve the trained models to the dashboard: for any dataset, engine and cycle, return the predicted RUL and a health status, save every prediction, and keep a list of alerts.

## Prediction (`predict.py`)

- `predict_rul(window, dataset, model_name="gru") -> float`: loads the saved 5-seed ensemble of that dataset once (cached) and returns the average prediction for one window of 50 cycles x n sensors.
- `health_status(rul) -> str`: `Critical` if RUL <= 30, `Warning` if RUL <= 70, otherwise `Healthy`. The thresholds are in `config.py`.

| Status | RUL | Meaning |
|---|---|---|
| Healthy | > 70 | The engine is in good condition; no maintenance needed now. |
| Warning | 30 < RUL <= 70 | Degradation has started; monitor more closely and plan maintenance. |
| Critical | <= 30 | The engine is near the end of its life; maintenance is needed with high priority. |

The thresholds are a project choice, not an official standard. How they were chosen is explained in the next section.
- `predict_engine(dataset, engine, cycle)`: takes the last 50 cycles of a test engine up to `cycle` and predicts them. Engines that have run fewer than 50 cycles are padded by repeating their first reading, the same way the test windows were built in training.
- The test data goes through the same functions as in training (`load_and_clean`, `split_and_scale`), so the operating conditions, dropped sensors and scalers are identical. Check: predicting the last cycle of all 100 FD001 test engines through the API gives an RMSE of 13.16, the same as the GRU result in `comparison.csv`.
- The GRU is the default model because it was best or equal-best on FD002 and FD004; `?model=lstm` switches to the LSTM. XGBoost is not served, because its model files are in `artifacts/` and are not committed.

## Choosing the health thresholds

We started from the health states that Dong et al. [1] use for C-MAPSS: Normal (RUL > 80), Warning (31-80) and Fault (RUL <= 30). We renamed Normal and Fault to Healthy and Critical, as the project plan asks. The paper itself treats these boundaries as a choice and also tests stricter (90 / 40) and looser (70 / 20) ones, so we checked which boundaries suit our models.

**Method.** For each pair of thresholds, the true RUL and the GRU ensemble's predicted RUL were both turned into a status, and the two were compared. This was done on all validation windows (about 20,000 windows over FD001, FD002 and FD004) and on the last window of every test engine (607 engines). The numbers below are averages over the three datasets.

- *Status accuracy*: how often the predicted status equals the true status.
- *Critical engines caught*: of the windows whose true status is Critical, the share predicted Critical.
- *Predicted healthier than reality*: the predicted status is better than the true one (for example Healthy when the engine is really in Warning). This is the dangerous mistake, because maintenance would come too late.
- *Predicted worse than reality*: the opposite. It is safe but leads to early maintenance.

| Thresholds (Critical / Warning) | Accuracy, test | Accuracy, val | Critical caught, test | Critical caught, val | Healthier than reality, test | Healthier than reality, val | Worse than reality, test |
|---|---|---|---|---|---|---|---|
| **30 / 70 (chosen)** | **91.5%** | 90.5% | 94.4% | **90.1%** | **4.5%** | 6.8% | 4.0% |
| 30 / 80 (Dong et al.) | 88.6% | 89.2% | 94.4% | **90.1%** | 6.1% | 7.7% | 5.3% |
| 40 / 90 | 86.1% | 85.7% | **95.8%** | 89.1% | 8.0% | 9.6% | 6.0% |
| 20 / 70 | 91.1% | **91.3%** | 85.4% | 88.8% | 5.6% | **6.3%** | **3.2%** |

**Decision: 30 / 70.**

- It catches Critical engines exactly as well as the paper's 30 / 80 (the Critical boundary is the same), but it gets the status right more often (91.5% vs 88.6% on test) and makes fewer dangerous mistakes (4.5% vs 6.1%).
- The reason is how our models err: they are very accurate at low RUL and less accurate near the 125 cap (see the actual vs predicted plots). A Warning boundary at 80 sits in the less accurate region, so Warning engines are more often called Healthy.
- 20 / 70 is slightly better on validation accuracy but catches far fewer Critical engines on test (85.4%), which is the most important number. 40 / 90 catches a few more Critical engines but is wrong much more often.
- In no setting was a Critical engine ever predicted Healthy.

Limitation: the comparison uses one model (the GRU) and the test set has few Critical engines, so small differences in "Critical caught" on test should not be over-read.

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
- The thresholds (30 / 70) were chosen on our own models' accuracy; another choice can be made in `config.py` without touching the code.
- No authentication: the API is meant to run locally next to the dashboard.

## References

[1] B. Dong, X. Zhang, L. Hou, C. Yan, Y. Feng, W. Zhu, L. Lin, "A Multi-Class Predictive Maintenance Framework for Jet Engines Using the C-MAPSS Dataset", *Machines*, vol. 14, no. 6, art. 695, 2026. https://doi.org/10.3390/machines14060695

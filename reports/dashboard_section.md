# Dashboard and 3D engine simulator

## Goal

Show the predictions in a way an engineer can act on: which engines need maintenance now, how an engine wore out over its life, and what its sensors were doing. Everything on the dashboard comes from the FastAPI backend, so the dashboard holds no model code.

## Structure

`streamlit run app/main.py` (with the API running) opens a dark dashboard with five pages. The dataset (FD001 / FD002 / FD004) and the model (GRU or LSTM ensemble) are chosen once under the top navigation bar and apply to every page.

- `app/main.py`: top navigation bar, dataset and model choice, and theme.
- `app/api_client.py`: the only place that calls the API. Results that do not change are cached, and a clear message is shown if the API is not running.
- `app/theme.py`: colours, cards and chart styling.
- `app/pages/`: the five pages.
- `samples/`: ten CSVs of real C-MAPSS test engines (Healthy, Warning, Critical and one short history per dataset) for the upload page.
- `app/engine3d.html`: the 3D simulator (three.js), embedded in page 02.

## Pages

**01 · Overview (fleet health).**
- KPI cards: fleet health (the share of Healthy engines), total engines, the Healthy / Warning / Critical counts and the average predicted RUL.
- A bar chart of every engine's predicted RUL, sorted and coloured by status, with the 30 / 70 thresholds drawn. Clicking a bar opens that engine in the simulator.
- A list of the engines that need attention and a log of recent alerts.
- A button that downloads the maintenance report (CSV for Excel): every engine, most urgent first, with its predicted RUL, status, action (maintain now / plan within N cycles / no action) and alert count.
- A small chart of the three models' test RMSE, so the user knows how far to trust the numbers.

**02 · 3D engine simulator.**
- A turbofan built from simple shapes in three.js: fan, low-pressure compressor (LPC), high-pressure compressor (HPC), combustor, high-pressure turbine (HPT) and low-pressure turbine (LPT).
- The user can rotate and zoom the engine, click any part, and pull the parts apart in an exploded view.
- A cycle player replays the engine's life: the predicted RUL, the health status, a predicted-vs-true RUL chart and the selected part's sensor readings update every cycle, and an alert appears when the status changes.
- The side panel separates (1) the RUL prediction (model output, sets the status), (2) the dataset fault context (fault modes simulated in the dataset, `health.FAULT_MODES`) and (3) the sensor degradation indicators per part.
- The whole life is predicted in one batch by the backend (`/trajectory`), so playback is smooth and the camera is never reset.

**03 · Sensor analytics.**
- Sensor trends with the Warning and Critical periods shaded.
- Operating conditions: raw vs per-condition normalised readings. In FD002 and FD004 the raw values jump between six levels and hide the wear, which is why the data is normalised per condition.
- Degradation curves: predicted vs true RUL over the engine's life, and each part's drift.
- Sensor comparison: one sensor across several engines, lined up at their latest reading.

**04 · Live monitoring.**
- A Start button asks the API to replay every test engine of the chosen dataset from its first cycle (`/monitor/start`), at 1 to 100 cycles per second; Stop ends it at any moment.
- While a run is going the page polls `/monitor/status` and `/monitor/events` once a second (a Streamlit fragment, so only this part of the page reloads) and stops polling when the run ends.
- A progress bar, live Healthy / Warning / Critical counts, a grid with one marker per engine (colour and shape by status), the alerts as they arrive, and the fleet's status counts over the run.
- Every new alert shows a toast; at high speed there is one toast per update, the newest Critical first, so the page is not flooded.
- "Mark as seen" acknowledges the run's alerts in one call (`PATCH /alerts`).
- A full FD001 run ends with the same counts as the Overview (59 Healthy, 15 Warning, 26 Critical with the GRU) after 69 alerts.

**05 · Predict from a file.**
- Upload a CSV of one engine's raw readings (C-MAPSS columns); the API prepares it exactly like the test data and returns the RUL and status (`/predict-file`).
- No file at hand? A sample engine from the test set can be used or downloaded in one click.
- Cards show the predicted RUL, status, recommended action and the engine; a note appears when the file is shorter than the window and was padded.
- Small charts of the chosen sensors over the file's cycles, with the last 50 cycles (the window the model reads) shaded.
- A bad file shows the API's reason (for example the missing columns) instead of crashing.

## Engine colour and sensor drift (`health.py`)

The models predict a single RUL for the whole engine; they do not say which part is wearing out. So the 3D engine is coloured as one piece by the predicted status: green while Healthy, amber in Warning, red in Critical (it changes smoothly and pulses while Critical). Next to it, the side panel shows a separate, simple indicator per part as bars.

1. Each part is linked to the C-MAPSS sensors that measure it:
   - Fan: Nf, NRf, BPR
   - LPC: T24
   - HPC: T30, P30, Ps30, Nc, NRc
   - Combustor: phi
   - HPT: htBleed, W31
   - LPT: T50, W32
2. A sensor's drift is the size of its move: the average of the last 20 cycles minus the average of the engine's first 30 cycles (its healthy reference). This is divided by how much that sensor typically moves between the first cycles and failure on the training engines, and capped at 100%.
3. A part's drift is the average over its sensors. No drift is shown during the first 30 cycles, while the reference is being measured.

The size of the move is used, not its direction, because some sensors (for example core speed) rise in some engines and fall in others, and FD004's two fault modes push some sensors in opposite directions.

**How the settings were chosen.** We compared the five engines closest to failure with the five healthiest:

| Averaging / reference (cycles) | Near-failure engines, FD001 | Healthy engines, FD001 | Near-failure engines, FD004 | Healthy engines, FD004 | Highest drift of a healthy engine, FD004 |
|---|---|---|---|---|---|
| 10 / 20 | 92% | 7% | 72% | 11% | 15% |
| **20 / 30 (chosen)** | 86% | 5% | 67% | 4% | **5%** |
| 30 / 30 | 79% | 4% | 62% | 4% | 4% |

20 / 30 keeps healthy engines near 5% over their whole life, while engines near failure stay far above.

**Limitation.** In C-MAPSS one fault (HPC degradation, plus fan degradation in FD004) changes almost every sensor, because the parts are linked. Near the end of life several parts therefore drift together. The bars are a visual aid, not a diagnosis of which part failed. For that reason they use their own steel-to-violet scale instead of the green / amber / red of the health status, are never painted on the 3D parts, and the page labels them "not a diagnosis". (An earlier version coloured each 3D part by its drift; near failure all parts reached 90-100% and the engine looked uniformly worn, while suggesting a per-part fault the model never predicts.)

## Tests (`tests/test_dashboard.py`)

- Windows built for every cycle at once equal the window at each cycle.
- The fleet prediction reproduces the GRU test RMSE in `comparison.csv`.
- Drift stays between 0 and 100% and is 0 during the reference cycles.
- Engines near failure drift more than healthy ones.
- The new endpoints: components, fleet (which logs its alerts only once), trajectory, and scaled sensors.
- Each dashboard page runs from start to end without errors, using Streamlit's AppTest against the real API code.
- The live monitoring page starts a real run, shows its progress, grid and status, and stops it.
- The upload page predicts a sample file with the same RUL as `/predict` and shows the right action; every sample file has one engine and the needed columns.

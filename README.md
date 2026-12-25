# MaintAI: Predictive Maintenance for Turbofan Engines

**MaintAI predicts how many flight cycles a jet engine has left before it fails, from its sensor readings, and shows the whole fleet in a live dashboard.**

It is built on the NASA C-MAPSS turbofan dataset (FD001, FD002 and FD004). LSTM and GRU ensembles predict each engine's **Remaining Useful Life (RUL)**. A FastAPI backend turns the prediction into a health status and raises alerts. A Streamlit dashboard shows the fleet, a 3D engine, the sensors, live monitoring and CSV upload.

[![MaintAI demo: how it works, then the five dashboard pages and the test results](docs/demo.webp)](docs/demo.mp4?raw=true)

**[Download the video (1:22, no sound)](docs/demo.mp4?raw=true)** · **[Documentation (PDF)](docs/MaintAI_documentation.pdf)** · **[Live app](https://maintaii.streamlit.app/)**

### What the video shows

| Time | Part | What to look at |
|---|---|---|
| 0:05 | How it works | Sensor readings are cleaned, a GRU or LSTM predicts the RUL, and the RUL becomes a health status |
| 0:13 | Overview | The health of 100 test engines, with the most urgent ones first |
| 0:26 | 3D Simulator | Engine 34 goes from Healthy (green) to Warning (amber) to Critical (red) as its predicted RUL falls |
| 0:42 | Sensors | The readings drift away from normal as the engine wears out |
| 0:50 | Live Monitoring | The whole fleet is replayed, and an alert appears when an engine enters Warning or Critical |
| 1:03 | Upload CSV | One engine's readings go in; its RUL, status and recommended action come out |
| 1:13 | Results | 91.5% correct health status and 94.4% of Critical engines caught (GRU, average of the three test sets) |

### How it fits together

The models are trained once. The app then uses them for every prediction.

![Project architecture: data, preparation, training, comparison and export, then the dashboard, the FastAPI backend, the saved files and the three health statuses](docs/images/architecture.png)

The [documentation](docs/MaintAI_documentation.pdf) explains every part in simple words: the data, XGBoost, the LSTM and GRU gates, the backend, the 3D simulator and live monitoring.

---

## Contents

1. [The problem](#the-problem)
2. [The idea](#the-idea)
3. [How to run it on your computer](#how-to-run-it-on-your-computer)
4. [A tour of the dashboard](#a-tour-of-the-dashboard)
5. [The data](#the-data)
6. [Preparing the data](#preparing-the-data)
7. [The models](#the-models)
8. [Results](#results)
9. [From a number to a decision: health status and alerts](#from-a-number-to-a-decision-health-status-and-alerts)
10. [How the system is built](#how-the-system-is-built)
11. [Making it fast: ONNX and precomputed predictions](#making-it-fast-onnx-and-precomputed-predictions)
12. [Online deployment](#online-deployment)
13. [Project structure](#project-structure)
14. [Tests](#tests)
15. [Limitations and next steps](#limitations-and-next-steps)

---

## The problem

Aircraft engines are maintained in one of two ways today:

| Approach | What happens | The cost |
|---|---|---|
| **Preventive** (fixed schedule) | Parts are replaced every N cycles, whatever their condition | Parts that still had hundreds of cycles of life are thrown away |
| **Reactive** (after a failure) | The engine is fixed once something breaks | An unplanned failure grounds the aircraft, costs much more and is a safety risk |

**Predictive maintenance** sits between the two: estimate from the sensors how long each engine has left, and plan maintenance shortly before it is needed. One cycle is one flight.

## The idea

Read an engine's recent sensor history, predict its **Remaining Useful Life**, and turn that number into a decision:

```mermaid
flowchart LR
    A["Sensors<br/>21 readings + 3 settings<br/>per cycle"] --> B["Clean & scale<br/>per operating condition"]
    B --> C["Window<br/>last 50 cycles"]
    C --> D["Model<br/>LSTM / GRU ensemble"]
    D --> E["RUL<br/>cycles left"]
    E --> F{"Status"}
    F -->|"RUL > 70"| G["Healthy<br/>no action"]
    F -->|"31 – 70"| H["Warning<br/>plan maintenance"]
    F -->|"≤ 30"| I["Critical<br/>maintain now"]
```

The same code prepares the data for training, for the API and for the dashboard, so every number on screen is exactly what the model predicts. Predicting every test engine through the API reproduces the test RMSE in `results/comparison.csv`, and a test checks this.

---

## How to run it on your computer

### What you need

- **Python 3.11 or newer** ([python.org](https://www.python.org/downloads/)); tested on 3.13. On Windows, tick *Add Python to PATH* when installing.
- **Git** ([git-scm.com](https://git-scm.com/downloads)).
- About 1 GB of free disk space for the app, more for the full setup (torch alone is about 600 MB).
- No GPU needed. The trained models are already in the repo, so nothing has to be trained first.

### Step 1: get the code

```bash
git clone https://github.com/Mazzenmohamedd/Predictive-Maintenance-AI.git
cd Predictive-Maintenance-AI
```

### Step 2: create a virtual environment

**Windows (PowerShell):**

```powershell
python -m venv .venv
.venv\Scripts\Activate.ps1
```

If PowerShell refuses to run the activation script, run `Set-ExecutionPolicy -Scope Process -ExecutionPolicy Bypass` first. This allows scripts for the current window only.

**macOS / Linux:**

```bash
python3 -m venv .venv
source .venv/bin/activate
```

You should now see `(.venv)` at the start of the prompt.

### Step 3: install the packages

Pick one:

```bash
# A. Just run the app (light, no torch): the API and the dashboard
pip install -r app/requirements.txt

# B. Everything: also training, model comparison, ONNX export and the tests
pip install -r requirements.txt
```

### Step 4: download the data

```bash
python download_data.py
```

This downloads the cleaned C-MAPSS data (about 9 MB) from Hugging Face into `data/processed/`.

### Step 5: start MaintAI

```bash
python run.py
```

This starts the API and the dashboard together. Then open:

| What | Address |
|---|---|
| **Dashboard** | http://localhost:8501 |
| API interactive docs (try every endpoint in the browser) | http://127.0.0.1:8000/docs |

Press `Ctrl+C` in the terminal to stop both. The first page for each dataset takes a few seconds while its data is prepared; after that it is fast.

To run the two parts separately instead, use two terminals:

```bash
uvicorn api.main:app            # terminal 1: the API
streamlit run app/main.py       # terminal 2: the dashboard
```

### Troubleshooting

| Problem | Fix |
|---|---|
| The dashboard says *Can't reach the MaintAI API* | The API is not running. Use `python run.py`, or start `uvicorn api.main:app` in another terminal, then reload the page |
| `FileNotFoundError` for `data/processed/...` | Run `python download_data.py` (step 4) |
| `Address already in use` / port 8000 or 8501 busy | Another copy is still running: close it, or stop it with `Ctrl+C` |
| `ModuleNotFoundError` | The virtual environment is not active (step 2), or the packages are not installed (step 3) |

---

## A tour of the dashboard

The dashboard has a top bar with five pages. The dataset (FD001, FD002 or FD004) and the model (GRU or LSTM) are chosen once at the top and apply to every page. The health thresholds are shown next to them. Every number comes from the API.

### 01 · Overview: the whole fleet at a glance

![MaintAI overview page: fleet health KPIs, the predicted RUL of every engine coloured by status, and the engines needing attention](docs/images/overview.jpg)

For the chosen dataset:

- **KPI cards:** fleet health (share of Healthy engines), total engines, the Healthy / Warning / Critical counts and the average predicted RUL.
- **Predicted RUL of every engine**, sorted and coloured by status, with the 30 and 70 thresholds drawn. Clicking a bar opens that engine in the 3D simulator.
- **Engines needing attention** (lowest RUL first), the recent alerts, the models' test accuracy, and a **Download maintenance report** button: a CSV for Excel with every engine, most urgent first, its action (*maintain now* / *plan within N cycles* / *no action*) and its alert count.

### 02 · 3D engine simulator: watch one engine wear out

An interactive 3D turbofan (fan, LPC, HPC, combustor, HPT, LPT) built with three.js. Press play and the engine replays its life cycle by cycle. **The whole engine takes the colour of the predicted status**, so you see it turn from green to amber to red as its predicted RUL crosses 70 and then 30:

| Cycle 1 · RUL 126 · Healthy | Cycle 155 · RUL 55 · Warning | Cycle 203 · RUL 5 · Critical |
|---|---|---|
| ![Engine 34 at its first cycle, coloured green, predicted RUL 126](docs/images/simulator_healthy.jpg) | ![Engine 34 at cycle 155, coloured amber, predicted RUL 55](docs/images/simulator_warning.jpg) | ![Engine 34 at its last cycle, coloured red, predicted RUL 5](docs/images/simulator_critical.jpg) |

- Drag to rotate, scroll to zoom, click a part to see its sensors, and slide the parts apart in an exploded view.
- An alert pops up when the status changes.
- The side panel keeps three different things apart, so a red engine is never read as a diagnosis of one part:
  1. **RUL prediction:** the only model output. It alone sets the status.
  2. **Dataset fault context:** the fault modes the dataset simulates (HPC degradation; also fan degradation in FD004). The data gives no per-engine label.
  3. **Sensor degradation indicators:** how far each part's sensors have moved from the engine's first 30 cycles, compared with how far they move by failure on the training engines (`health.py`). It is a heuristic, shown as violet bars, not a diagnosis.

### 03 · Sensor analytics

![Sensor trends of engine 34: T30, T50, Ps30 and phi over its life, with the Warning and Critical periods shaded](docs/images/sensors.jpg)

Four tabs:

- **Sensor trends:** raw readings with a 10-cycle average, shaded where the predicted status was Warning or Critical. The temperatures and pressure climb as the engine wears out.
- **Operating conditions:** raw vs normalised readings coloured by condition. It shows why FD002 and FD004 are scaled per condition.
- **Degradation curves:** predicted vs true RUL, and each part's drift over the engine's life.
- **Sensor comparison:** one sensor across several engines, lined up at their latest reading.

### 04 · Live monitoring: the whole fleet as if it were flying now

![Live monitoring of FD001 at cycle 206: 62 Healthy, 14 Warning, 24 Critical, one marker per engine, and the live alert feed](docs/images/live_monitoring.jpg)

The API replays every test engine of the dataset from its first cycle, as if each one sent a new sensor reading every tick (1 to 100 cycles per second). Each reading's predicted RUL is saved, and an **alert is raised the moment an engine's status changes**.

- A progress bar, live Healthy / Warning / Critical counts, and one marker per engine whose colour **and shape** show its status.
- New alerts arrive in the feed and as a toast. "Mark as seen" acknowledges them.
- A chart shows the fleet moving from green to amber to red over the run.
- A full FD001 run ends with exactly the same counts as the Overview (59 Healthy, 15 Warning, 26 Critical with the GRU), after 69 alerts.

### 05 · Upload CSV: predict an engine the system has never seen

![Upload page: a sample of engine 34 gives predicted RUL 5, Critical, recommended action Maintain now, with its sensor charts](docs/images/upload_csv.jpg)

Upload the raw readings of **one engine** (C-MAPSS columns: `unit_id`, `cycle`, `setting_1`–`setting_3` and the sensors) and get its predicted RUL, status and recommended action, with charts of its sensors. The last 50 cycles, the window the model reads, are shaded.

- The file is prepared exactly like the test data (same operating conditions, scalers and padding), so a test engine gives the same RUL as the simulator.
- No file at hand? `samples/` has 10 real C-MAPSS test engines (Healthy, Warning, Critical and one short history per dataset), which the page can use or download in one click. The models never saw them in training.
- A bad file (empty, missing column, text value, repeated cycle, two engines) gets a clear message instead of a crash.

---

## The data

NASA C-MAPSS is a set of simulated turbofan engines run until failure. **Training** engines run all the way to failure. **Test** engines stop some time before failure, and the task is to predict how many cycles were left. We use the cleaned version on [Hugging Face](https://huggingface.co/datasets/SoyVitou/NASA-C-MAPSS-Turbofan-Engine) (`python download_data.py`).

| Dataset | Train engines | Test engines | Operating conditions | Fault modes |
|---|---:|---:|---:|---|
| **FD001** | 100 | 100 | 1 | HPC degradation |
| **FD002** | 260 | 259 | 6 | HPC degradation |
| **FD004** | 249 | 248 | 6 | HPC and fan degradation |

Each cycle has 21 sensors (temperatures, pressures, speeds) and 3 operating settings. FD003 was left out by team decision. Each dataset has its own model, trained and tested on its own split, never mixed.

FD002 and FD004 are harder. With six operating conditions the raw sensor values jump between six levels and hide the slow wear, and FD004 also has two fault modes.

## Preparing the data

Four decisions keep the results honest (`data_loading.py`, `windows.py`):

| Decision | What and why |
|---|---|
| **Scale per operating condition** | KMeans finds the operating conditions from the 3 settings, and each condition gets its own MinMax scaler, fitted on the training engines only. Without this, FD002 and FD004's sensor jumps would hide the wear |
| **Drop flat sensors** | Sensors that barely change inside a condition are dropped per dataset: 14 of 21 are kept |
| **Cap the RUL at 125** | Early in life the sensors barely move, so any RUL above 125 cycles is treated as 125, in training, validation and test alike |
| **Window of 50 cycles** | The model reads the last 50 cycles. We tried 30, 40 and 50; 50 was best for every model on all three datasets. Engines shorter than 50 cycles are padded by repeating their first reading (7 in FD001, 24 in FD002, 20 in FD004) |
| **Split by engine, 80 / 20** | Validation engines are never seen in training. A random split by rows would leak almost identical windows of the same engine and make results look better than they are |

Every dataset gives windows of shape `(n_windows, 50, 14)`:

```python
from windows import get_dataloaders
train_loader, val_loader, test_loader = get_dataloaders("FD002")
```

## The models

| Model | What it is |
|---|---|
| **XGBoost** (baseline) | Each sensor in the window is summarised by its last value, mean and slope (42 features). Early stopping on validation. `models/XGBoostBaseline.ipynb` |
| **LSTM** | Reads the 50-cycle window step by step. 2 layers, hidden size 64, dropout 0.2. `models.py` |
| **GRU** | Same interface and settings as the LSTM, with a simpler cell (two gates instead of three) |

- **Training** (`train.py`): MSE loss, Adam (learning rate 0.001), batch size 64, early stopping on validation RMSE with patience 10, keeping the best epoch. It uses the GPU when there is one.
- **Ensemble:** every deep model is trained 5 times (seeds 42–46) and the prediction is the average. One training run alone moves the test RMSE by up to about 0.6; averaging cancels much of that noise.
- **Evaluation:** every model is scored by the same `evaluation/evaluate.py` with MAE, RMSE and the NASA score, which punishes late predictions more than early ones.

```bash
python train.py gru            # GRU on FD001, FD002 and FD004 (lstm for the LSTM)
python train.py lstm FD001     # one dataset
python compare.py              # scores all models, writes results/comparison.csv and the plots
python export_models.py        # after training: ONNX models + precomputed RUL for the API
```

## Results

Test set, RMSE in cycles / NASA score (lower is better for both). Bold is the best on that dataset.

| Dataset | XGBoost | LSTM | GRU |
|---|---|---|---|
| FD001 · 1 condition | **12.86** / **263** | 13.09 / 304 | 13.16 / 311 |
| FD002 · 6 conditions | 13.89 / 808 | 12.71 / 674 | **12.45** / **663** |
| FD004 · 6 conditions | 14.99 / 1119 | 13.57 / **829** | **13.56** / 866 |

- **Sequence models win where operating conditions vary:** on FD002 and FD004 both the LSTM and the GRU beat XGBoost by 1.2 to 1.4 RMSE.
- **XGBoost is still best on FD001** (one condition), where its summary features are already enough. The ensemble cut the LSTM's gap to it from 0.96 to 0.23 RMSE.
- **The LSTM and the GRU are about equal** (gaps of 0.01 to 0.26 RMSE). The GRU is the API's default because it is best or equal-best on the two harder datasets.

**Predicted vs actual RUL of every FD002 test engine.** Points close to the diagonal are good; points above it are late, riskier predictions:

![Predicted vs actual RUL for the FD002 test engines, one panel per model: XGBoost RMSE 13.89, LSTM 12.71, GRU 12.45](results/plots/FD002_test_actual_vs_predicted.png)

**Predicted RUL along the life of four validation engines**, short to long life, against the true RUL (black):

![Predicted RUL along the life of four FD002 validation engines for XGBoost, LSTM and GRU, against the true RUL](results/plots/FD002_engines_actual_vs_predicted.png)

What the plots show:

- All three models follow the true RUL closely in the last ~50 cycles before failure, where maintenance decisions are made.
- Errors are largest early in life, while the true RUL is flat at the 125 cap and the sensors barely change. Healthy engines are often predicted too low, which is the safe direction.
- XGBoost's curve is more jagged; the LSTM and GRU ensembles are smoother.

The plots for FD001 and FD004 are in `results/plots/`. The full table, with validation and MAE, is `results/comparison.csv`.

### Ensemble and scheduler experiment

Before keeping the ensemble we compared, for both models, one run, the average of 5 seeds, and the same with a learning-rate scheduler (ReduceLROnPlateau). Decisions were made on validation only.

| Model | Dataset | Val RMSE, one run | Val RMSE, ensemble | Val RMSE, ensemble + scheduler | Test RMSE, one run | Test RMSE, ensemble |
|---|---|---|---|---|---|---|
| LSTM | FD001 | 12.01 | 11.82 | 11.67 | 13.82 | 13.09 |
| LSTM | FD002 | 14.26 | 13.67 | 13.76 | 12.63 | 12.71 |
| LSTM | FD004 | 12.75 | 12.52 | 12.55 | 14.21 | 13.57 |
| GRU | FD001 | 11.56 | 11.34 | 11.30 | 13.34 | 13.16 |
| GRU | FD002 | 13.67 | 13.46 | 13.47 | 12.62 | 12.45 |
| GRU | FD004 | 12.62 | 12.33 | 12.33 | 13.89 | 13.56 |

- The **ensemble** improved validation RMSE in all 6 cases and test RMSE in 5 of 6, so it was kept.
- The **scheduler** was better in 2 cases, worse in 3 and equal in 1, probably because early stopping already keeps the best epoch, so it was left out.

---

## From a number to a decision: health status and alerts

The model predicts one number. To make it actionable we map it to three statuses (set once in `config.py`):

| Status | Predicted RUL | Action |
|---|---|---|
| Healthy | > 70 cycles | no action |
| Warning | 31 – 70 cycles | plan maintenance |
| Critical | ≤ 30 cycles | maintain now |

These thresholds are **a project choice, not an official standard**. We started from the health states of Dong et al., *A Multi-Class Predictive Maintenance Framework for Jet Engines Using the C-MAPSS Dataset*, Machines 2026, 14(6), 695 (30 / 80), and compared options on our GRU's predictions:

| Thresholds (Critical / Warning) | Status accuracy, test | Status accuracy, val | Critical engines caught (test) | Predicted healthier than reality (test) |
|---|---|---|---|---|
| **30 / 70 (chosen)** | **91.5%** | 90.5% | 94.4% | **4.5%** |
| 30 / 80 (Dong et al.) | 88.6% | 89.2% | 94.4% | 6.1% |
| 40 / 90 | 86.1% | 85.7% | **95.8%** | 8.0% |
| 20 / 70 | 91.1% | **91.3%** | 85.4% | 5.6% |

30 / 70 catches Critical engines exactly as well as 30 / 80 but makes fewer mistakes overall, and fewer dangerous ones (an engine called healthier than it really is).

**Alerts:** a prediction raises an alert only when the engine *enters* Warning or Critical (its status differs from its last alert), never once per cycle. An operator is not flooded by an engine that stays Critical.

---

## How the system is built

```mermaid
flowchart LR
    subgraph Offline["Offline (once, with torch)"]
        T["train.py<br/>5-seed ensembles"] --> X["export_models.py"]
        X --> O["models/*.onnx"]
        X --> P["results/precomputed_rul.parquet"]
    end
    subgraph Backend["Backend · FastAPI"]
        PR["predict.py<br/>onnxruntime"]
        H["health.py<br/>status, part drift"]
        MON["api/monitor.py<br/>live replay"]
        DB[("SQLite<br/>predictions · alerts · runs")]
    end
    O --> PR
    P --> MON
    PR --> H
    PR --> DB
    MON --> DB
    Backend <-->|HTTP / JSON| UI["Dashboard · Streamlit<br/>5 pages + 3D engine"]
```

| Part | Files | Role |
|---|---|---|
| Data | `config.py`, `data_loading.py`, `windows.py` | Load, clean, scale per condition, build windows |
| Models | `models.py`, `train.py`, `compare.py`, `evaluation/` | Train the ensembles, score and compare them |
| Prediction | `predict.py`, `health.py`, `export_models.py` | Run the models (onnxruntime), status, part drift |
| Backend | `api/main.py`, `api/database.py`, `api/monitor.py` | FastAPI endpoints, SQLite, live monitoring |
| Dashboard | `app/` | Streamlit pages, the 3D engine (`engine3d.html`), the API client |
| Run | `run.py` | Starts the API and the dashboard together |

### API endpoints

Every endpoint takes the dataset name. The model is `gru` by default and `?model=lstm` switches it. All of them can be tried at http://127.0.0.1:8000/docs when the project runs locally.

| Endpoint | Returns |
|---|---|
| `GET /datasets`, `GET /settings` | The datasets; window size, RUL cap, thresholds, default model |
| `GET /datasets/{d}/engines` | Test engines and how many cycles each has |
| `GET /datasets/{d}/engines/{e}/sensors` | Raw (or `?scaled=true`) sensor readings per cycle |
| `GET /datasets/{d}/engines/{e}/predict?cycle=120` | RUL, status and true RUL at that cycle; saved, with an alert if the status changed |
| `GET /datasets/{d}/engines/{e}/trajectory` | RUL, status and part drift at every cycle (for the simulator) |
| `GET /datasets/{d}/fleet` | Every engine at its last cycle, in one batch |
| `POST /datasets/{d}/predict` | Prediction from a window you send |
| `POST /datasets/{d}/predict-file` | Prediction from an uploaded CSV of one engine |
| `GET /comparison`, `GET /components` | Model metrics; engine parts, sensors and fault modes |
| `GET /predictions`, `GET /alerts` | Saved predictions and alerts |
| `GET /alerts/summary`, `PATCH /alerts/{id}`, `PATCH /alerts` | Alert counts seen / unseen; mark one or several as seen |
| `POST /monitor/start`, `POST /monitor/stop`, `GET /monitor/status`, `GET /monitor/events` | Live fleet monitoring |
| `GET /reports/maintenance` | Maintenance report as CSV |

The SQLite file `maintai.db` (not committed) holds every prediction, the alerts (with an `acknowledged` flag) and the monitoring runs.

---

## Making it fast: ONNX and precomputed predictions

Online there is no GPU, and live monitoring used to run the 5-model ensemble for 100–259 engines at every cycle: about 0.5 s per cycle on a CPU, so about 2 cycles per second. Two changes fixed that without changing a single prediction:

1. **ONNX Runtime.** After training, `export_models.py` exports each 5-seed ensemble to one [ONNX](https://onnx.ai/) graph (`models/*.onnx`), and the API runs it with Microsoft's onnxruntime instead of torch. Training stays in torch.
2. **Precomputed RUL.** The test engines' readings are recorded, so their RUL at every cycle is known in advance. `export_models.py` computes it once (`results/precomputed_rul.parquet`, 88,301 rows, 414 KB) and live monitoring replays it. A real sensor stream could not be known in advance and would be predicted reading by reading, which the code still does when the file is missing.

| Measured | torch, predicted live | ONNX + precomputed |
|---|---|---|
| Install size on the server | 574 MB | **52 MB** |
| Memory of the whole app online | about 560 MB | **about 320 MB** |
| One cycle, 100 engines, on a CPU | 0.13–0.53 s | **0.12–0.28 s** (1.2–2.3× faster) |
| A full FD001 live-monitoring run | about 2.5 min | **10 s** |
| Largest RUL difference | – | **0.0001 cycles** (same results) |

`tests/test_export.py` checks that the ONNX models give the same RUL as the torch ensembles, and that the precomputed file matches the models, so a forgotten export fails the tests.

---

## Online deployment

The whole project runs online as **one app on [Streamlit Community Cloud](https://streamlit.io/cloud)** (free). The dashboard starts the FastAPI backend inside the same app and still talks to it over HTTP, so the architecture is the same as on a laptop.

1. On [share.streamlit.io](https://share.streamlit.io), sign in with GitHub and choose **Create app**: this repo, the `main` branch, main file `app/main.py`.
2. In **Advanced settings**, choose Python **3.12**, and under **Secrets** paste:
   ```toml
   MAINTAI_EMBED_API = "1"
   ```
3. Click **Deploy**. Streamlit installs `app/requirements.txt` (no torch). Share the `*.streamlit.app` link.

Good to know:

- On the first visit after a (re)start the app downloads the data and starts the API: **about a minute**. Open the link a few minutes before a demo.
- The database starts empty after every restart. The models and data are rebuilt each time, so the numbers stay the same.
- One live monitoring run is shared by everyone who has the app open.
- Only the dashboard is public. The API's `/docs` page is shown from a local run (`python run.py`).

---

## Project structure

```
Predictive-Maintenance-AI/
├── config.py               # datasets, window size, RUL cap, health thresholds, paths
├── data_loading.py         # load, operating conditions (KMeans), per-condition scaling
├── windows.py              # 50-cycle windows, PyTorch Dataset and DataLoaders
├── models.py               # LSTM and GRU
├── train.py                # training with early stopping, 5-seed ensembles
├── compare.py              # XGBoost vs LSTM vs GRU: comparison.csv and plots
├── export_models.py        # ONNX models + precomputed RUL for the API
├── predict.py              # run the models (onnxruntime), health status, windows
├── health.py               # per-part sensor drift, whole-life trajectories
├── download_data.py        # downloads the C-MAPSS data
├── run.py                  # starts the API and the dashboard together
├── api/                    # FastAPI backend: main.py, database.py, monitor.py
├── app/                    # Streamlit dashboard: main.py, pages/, engine3d.html, theme.py
├── models/                 # trained ensembles (.pt) and their ONNX exports (.onnx)
├── evaluation/             # metrics, evaluate.py, per-model results and loss curves
├── results/                # comparison.csv, plots/, precomputed_rul.parquet
├── samples/                # 10 real test-engine CSVs for the upload page
├── reports/                # report sections, one per part of the project
├── notebooks/, FD001_EDA.ipynb   # exploratory data analysis
├── docs/                   # documentation (PDF), demo video, images used in this README
├── tests/                  # pytest suite
├── requirements.txt        # everything (training, API, dashboard, tests)
└── app/requirements.txt    # just the app (used by Streamlit Cloud)
```

## Tests

```bash
python -m pytest -q
```

88 tests (they need the full install, `requirements.txt`, and the downloaded data). They cover:

- **Metrics and evaluation:** known values, the NASA score's asymmetry.
- **Models:** output shape, training lowers the loss, early stopping, saving and loading an ensemble.
- **Comparison:** `comparison.csv` has every model and split, and XGBoost matches its notebook.
- **Backend:** health thresholds, alerts only on a status change, every endpoint, and that the API reproduces the test RMSE.
- **End to end, on all three datasets with the real models:** a Healthy then a Critical prediction gives exactly one alert, the CSV upload gives the same RUL as `/predict`, and the maintenance report matches the fleet.
- **Live monitoring:** a full real run ends at the Overview's numbers with one alert per status change, and stop / restart work.
- **ONNX export:** ONNX = torch, and the precomputed file = the models.
- **Dashboard:** every page runs against the real API code.

## Limitations and next steps

**Limits**

- C-MAPSS is simulated data, not real engines.
- The model predicts one RUL for the whole engine, not which part is failing. The per-part bars are a sensor heuristic, not a diagnosis.
- The 30 / 70 thresholds are our project rule, not a standard.
- Live monitoring is an accelerated replay of recorded test data.
- Early in life, with the RUL capped at 125, predictions are less certain.
- The test sets are small (100 to 259 engines), so differences of a few tenths of RMSE between models are not reliable.

**Next steps**

- Feed real sensor streams instead of the replay.
- Give a range with every RUL, not only one number.
- Add FD003 and a per-fault-mode classifier.
- Learn the thresholds from maintenance costs.

---

Each part of the project is described in more detail in `reports/`: `lstm_section.md`, `gru_section.md`, `backend_section.md`, `dashboard_section.md` and `integration_monitoring_section.md`.

from pathlib import Path
BASE_DIR = Path(__file__).resolve().parent
DATA_DIR = BASE_DIR / 'data' / 'processed'
ARTIFACTS_DIR = BASE_DIR / 'artifacts'
DATASETS = ['FD001', 'FD002', 'FD004']
WINDOW_SIZE = 50  # chosen from window-size experiments (30 / 40 / 50), see README
RUL_CAP = 125
TRAIN_RATIO = 0.8
BATCH_SIZE = 64
RANDOM_SEED = 42

N_CONDITIONS = {'FD001': 1, 'FD002': 6, 'FD004': 6}
SETTING_COLS = ['setting_1', 'setting_2', 'setting_3']
MIN_UNIQUE_VALUES = 10  # sensors with fewer values inside a condition are dropped

# health status from the predicted RUL: a project choice, not an official standard.
# Started from Dong et al., Machines 2026, 14(6), 695 (30 / 80) and moved Warning to 70,
# where our models classify more accurately (see reports/backend_section.md)
CRITICAL_RUL = 30   # RUL <= 30 cycles -> Critical
WARNING_RUL = 70    # RUL <= 70 cycles -> Warning, otherwise Healthy

# backend
API_MODEL = 'gru'                    # default model behind the API ('gru' or 'lstm')
DB_PATH = BASE_DIR / 'maintai.db'    # SQLite file for predictions and alerts

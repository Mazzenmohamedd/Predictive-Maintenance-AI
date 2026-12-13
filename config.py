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

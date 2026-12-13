import pandas as pd
import numpy as np
from sklearn.cluster import KMeans
from sklearn.preprocessing import MinMaxScaler
import joblib
import config

META_COLS = ["unit_id", "cycle", "RUL", "dataset", "split", "condition"]


def fit_conditions(train_df, dataset_name):
    kmeans = KMeans(n_clusters=config.N_CONDITIONS[dataset_name], n_init=10, random_state=config.RANDOM_SEED)
    kmeans.fit(train_df[config.SETTING_COLS].values)
    return kmeans


def assign_conditions(df, kmeans):
    df = df.copy()
    df["condition"] = kmeans.predict(df[config.SETTING_COLS].values)
    return df


def load_and_clean(dataset_name):
    train_df = pd.read_parquet(config.DATA_DIR / dataset_name / "train.parquet")
    test_df = pd.read_parquet(config.DATA_DIR / dataset_name / "test.parquet")

    kmeans = fit_conditions(train_df, dataset_name)
    train_df = assign_conditions(train_df, kmeans)
    test_df = assign_conditions(test_df, kmeans)

    # drop sensors that barely change inside a condition
    candidate_cols = [c for c in train_df.columns if c not in META_COLS and c not in config.SETTING_COLS]
    unique_counts = train_df.groupby("condition")[candidate_cols].nunique().median()
    constant_cols = unique_counts[unique_counts < config.MIN_UNIQUE_VALUES].index.tolist()

    drop_cols = constant_cols + config.SETTING_COLS + ["dataset", "split"]
    train_df = train_df.drop(columns=drop_cols)
    test_df = test_df.drop(columns=drop_cols)
    sensor_cols = [c for c in train_df.columns if c not in META_COLS]

    save_dir = config.ARTIFACTS_DIR / dataset_name
    save_dir.mkdir(parents=True, exist_ok=True)
    joblib.dump(kmeans, save_dir / "conditions_kmeans.pkl")
    return train_df, test_df, sensor_cols


def split_engines(train_df):
    unique_engines = train_df["unit_id"].unique()
    rng = np.random.default_rng(config.RANDOM_SEED)
    shuffled = rng.permutation(unique_engines)
    split_idx = int(len(shuffled) * config.TRAIN_RATIO)
    return shuffled[:split_idx], shuffled[split_idx:]


def fit_condition_scalers(df, sensor_cols):
    scalers = {}
    for cond, part in df.groupby("condition"):
        scalers[cond] = MinMaxScaler().fit(part[sensor_cols])
    return scalers


def apply_condition_scalers(df, scalers, sensor_cols):
    df = df.copy()
    df[sensor_cols] = df[sensor_cols].astype(np.float64)
    for cond, scaler in scalers.items():
        mask = df["condition"] == cond
        if mask.any():
            df.loc[mask, sensor_cols] = scaler.transform(df.loc[mask, sensor_cols])
    return df


def split_and_scale(train_df, test_df, sensor_cols, dataset_name):
    train_units, val_units = split_engines(train_df)
    tr_df = train_df[train_df["unit_id"].isin(train_units)].copy()
    val_df = train_df[train_df["unit_id"].isin(val_units)].copy()
    te_df = test_df.copy()
    tr_df["RUL"] = tr_df["RUL"].clip(upper=config.RUL_CAP)
    val_df["RUL"] = val_df["RUL"].clip(upper=config.RUL_CAP)
    te_df["RUL"] = te_df["RUL"].clip(upper=config.RUL_CAP)

    # one scaler per condition, fitted on train engines only
    scalers = fit_condition_scalers(tr_df, sensor_cols)
    tr_df = apply_condition_scalers(tr_df, scalers, sensor_cols)
    val_df = apply_condition_scalers(val_df, scalers, sensor_cols)
    te_df = apply_condition_scalers(te_df, scalers, sensor_cols)

    save_dir = config.ARTIFACTS_DIR / dataset_name
    save_dir.mkdir(parents=True, exist_ok=True)
    joblib.dump(scalers, save_dir / "scalers.pkl")
    joblib.dump(sensor_cols, save_dir / "sensor_cols.pkl")
    return tr_df, val_df, te_df

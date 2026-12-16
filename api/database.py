"""SQLite storage for predictions, alerts and live-monitoring runs (Python's built-in sqlite3, no extra library)."""
import sqlite3
from datetime import datetime

import config

TABLES = """
CREATE TABLE IF NOT EXISTS predictions (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    time TEXT, dataset TEXT, engine INTEGER, cycle INTEGER,
    model TEXT, rul REAL, status TEXT, run_id INTEGER
);
CREATE TABLE IF NOT EXISTS alerts (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    time TEXT, dataset TEXT, engine INTEGER, cycle INTEGER,
    model TEXT, rul REAL, status TEXT, run_id INTEGER,
    acknowledged INTEGER NOT NULL DEFAULT 0
);
CREATE TABLE IF NOT EXISTS monitor_runs (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    dataset TEXT, model TEXT, speed REAL, started_at TEXT, stopped_at TEXT
);
"""

# columns added after the first version: an older maintai.db gets them without losing its rows
NEW_COLUMNS = {"predictions": ["run_id INTEGER"],
               "alerts": ["run_id INTEGER", "acknowledged INTEGER NOT NULL DEFAULT 0"]}


def now():
    return datetime.now().isoformat(timespec="seconds")


def connect(db_path=None):
    conn = sqlite3.connect(db_path or config.DB_PATH, check_same_thread=False)   # the monitor thread keeps one
    conn.row_factory = sqlite3.Row          # rows behave like dicts
    conn.executescript(TABLES)
    for table, columns in NEW_COLUMNS.items():
        existing = {row["name"] for row in conn.execute(f"PRAGMA table_info({table})")}
        for column in columns:
            if column.split()[0] not in existing:
                conn.execute(f"ALTER TABLE {table} ADD COLUMN {column}")
    conn.commit()
    return conn


def save_prediction(conn, p, commit=True):
    """Save a prediction. Also save an alert when the engine enters Warning or Critical,
    i.e. its status is not Healthy and differs from its last alert (no alert on every cycle).
    A live-monitoring prediction has a `run_id`, and is only compared with alerts of the same run.
    commit=False lets the monitor save a whole cycle of engines and commit once."""
    run_id = p.get("run_id")
    row = (now(), p["dataset"], p["engine"], p["cycle"], p["model"], p["rul"], p["status"], run_id)
    conn.execute("INSERT INTO predictions (time, dataset, engine, cycle, model, rul, status, run_id) "
                 "VALUES (?, ?, ?, ?, ?, ?, ?, ?)", row)

    new_alert = False
    if p["status"] != "Healthy":
        last = conn.execute("SELECT status FROM alerts WHERE dataset = ? AND engine = ? AND model = ? "
                            "AND run_id IS ? ORDER BY id DESC LIMIT 1",
                            (p["dataset"], p["engine"], p["model"], run_id)).fetchone()
        if last is None or last["status"] != p["status"]:
            conn.execute("INSERT INTO alerts (time, dataset, engine, cycle, model, rul, status, run_id) "
                         "VALUES (?, ?, ?, ?, ?, ?, ?, ?)", row)
            new_alert = True
    if commit:
        conn.commit()
    return new_alert


def get_rows(conn, table, dataset=None, engine=None, status=None, limit=100):
    """Latest rows of `predictions` or `alerts`, optionally filtered."""
    assert table in ("predictions", "alerts")
    query, args = f"SELECT * FROM {table} WHERE 1 = 1", []
    for column, value in [("dataset", dataset), ("engine", engine), ("status", status)]:
        if value is not None:
            query += f" AND {column} = ?"
            args.append(value)
    query += " ORDER BY id DESC LIMIT ?"
    args.append(limit)
    return [dict(row) for row in conn.execute(query, args)]


# ---------- alerts ----------

def acknowledge_alert(conn, alert_id):
    """Mark an alert as seen. False if there is no alert with this id."""
    updated = conn.execute("UPDATE alerts SET acknowledged = 1 WHERE id = ?", (alert_id,)).rowcount
    conn.commit()
    return updated == 1


def acknowledge_alerts(conn, alert_ids):
    """Mark many alerts as seen in one go. Returns how many were found."""
    updated = conn.executemany("UPDATE alerts SET acknowledged = 1 WHERE id = ?",
                               [(i,) for i in alert_ids]).rowcount
    conn.commit()
    return updated


def alert_summary(conn, dataset=None):
    """{"Warning": {"seen": n, "unseen": n}, "Critical": {...}}"""
    summary = {s: {"seen": 0, "unseen": 0} for s in ("Warning", "Critical")}
    query = "SELECT status, acknowledged, COUNT(*) AS n FROM alerts"
    args = []
    if dataset is not None:
        query += " WHERE dataset = ?"
        args.append(dataset)
    for row in conn.execute(query + " GROUP BY status, acknowledged", args):
        summary[row["status"]]["seen" if row["acknowledged"] else "unseen"] = row["n"]
    return summary


def alert_counts(conn, dataset, model):
    """{engine: number of alerts} for a dataset and model."""
    rows = conn.execute("SELECT engine, COUNT(*) AS n FROM alerts WHERE dataset = ? AND model = ? "
                        "GROUP BY engine", (dataset, model))
    return {row["engine"]: row["n"] for row in rows}


# ---------- live-monitoring runs ----------

def start_run(conn, dataset, model, speed):
    run_id = conn.execute("INSERT INTO monitor_runs (dataset, model, speed, started_at) VALUES (?, ?, ?, ?)",
                          (dataset, model, speed, now())).lastrowid
    conn.commit()
    return run_id


def finish_run(conn, run_id):
    conn.execute("UPDATE monitor_runs SET stopped_at = ? WHERE id = ?", (now(), run_id))
    conn.commit()

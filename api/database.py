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

NEW_COLUMNS = {"predictions": ["run_id INTEGER"],
               "alerts": ["run_id INTEGER", "acknowledged INTEGER NOT NULL DEFAULT 0"]}


def now():
    return datetime.now().isoformat(timespec="seconds")


def connect(db_path=None):
    conn = sqlite3.connect(db_path or config.DB_PATH, check_same_thread=False)
    conn.row_factory = sqlite3.Row
    conn.executescript(TABLES)
    for table, columns in NEW_COLUMNS.items():
        existing = {row["name"] for row in conn.execute(f"PRAGMA table_info({table})")}
        for column in columns:
            if column.split()[0] not in existing:
                conn.execute(f"ALTER TABLE {table} ADD COLUMN {column}")
    conn.commit()
    return conn


def save_prediction(conn, p, commit=True):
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
    assert table in ("predictions", "alerts")
    query, args = f"SELECT * FROM {table} WHERE 1 = 1", []
    for column, value in [("dataset", dataset), ("engine", engine), ("status", status)]:
        if value is not None:
            query += f" AND {column} = ?"
            args.append(value)
    query += " ORDER BY id DESC LIMIT ?"
    args.append(limit)
    return [dict(row) for row in conn.execute(query, args)]


def acknowledge_alert(conn, alert_id):
    updated = conn.execute("UPDATE alerts SET acknowledged = 1 WHERE id = ?", (alert_id,)).rowcount
    conn.commit()
    return updated == 1


def acknowledge_alerts(conn, alert_ids):
    updated = conn.executemany("UPDATE alerts SET acknowledged = 1 WHERE id = ?",
                               [(i,) for i in alert_ids]).rowcount
    conn.commit()
    return updated


def alert_summary(conn, dataset=None):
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
    rows = conn.execute("SELECT engine, COUNT(*) AS n FROM alerts WHERE dataset = ? AND model = ? "
                        "GROUP BY engine", (dataset, model))
    return {row["engine"]: row["n"] for row in rows}


def start_run(conn, dataset, model, speed):
    run_id = conn.execute("INSERT INTO monitor_runs (dataset, model, speed, started_at) VALUES (?, ?, ?, ?)",
                          (dataset, model, speed, now())).lastrowid
    conn.commit()
    return run_id


def finish_run(conn, run_id):
    conn.execute("UPDATE monitor_runs SET stopped_at = ? WHERE id = ?", (now(), run_id))
    conn.commit()

"""SQLite storage for predictions and alerts (Python's built-in sqlite3, no extra library)."""
import sqlite3
from datetime import datetime

import config

TABLES = """
CREATE TABLE IF NOT EXISTS predictions (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    time TEXT, dataset TEXT, engine INTEGER, cycle INTEGER,
    model TEXT, rul REAL, status TEXT
);
CREATE TABLE IF NOT EXISTS alerts (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    time TEXT, dataset TEXT, engine INTEGER, cycle INTEGER,
    model TEXT, rul REAL, status TEXT
);
"""


def connect(db_path=None):
    conn = sqlite3.connect(db_path or config.DB_PATH)
    conn.row_factory = sqlite3.Row          # rows behave like dicts
    conn.executescript(TABLES)
    return conn


def save_prediction(conn, p):
    """Save a prediction. Also save an alert when the engine enters Warning or Critical,
    i.e. its status is not Healthy and differs from its last alert (no alert on every cycle)."""
    now = datetime.now().isoformat(timespec="seconds")
    row = (now, p["dataset"], p["engine"], p["cycle"], p["model"], p["rul"], p["status"])
    conn.execute("INSERT INTO predictions (time, dataset, engine, cycle, model, rul, status) "
                 "VALUES (?, ?, ?, ?, ?, ?, ?)", row)

    new_alert = False
    if p["status"] != "Healthy":
        last = conn.execute("SELECT status FROM alerts WHERE dataset = ? AND engine = ? AND model = ? "
                            "ORDER BY id DESC LIMIT 1", (p["dataset"], p["engine"], p["model"])).fetchone()
        if last is None or last["status"] != p["status"]:
            conn.execute("INSERT INTO alerts (time, dataset, engine, cycle, model, rul, status) "
                         "VALUES (?, ?, ?, ?, ?, ?, ?)", row)
            new_alert = True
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


"""SQLite storage for predictions, alerts, and monitoring runs."""
import sqlite3
from datetime import datetime

import config

TABLES = """
CREATE TABLE IF NOT EXISTS predictions (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    time TEXT, dataset TEXT, engine INTEGER, cycle INTEGER,
    model TEXT, rul REAL, status TEXT,
    run_id INTEGER
);

CREATE TABLE IF NOT EXISTS alerts (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    time TEXT, dataset TEXT, engine INTEGER, cycle INTEGER,
    model TEXT, rul REAL, status TEXT,
    run_id INTEGER,
    acknowledged INTEGER NOT NULL DEFAULT 0
);

CREATE TABLE IF NOT EXISTS monitor_runs (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    dataset TEXT NOT NULL,
    model TEXT NOT NULL,
    speed REAL NOT NULL,
    started_at TEXT NOT NULL,
    stopped_at TEXT
);
"""


def connect(db_path=None):
    conn = sqlite3.connect(db_path or config.DB_PATH)
    conn.row_factory = sqlite3.Row
    conn.executescript(TABLES)

    # Migrate existing databases without deleting old records.
    prediction_columns = {
        row["name"] for row in conn.execute("PRAGMA table_info(predictions)")
    }
    if "run_id" not in prediction_columns:
        conn.execute("ALTER TABLE predictions ADD COLUMN run_id INTEGER")

    alert_columns = {
        row["name"] for row in conn.execute("PRAGMA table_info(alerts)")
    }
    if "run_id" not in alert_columns:
        conn.execute("ALTER TABLE alerts ADD COLUMN run_id INTEGER")
    if "acknowledged" not in alert_columns:
        conn.execute(
            "ALTER TABLE alerts ADD COLUMN acknowledged INTEGER NOT NULL DEFAULT 0"
        )

    conn.commit()
    return conn


def save_prediction(conn, p):
    """Save a prediction and create an alert when a non-healthy status changes."""
    now = datetime.now().isoformat(timespec="seconds")

    row = (
        now, p["dataset"], p["engine"], p["cycle"],
        p["model"], p["rul"], p["status"]
    )

    conn.execute(
        """INSERT INTO predictions
        (time, dataset, engine, cycle, model, rul, status, run_id)
        VALUES (?, ?, ?, ?, ?, ?, ?, ?)""",
        (*row, p.get("run_id"))
    )

    new_alert = False

    if p["status"] != "Healthy":
        run_id = p.get("run_id")

        if run_id is None:
            last = conn.execute(
                """SELECT status FROM alerts
                WHERE dataset = ? AND engine = ? AND model = ?
                AND run_id IS NULL
                ORDER BY id DESC LIMIT 1""",
                (p["dataset"], p["engine"], p["model"])
            ).fetchone()
        else:
            last = conn.execute(
                """SELECT status FROM alerts
                WHERE dataset = ? AND engine = ? AND model = ?
                AND run_id = ?
                ORDER BY id DESC LIMIT 1""",
                (p["dataset"], p["engine"], p["model"], run_id)
            ).fetchone()

        if last is None or last["status"] != p["status"]:
            conn.execute(
                """INSERT INTO alerts
                (time, dataset, engine, cycle, model, rul, status, run_id)
                VALUES (?, ?, ?, ?, ?, ?, ?, ?)""",
                (*row, run_id)
            )
            new_alert = True

    conn.commit()
    return new_alert


def get_rows(conn, table, dataset=None, engine=None, status=None, limit=100):
    """Latest rows of predictions or alerts, optionally filtered."""
    assert table in ("predictions", "alerts")

    query = f"SELECT * FROM {table} WHERE 1 = 1"
    args = []

    for column, value in [
        ("dataset", dataset),
        ("engine", engine),
        ("status", status)
    ]:
        if value is not None:
            query += f" AND {column} = ?"
            args.append(value)

    query += " ORDER BY id DESC LIMIT ?"
    args.append(limit)

    return [dict(row) for row in conn.execute(query, args)]

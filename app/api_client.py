"""Every call from the dashboard to the FastAPI backend goes through here."""
import os
import subprocess
import sys
import threading
import time
from pathlib import Path

import httpx
import streamlit as st

API_URL = os.environ.get("MAINTAI_API", "http://127.0.0.1:8000").rstrip("/")
ROOT = Path(__file__).resolve().parents[1]


@st.cache_resource(show_spinner="Starting the MaintAI API (first visit only, about a minute) ...")
def start_embedded_api():
    """For hosting the whole project as one Streamlit app (Streamlit Community Cloud): download the data
    if it is missing, then run the FastAPI backend in a background thread of this same process.
    The dashboard still talks to it over HTTP, exactly as to a separate API. Runs once per server."""
    if not (ROOT / "data" / "processed" / "FD001" / "test.parquet").exists():
        subprocess.run([sys.executable, "download_data.py"], cwd=ROOT, check=True)
    sys.path.insert(0, str(ROOT))
    import uvicorn
    from api.main import app
    port = int(API_URL.rsplit(":", 1)[-1])
    server = uvicorn.Server(uvicorn.Config(app, host="127.0.0.1", port=port, log_level="warning"))
    threading.Thread(target=server.run, daemon=True).start()
    for _ in range(120):                      # wait until it answers
        try:
            httpx.get(API_URL + "/", timeout=2)
            return True
        except httpx.HTTPError:
            time.sleep(1)
    raise RuntimeError("the embedded API did not start")



def request(method, path, params=None, json=None, files=None, text=False):
    """One call to the API, returning its JSON (or its text with text=True, for CSV downloads).
    On any error the page shows why and stops, instead of crashing later."""
    params = {k: v for k, v in (params or {}).items() if v is not None}
    try:
        response = httpx.request(method, API_URL + path, params=params, json=json, files=files, timeout=120)
    except httpx.HTTPError:
        st.error(f"Can't reach the MaintAI API at {API_URL}. Start it from the project folder with "
                 "`uvicorn api.main:app` and reload this page.")
        st.stop()
    if response.status_code != 200:
        st.error(f"API error {response.status_code} on {path}: {response.json().get('detail', response.text)}")
        st.stop()
    return response.text if text else response.json()


def get(path, **params):
    return request("GET", path, params)


# data that does not change while the app runs is cached
@st.cache_data(show_spinner=False)
def datasets():
    return get("/datasets")


@st.cache_data(show_spinner=False)
def settings():
    return get("/settings")


@st.cache_data(show_spinner=False)
def components():
    return get("/components")


@st.cache_data(show_spinner="Predicting every engine ...")
def fleet(dataset, model):
    return get(f"/datasets/{dataset}/fleet", model=model)


@st.cache_data(show_spinner="Replaying the engine's life ...")
def trajectory(dataset, engine, model):
    return get(f"/datasets/{dataset}/engines/{engine}/trajectory", model=model)


@st.cache_data(show_spinner=False)
def sensors(dataset, engine, scaled=False):
    return get(f"/datasets/{dataset}/engines/{engine}/sensors", scaled=scaled)


@st.cache_data(show_spinner=False)
def comparison(dataset):
    return get("/comparison", dataset=dataset)


def alerts(dataset, limit=20):   # not cached: new alerts can arrive at any time
    return get("/alerts", dataset=dataset, limit=limit)


# ---------- live monitoring: never cached, the run changes every second ----------

def monitor_status():
    return get("/monitor/status")


def monitor_events(since_id=0):
    return get("/monitor/events", since_id=since_id)


def start_monitor(dataset, model, speed):
    return request("POST", "/monitor/start", json={"dataset": dataset, "model": model, "speed": speed})


def stop_monitor():
    return request("POST", "/monitor/stop")


def acknowledge_alerts(alert_ids):
    return request("PATCH", "/alerts", json={"ids": list(alert_ids)})


# ---------- CSV upload and maintenance report ----------

@st.cache_data(show_spinner="Predicting from the file ...")
def predict_file(dataset, model, name, content):
    """RUL of one engine from an uploaded CSV of its raw readings (cached per file, so reruns are free)."""
    return request("POST", f"/datasets/{dataset}/predict-file", {"model": model},
                   files={"file": (name, content, "text/csv")})


def maintenance_report(dataset, model):   # not cached: the alert counts change
    return request("GET", "/reports/maintenance", {"dataset": dataset, "model": model}, text=True)

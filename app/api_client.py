"""Every call from the dashboard to the FastAPI backend goes through here."""
import os

import httpx
import streamlit as st

API_URL = os.environ.get("MAINTAI_API", "http://127.0.0.1:8000")


def get(path, **params):
    params = {k: v for k, v in params.items() if v is not None}
    try:
        response = httpx.get(API_URL + path, params=params, timeout=60)
    except httpx.HTTPError:
        st.error(f"Can't reach the MaintAI API at {API_URL}. Start it from the project folder with "
                 "`uvicorn api.main:app` and reload this page.")
        st.stop()
    if response.status_code != 200:
        st.error(f"API error {response.status_code} on {path}: {response.json().get('detail', response.text)}")
        st.stop()
    return response.json()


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

"""MaintAI dashboard. Start the API first, then the dashboard, both from the project folder:

    uvicorn api.main:app
    streamlit run app/main.py

(or python run.py for both). With MAINTAI_EMBED_API set, the dashboard starts the API itself (online hosting).
"""
import os
import sys
from pathlib import Path

import streamlit as st

sys.path.insert(0, str(Path(__file__).resolve().parent))   # so pages can import theme and api_client
import api_client
import theme

st.set_page_config(page_title="MaintAI · Turbofan Predictive Maintenance", page_icon=":material/settings:",
                   layout="wide", initial_sidebar_state="collapsed")
theme.apply()

# Streamlit forgets a widget's value on pages that don't show the widget; copying it keeps the chosen
# engine when moving between the simulator and the sensor page
if "engine" in st.session_state:
    st.session_state.engine = st.session_state.engine

pages = [
    st.Page("pages/overview.py", title="Overview", icon=":material/dashboard:", default=True),
    st.Page("pages/simulator.py", title="3D Simulator", icon=":material/view_in_ar:"),
    st.Page("pages/sensors.py", title="Sensors", icon=":material/monitoring:"),
    st.Page("pages/monitor.py", title="Live Monitoring", icon=":material/sensors:"),
    st.Page("pages/upload.py", title="Upload CSV", icon=":material/upload_file:"),
]
page = st.navigation(pages, position="hidden")   # our own top bar below replaces the sidebar menu

# Hosted as one Streamlit app (Streamlit Community Cloud): run the API inside this app, once per server
if os.environ.get("MAINTAI_EMBED_API"):
    api_client.start_embedded_api()

# ---------- top bar: logo on the left, one tab per page on the right ----------
with st.container(key="topnav"):
    logo, *tabs = st.columns([1.7] + [1] * len(pages), vertical_alignment="center")
    logo.markdown(theme.LOGO, unsafe_allow_html=True)
    for col, p in zip(tabs, pages):
        current = p.url_path == page.url_path
        if col.button(p.title, icon=p.icon, key=f"nav_{p.url_path or 'home'}",
                      type="primary" if current else "secondary", width="stretch") and not current:
            st.switch_page(p)
st.markdown('<div class="topnav-rule"></div>', unsafe_allow_html=True)

# ---------- settings row: dataset, model, thresholds ----------
# Every page reads st.session_state.dataset and .model. They are kept apart from the widgets' own keys
# because Streamlit resets a widget's value when the page changes; the widgets copy into them instead.
s = api_client.settings()
choices = {"dataset": api_client.datasets(), "model": ["gru", "lstm"]}
for name, options in choices.items():
    if st.session_state.get(name) not in options:
        st.session_state[name] = options[0]
    st.session_state[f"pick_{name}"] = st.session_state[name]


def keep(name):
    st.session_state[name] = st.session_state[f"pick_{name}"]


with st.container(key="settings_row"):
    c1, c2, c3 = st.columns([1, 1, 2.6], vertical_alignment="bottom")
    c1.selectbox("Dataset", choices["dataset"], key="pick_dataset", on_change=keep, args=("dataset",),
                 help="FD001: 1 operating condition, 1 fault mode. FD002: 6 conditions, 1 fault mode. "
                      "FD004: 6 conditions, 2 fault modes (HPC and fan).")
    c2.selectbox("Model", choices["model"], key="pick_model", on_change=keep, args=("model",), format_func=str.upper,
                 help="Both are 5-seed ensembles. GRU is the default (best or equal-best on FD002 and FD004).")
    c3.markdown(f'<div class="note thresholds">Health from the predicted RUL: '
                f'{theme.badge("Healthy")} &gt; {s["warning_rul"]} &nbsp; '
                f'{theme.badge("Warning")} {s["critical_rul"] + 1}–{s["warning_rul"]} &nbsp; '
                f'{theme.badge("Critical")} ≤ {s["critical_rul"]} cycles'
                f'<span class="api"> · API {api_client.API_URL}</span></div>', unsafe_allow_html=True)

page.run()

import json
from pathlib import Path

import pandas as pd
import streamlit as st
import streamlit.components.v1 as components

import api_client
import theme

APP_DIR = Path(__file__).resolve().parents[1]


def page_template():
    """The 3D page with three.js written into it, so it works without internet."""
    html = (APP_DIR / "engine3d.html").read_text(encoding="utf-8")
    three = (APP_DIR / "static" / "three" / "three.min.js").read_text(encoding="utf-8")
    orbit = (APP_DIR / "static" / "three" / "OrbitControls.js").read_text(encoding="utf-8")
    return html.replace("/*THREE_JS*/", three).replace("/*ORBIT_JS*/", orbit)


dataset, model = st.session_state.dataset, st.session_state.model
s = api_client.settings()
fleet = pd.DataFrame(api_client.fleet(dataset, model)).sort_values("rul")

theme.header("02", "3D Engine Simulator", "Watch an engine wear out",
             "Replay a test engine cycle by cycle. The panel keeps three things apart: (1) the model's RUL prediction "
             "and health status, (2) the fault modes the dataset simulates, and (3) a sensor drift indicator per part. "
             "Drag to rotate, scroll to zoom, click a part to see its sensors.")

c1, c2, c3 = st.columns([1.4, 1, 1])
with c1:
    engine, _, _ = theme.engine_picker(fleet, dataset, "Engine (lowest predicted RUL first)")
start = c2.radio("Start at", ["Latest cycle", "First cycle"], horizontal=True,
                 help="Latest cycle shows the engine as it is now; first cycle lets you play its whole life.")
part = c3.selectbox("Selected part", [c["id"] for c in api_client.components()["components"]], index=2,
                    format_func=lambda c: {x["id"]: x["name"] for x in api_client.components()["components"]}[c])

traj = api_client.trajectory(dataset, engine, model)
readings = pd.DataFrame(api_client.sensors(dataset, engine)["readings"])
data = {
    "traj": traj,
    "sensors": {col: readings[col].round(3).tolist() for col in readings.columns if col not in ("cycle", "condition")},
    "meta": api_client.components(),
    "thresholds": {"critical": s["critical_rul"], "warning": s["warning_rul"]},
    "startIndex": len(traj["cycles"]) - 1 if start == "Latest cycle" else 0,
    "startPart": part,
}
payload = json.dumps(data).replace("</", "<\\/")   # keep the JSON from closing the <script> tag
components.html(page_template().replace("/*DATA*/", payload), height=760, scrolling=False)

with st.expander("What the colours and the three panels mean"):
    st.markdown(
        "**1 · RUL prediction (model output).** The LSTM/GRU predict **one number, the RUL**, and the health "
        "status (Healthy / Warning / Critical) comes only from that number. That is why the **whole engine** takes "
        "the status colour: green while Healthy, amber in Warning, red in Critical. The models do not say which "
        "part is wearing out, so no single part is coloured on its own.\n\n"
        "**2 · Dataset fault context.** C-MAPSS says which fault modes each dataset simulates (HPC degradation; "
        "plus fan degradation in FD003/FD004). It does not label which mode a given engine has.\n\n"
        "**3 · Sensor degradation indicators.** The bars in this card use their own steel-to-violet scale, on "
        "purpose not the status colours, and are not painted on the engine. They are a separate, simple indicator: every part is linked to the C-MAPSS sensors that measure it "
        "(for example the high-pressure compressor to T30, P30, Ps30, Nc and NRc). Its **drift** is how far those "
        "sensors have moved from the engine's own first 30 cycles (the drift stays at 0% until those are in), compared with how far they typically move by the "
        "time a training engine fails. 0% means the sensors look like they did at the start; 100% means they have "
        "moved as much as a typical engine's at failure.\n\n"
        "In C-MAPSS one fault (HPC degradation, plus fan degradation in FD004) changes almost every sensor, because "
        "the parts are linked, so near the end of life several parts drift together. Treat the bars as a "
        "visual aid, not a diagnosis.")

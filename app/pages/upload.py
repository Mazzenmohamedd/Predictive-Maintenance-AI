"""Predict an engine the dashboard does not know: upload a CSV of its raw readings (one engine, C-MAPSS columns)
and the API prepares it exactly like the test data and predicts its RUL."""
import io
from pathlib import Path

import pandas as pd
import plotly.graph_objects as go
import streamlit as st
from plotly.subplots import make_subplots

import api_client
import theme

SAMPLES = Path(__file__).resolve().parents[2] / "samples"
DEFAULT_SENSORS = ["T30", "T50", "Ps30"]     # the compressor/turbine sensors that move most with wear

dataset, model = st.session_state.dataset, st.session_state.model
s = api_client.settings()
sensor_info = api_client.components()["sensors"]
sensor_cols = api_client.sensors(dataset, 1)["sensors"]     # the sensors the model uses for this dataset

theme.header("05", "Predict from a file", "Predict an engine from a CSV",
             f"Upload the raw sensor readings of one engine and the {model.upper()} ensemble predicts its RUL. "
             f"The file is prepared exactly like the {dataset} test data: same operating conditions, scalers and padding.")


def action(rul, status):
    """Same rule as the maintenance report."""
    if status == "Critical":
        return "Maintain now"
    if status == "Warning":
        return f"Plan within {max(1, int(rul - s['critical_rul']))} cycles"
    return "No action"


def sensor_chart(readings, sensors):
    """One small chart per sensor (they have different units), with the window the model saw shaded."""
    fig = make_subplots(rows=len(sensors), cols=1, shared_xaxes=True, vertical_spacing=0.06,
                        subplot_titles=[f"{c} · {sensor_info[c]['name']} ({sensor_info[c]['unit']})" for c in sensors])
    for i, c in enumerate(sensors, 1):
        fig.add_scatter(x=readings["cycle"], y=readings[c], mode="lines", line=dict(color=theme.ACCENT, width=2),
                        name=c, hovertemplate=f"cycle %{{x}}<br>{c} %{{y:.2f}}<extra></extra>", row=i, col=1)
    last = readings["cycle"].max()
    fig.add_vrect(x0=max(readings["cycle"].min(), last - s["window_size"] + 1), x1=last,
                  fillcolor=theme.ACCENT, opacity=0.08, line_width=0)
    fig.update_annotations(font=dict(color=theme.MUTED, size=12), x=0, xanchor="left")
    fig.update_xaxes(title_text="cycle", row=len(sensors), col=1)
    return theme.plotly_layout(fig, height=60 + 170 * len(sensors), legend=False)


# ---------- choose a file: upload one, or use a sample ----------
left, right = st.columns([1.35, 1])
with left:
    theme.panel_title("Upload a CSV")
    uploaded = st.file_uploader("CSV with one engine's readings", type="csv", label_visibility="collapsed")
    with st.expander("What the file must contain"):
        st.markdown(f"- One row per cycle of **one engine**, with a header row.\n"
                    f"- Columns `unit_id`, `cycle`, `setting_1`, `setting_2`, `setting_3` and the sensors "
                    f"{', '.join(f'`{c}`' for c in sensor_cols)}. Other columns are ignored.\n"
                    f"- Raw values, as recorded (not scaled). Fewer than {s['window_size']} cycles is fine: "
                    f"the first reading is repeated, like for the short test engines.\n"
                    f"- Readings from **{dataset}**: each dataset has its own operating conditions and scalers, "
                    f"so pick the matching dataset at the top before uploading.")

with right:
    theme.panel_title("No file? Try a sample")
    samples = sorted(SAMPLES.glob(f"{dataset}_*.csv"))
    if not samples:
        st.markdown('<div class="note">No sample files for this dataset.</div>', unsafe_allow_html=True)
    else:
        def label(path):                       # FD001_engine34_critical.csv -> Engine 34 · ends Critical
            _, engine, kind = path.stem.split("_")
            return f"Engine {engine[6:]} · " + ("short history" if kind == "short" else f"ends {kind.title()}")
        sample = st.selectbox("Sample engine", samples, format_func=label,
                              help="Real engines from the C-MAPSS test set. The models never saw them in training.")
        c1, c2 = st.columns(2)
        if c1.button("Use this sample", icon=":material/science:", type="primary", width="stretch"):
            st.session_state.upload_sample = (dataset, sample.name)
        c2.download_button("Download it", sample.read_bytes(), file_name=sample.name, mime="text/csv",
                           icon=":material/download:", width="stretch")

# an uploaded file wins; otherwise the sample picked for this dataset
if uploaded is not None:
    name, content = uploaded.name, uploaded.getvalue()
elif st.session_state.get("upload_sample", (None,))[0] == dataset:
    name = st.session_state.upload_sample[1]
    content = (SAMPLES / name).read_bytes()
else:
    st.markdown('<div class="note" style="margin-top:1rem">Upload a file or use a sample to see the prediction.</div>',
                unsafe_allow_html=True)
    st.stop()

# ---------- the prediction ----------
result = api_client.predict_file(dataset, model, name, content)
readings = pd.read_csv(io.BytesIO(content)).sort_values("cycle")
status, rul = result["status"], result["rul"]

st.write("")
theme.panel_title(f"Result · {name}")
cards = [("Predicted RUL", f"{rul:.0f}", "cycles left", theme.STATUS_COLORS[status]),
         ("Health status", f"{theme.STATUS_ICONS[status]} {status}", f"from the predicted RUL · {model.upper()}",
          theme.STATUS_COLORS[status]),
         ("Recommended action", action(rul, status), "same rule as the maintenance report", theme.STATUS_COLORS[status]),
         ("Engine in the file", result["engine"], f"{len(readings)} cycles, last one {result['cycle']}", theme.ACCENT)]
for col, card in zip(st.columns(len(cards)), cards):
    col.markdown(theme.kpi(*card), unsafe_allow_html=True)
if len(readings) < s["window_size"]:
    st.markdown(f'<div class="note" style="margin-top:6px">The file has {len(readings)} cycles, fewer than the '
                f'{s["window_size"]} the model reads, so its first reading was repeated to fill the window. '
                f'Short histories are less certain.</div>', unsafe_allow_html=True)

st.write("")
theme.panel_title("Sensor readings in the file")
available = [c for c in sensor_cols if c in readings.columns]
picked = st.multiselect("Sensors", available, default=[c for c in DEFAULT_SENSORS if c in available],
                        format_func=lambda c: f"{c} · {sensor_info[c]['name']}", max_selections=4)
if picked:
    st.plotly_chart(sensor_chart(readings, picked), use_container_width=True)
st.markdown(f'<div class="note">Raw values from the file. The shaded part is the last {s["window_size"]} cycles, '
            f'the window the model reads. In FD002 and FD004 the raw values jump between operating conditions; '
            f'the model sees them normalised per condition.</div>', unsafe_allow_html=True)

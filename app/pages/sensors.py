import pandas as pd
import plotly.graph_objects as go
import streamlit as st
from plotly.subplots import make_subplots

import api_client
import theme

dataset, model = st.session_state.dataset, st.session_state.model
s = api_client.settings()
meta = api_client.components()
SENSOR_INFO = meta["sensors"]
fleet = pd.DataFrame(api_client.fleet(dataset, model)).sort_values("rul")

theme.header("03", "Sensor Analytics", "What the sensors show",
             "How each sensor changes as an engine wears out, why the operating conditions matter, "
             "and how the predicted RUL follows the true one.")

engine, engines, labels = theme.engine_picker(fleet, dataset)

raw = pd.DataFrame(api_client.sensors(dataset, engine)["readings"])
scaled = pd.DataFrame(api_client.sensors(dataset, engine, scaled=True)["readings"])
traj = api_client.trajectory(dataset, engine, model)
sensor_names = [c for c in raw.columns if c not in ("cycle", "condition")]
describe = lambda c: f"{c} · {SENSOR_INFO[c]['name']}"


def status_bands(fig, row=None, col=None):
    """Shade the cycles where the predicted status was Warning or Critical."""
    status = pd.Series(traj["status"], index=traj["cycles"])
    for name in ("Warning", "Critical"):
        cycles = status[status == name].index
        if len(cycles):
            fig.add_vrect(x0=cycles.min() - 0.5, x1=cycles.max() + 0.5, fillcolor=theme.STATUS_COLORS[name],
                          opacity=0.08, line_width=0, row=row, col=col)


tab_trends, tab_conditions, tab_degradation, tab_compare = st.tabs(
    ["Sensor trends", "Operating conditions", "Degradation curves", "Sensor comparison"])

# ---------- 1. sensor trends ----------
with tab_trends:
    chosen = st.multiselect("Sensors", sensor_names, default=["T30", "T50", "Ps30", "phi"], format_func=describe,
                            max_selections=6)
    if chosen:
        fig = make_subplots(rows=len(chosen), cols=1, shared_xaxes=True, vertical_spacing=0.04,
                            subplot_titles=[f"{describe(c)} ({SENSOR_INFO[c]['unit']})" if SENSOR_INFO[c]["unit"]
                                            else describe(c) for c in chosen])
        for i, c in enumerate(chosen, start=1):
            fig.add_scatter(x=raw["cycle"], y=raw[c], mode="lines", line=dict(color="#4a5160", width=1),
                            name="reading", showlegend=i == 1, row=i, col=1,
                            hovertemplate=f"cycle %{{x}}<br>{c} %{{y:.2f}}<extra></extra>")
            fig.add_scatter(x=raw["cycle"], y=raw[c].rolling(10, min_periods=1).mean(), mode="lines",
                            line=dict(color=theme.ACCENT, width=2), name="10-cycle average", showlegend=i == 1,
                            row=i, col=1, hovertemplate=f"cycle %{{x}}<br>average %{{y:.2f}}<extra></extra>")
            status_bands(fig, row=i, col=1)
        fig.update_annotations(font=dict(color=theme.MUTED, size=12), x=0, xanchor="left")
        fig.update_xaxes(title_text="cycle", row=len(chosen), col=1)
        st.plotly_chart(theme.plotly_layout(fig, height=170 * len(chosen) + 60), use_container_width=True)
        st.markdown('<div class="note">Raw readings. Shaded cycles: predicted status was '
                    f'{theme.badge("Warning")} or {theme.badge("Critical")}.</div>', unsafe_allow_html=True)

# ---------- 2. operating conditions ----------
with tab_conditions:
    sensor = st.selectbox("Sensor", sensor_names, index=sensor_names.index("T30"), format_func=describe, key="cond_sensor")
    n_cond = raw["condition"].nunique()
    if n_cond == 1:
        st.info(f"{dataset} runs in a single operating condition, so raw and normalised readings have the same shape. "
                "Pick FD002 or FD004 at the top to see why the conditions matter.")
    left, right = st.columns(2)
    for col, df, title in [(left, raw, "Raw reading"), (right, scaled, "Normalised per condition (what the model sees)")]:
        with col:
            theme.panel_title(title)
        fig = go.Figure()
        for k, (cond, part) in enumerate(df.groupby("condition")):
            fig.add_scatter(x=part["cycle"], y=part[sensor], mode="markers", name=f"condition {cond + 1}",
                            marker=dict(color=theme.SERIES[k % len(theme.SERIES)], size=6,
                                        line=dict(color=theme.PANEL, width=1)),
                            hovertemplate=f"cycle %{{x}}<br>{sensor} %{{y:.3f}}<br>condition {cond + 1}<extra></extra>")
        fig.update_layout(xaxis_title="cycle", yaxis_title=sensor)
        col.plotly_chart(theme.plotly_layout(fig, height=380, legend=n_cond > 1), use_container_width=True)
    if n_cond > 1:
        st.markdown(f'<div class="note">In {dataset} the engine switches between {n_cond} operating conditions '
                    '(altitude, speed, throttle), and each one moves every sensor to a different level. Left: the raw '
                    'values jump between levels and hide the wear. Right: after scaling each condition separately '
                    '(fitted on training engines only) the slow degradation trend becomes visible.</div>',
                    unsafe_allow_html=True)

# ---------- 3. degradation curves ----------
with tab_degradation:
    left, right = st.columns(2)
    with left:
        theme.panel_title("RUL prediction (model output) vs true RUL")
        fig = go.Figure()
        fig.add_scatter(x=traj["cycles"], y=traj["true_rul"], mode="lines", name="true RUL (capped at 125)",
                        line=dict(color=theme.MUTED, width=2, dash="dash"))
        fig.add_scatter(x=traj["cycles"], y=traj["rul"], mode="lines", name=f"predicted ({model.upper()})",
                        line=dict(color=theme.ACCENT, width=2.5))
        for value, name in [(s["critical_rul"], "Critical"), (s["warning_rul"], "Warning")]:
            fig.add_hline(y=value, line=dict(color=theme.STATUS_COLORS[name], width=1, dash="dot"),
                          annotation_text=f"{name} ≤ {value}", annotation_font_color=theme.MUTED)
        fig.update_layout(xaxis_title="cycle", yaxis_title="RUL (cycles)", hovermode="x unified")
        st.plotly_chart(theme.plotly_layout(fig, height=400), use_container_width=True)
    with right:
        theme.panel_title("Sensor degradation indicators by part (heuristic)")
        fig = go.Figure()
        for k, (part, values) in enumerate(traj["components"].items()):
            color = theme.SERIES[k % len(theme.SERIES)]
            fig.add_scatter(x=traj["cycles"], y=values, mode="lines", name=part, line=dict(color=color, width=2),
                            hovertemplate=f"{part}: %{{y:.0f}}%<extra></extra>")
            fig.add_annotation(x=traj["cycles"][-1], y=values[-1], text=part, showarrow=False, xanchor="left",
                               xshift=6, font=dict(color=theme.TEXT, size=11))
        fig.update_layout(xaxis_title="cycle", yaxis=dict(title="drift (%)", range=[-3, 105]), hovermode="x unified",
                          margin=dict(r=70))
        st.plotly_chart(theme.plotly_layout(fig, height=400), use_container_width=True)
    err = pd.Series(traj["rul"]) - pd.Series(traj["true_rul"])
    st.markdown(f'<div class="note">Over this engine\'s life the prediction is off by {err.abs().mean():.1f} cycles '
                f'on average. The drift lines on the right are computed from the sensors, not by the model, '
                f'and do not confirm which part is faulty. Fault modes in {dataset}: '
                f'{" or ".join(api_client.components()["fault_modes"][dataset])} (dataset context, no per-engine label).</div>', unsafe_allow_html=True)

# ---------- 4. sensor comparison ----------
with tab_compare:
    c1, c2 = st.columns([1, 2])
    sensor = c1.selectbox("Sensor", sensor_names, index=sensor_names.index("T50"), format_func=describe, key="cmp_sensor")
    default = fleet.head(3)["engine"].tolist() + fleet.tail(2)["engine"].tolist()
    picked = c2.multiselect("Engines (up to 6)", engines, default=default, max_selections=6, format_func=labels.get)
    fig = go.Figure()
    for k, e in enumerate(picked):
        df = pd.DataFrame(api_client.sensors(dataset, e, scaled=True)["readings"])
        smooth = df[sensor].rolling(10, min_periods=1).mean()
        status = fleet.set_index("engine").loc[e, "status"]
        fig.add_scatter(x=df["cycle"] - df["cycle"].max(), y=smooth, mode="lines",
                        name=f"{theme.STATUS_ICONS[status]} engine {e}",
                        line=dict(color=theme.SERIES[k % len(theme.SERIES)], width=2),
                        hovertemplate=f"engine {e}<br>%{{x}} cycles from latest<br>{sensor} %{{y:.3f}}<extra></extra>")
    fig.update_layout(xaxis_title="cycles before the latest reading (0 = now)",
                      yaxis_title=f"{sensor}, normalised (10-cycle average)", hovermode="closest")
    st.plotly_chart(theme.plotly_layout(fig, height=420), use_container_width=True)
    st.markdown('<div class="note">Engines are lined up at their latest reading. By default: the three engines '
                'closest to failure and the two healthiest. Engines near failure have already drifted further.</div>',
                unsafe_allow_html=True)

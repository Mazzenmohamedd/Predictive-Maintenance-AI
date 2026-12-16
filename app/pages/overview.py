import pandas as pd
import plotly.graph_objects as go
import streamlit as st

import api_client
import theme

dataset, model = st.session_state.dataset, st.session_state.model
s = api_client.settings()
fleet = pd.DataFrame(api_client.fleet(dataset, model))
counts = fleet["status"].value_counts().reindex(theme.STATUS_COLORS, fill_value=0)

theme.header("01", "Overview", f"Fleet health · {dataset}",
             f"Every test engine of {dataset} at its latest reading, predicted by the {model.upper()} ensemble.")

# ---------- KPI row ----------
healthy_share = counts["Healthy"] / len(fleet) * 100
cards = [
    ("Fleet health", f"{healthy_share:.0f}%", "engines in Healthy state", theme.STATUS_COLORS["Healthy"]),
    ("Total engines", len(fleet), f"in the {dataset} test set", theme.ACCENT),
    (f'{theme.STATUS_ICONS["Healthy"]} Healthy', counts["Healthy"], f"RUL > {s['warning_rul']}", theme.STATUS_COLORS["Healthy"]),
    (f'{theme.STATUS_ICONS["Warning"]} Warning', counts["Warning"],
     f"RUL {s['critical_rul'] + 1}–{s['warning_rul']}: plan maintenance", theme.STATUS_COLORS["Warning"]),
    (f'{theme.STATUS_ICONS["Critical"]} Critical', counts["Critical"],
     f"RUL ≤ {s['critical_rul']}: maintain now", theme.STATUS_COLORS["Critical"]),
    ("Avg predicted RUL", f"{fleet['rul'].mean():.0f}", "cycles left, fleet average", theme.ACCENT),
]
for col, card in zip(st.columns(len(cards)), cards):
    col.markdown(theme.kpi(*card), unsafe_allow_html=True)

st.write("")
left, right = st.columns([2.1, 1])

# ---------- predicted RUL of every engine ----------
with left:
    theme.panel_title("Predicted RUL by engine")
    ordered = fleet.sort_values("rul").reset_index(drop=True)
    fig = go.Figure()
    for status, color in theme.STATUS_COLORS.items():
        part = ordered[ordered["status"] == status]
        fig.add_bar(x=part.index, y=part["rul"], name=f"{theme.STATUS_ICONS[status]} {status}",
                    marker=dict(color=color, line=dict(width=0)), customdata=part[["engine", "true_rul", "cycles"]],
                    hovertemplate="Engine %{customdata[0]}<br>Predicted RUL %{y:.0f} cycles"
                                  "<br>True RUL %{customdata[1]:.0f}<br>%{customdata[2]} cycles run<extra></extra>")
    for value, name in [(s["critical_rul"], "Critical"), (s["warning_rul"], "Warning")]:
        fig.add_hline(y=value, line=dict(color=theme.STATUS_COLORS[name], width=1, dash="dot"),
                      annotation_text=f"{name} ≤ {value}", annotation_font_color=theme.MUTED,
                      annotation_position="top left")
    fig.update_layout(bargap=0.15, xaxis=dict(title="engines, lowest predicted RUL first", showticklabels=False),
                      yaxis=dict(title="predicted RUL (cycles)"))
    event = st.plotly_chart(theme.plotly_layout(fig, height=390), use_container_width=True,
                            on_select="rerun", selection_mode="points", key="fleet_chart")
    points = event.selection.points if event and event.selection else []
    st.markdown('<div class="note">Click a bar to open that engine in the 3D simulator.</div>',
                unsafe_allow_html=True)
    if points:
        # one bar trace per status, in STATUS_COLORS order: the trace and the bar's place in it give the engine
        status = list(theme.STATUS_COLORS)[points[0]["curve_number"]]
        clicked = ordered[ordered["status"] == status].iloc[points[0]["point_index"]]
        st.session_state.engine = int(clicked["engine"])
        st.session_state.engine_dataset = dataset
        st.switch_page("pages/simulator.py")

# ---------- engines that need attention ----------
with right:
    theme.panel_title("Engines needing attention")
    worst = fleet.sort_values("rul").head(9)
    rows = "".join(
        f'<div class="row-item"><div><b>Engine {r.engine}</b> <span class="muted">· {r.cycles} cycles run</span></div>'
        f'<div>{r.rul:.0f} <span class="muted">cycles</span> &nbsp;{theme.badge(r.status)}</div></div>'
        for r in worst.itertuples())
    st.markdown(f'<div style="background:{theme.PANEL};border:1px solid {theme.BORDER};border-radius:10px">{rows}</div>',
                unsafe_allow_html=True)
    pick = st.selectbox("Open in the 3D simulator", worst["engine"], format_func=lambda e: f"Engine {e}",
                        key="attention_pick")
    if st.button("Open engine", type="primary", use_container_width=True):
        st.session_state.engine = int(pick)
        st.session_state.engine_dataset = dataset
        st.switch_page("pages/simulator.py")
    st.download_button("Download maintenance report", api_client.maintenance_report(dataset, model),
                       file_name=f"maintenance_{dataset}_{model}.csv", mime="text/csv",
                       icon=":material/download:", use_container_width=True,
                       help="Every engine, most urgent first, with its predicted RUL, status, recommended action "
                            "(maintain now / plan within N cycles / no action) and how many alerts it has had. "
                            "Opens in Excel.")

st.write("")
left, right = st.columns([2.1, 1])

# ---------- alerts log ----------
with left:
    theme.panel_title("Recent alerts")
    alerts = pd.DataFrame(api_client.alerts(dataset))
    if alerts.empty:
        st.markdown('<div class="note">No alerts yet for this dataset.</div>', unsafe_allow_html=True)
    else:
        alerts["status"] = alerts["status"].map(lambda x: f"{theme.STATUS_ICONS[x]} {x}")
        st.dataframe(alerts[["time", "engine", "cycle", "rul", "status", "model"]], hide_index=True,
                     use_container_width=True, height=260,
                     column_config={"rul": st.column_config.NumberColumn("predicted RUL", format="%.1f"),
                                    "time": "time", "engine": "engine", "cycle": "cycle"})
    st.markdown('<div class="note">An alert is logged when an engine enters Warning or Critical '
                '(not again while it stays there).</div>', unsafe_allow_html=True)

# ---------- how far to trust the numbers ----------
with right:
    theme.panel_title("How accurate are the predictions?")
    comp = pd.DataFrame(api_client.comparison(dataset))
    test = comp[comp["Split"] == "test"].set_index("Model").loc[["XGBoost", "LSTM", "GRU"]]
    fig = go.Figure(go.Bar(
        x=test["RMSE"], y=test.index, orientation="h", text=[f"{v:.2f}" for v in test["RMSE"]],
        textposition="outside", marker=dict(color=[theme.ACCENT if m.lower() == model else "#3a4150" for m in test.index]),
        hovertemplate="%{y}: RMSE %{x:.2f} cycles<extra></extra>"))
    fig.update_layout(xaxis=dict(title="test RMSE (cycles, lower is better)", range=[0, test["RMSE"].max() * 1.25]))
    st.plotly_chart(theme.plotly_layout(fig, height=220, legend=False), use_container_width=True)
    m = test.loc[model.upper()]
    st.markdown(f'<div class="note">The {model.upper()} predictions here are off by about '
                f'<b>{m["MAE"]:.0f} cycles</b> on average (MAE) on the {dataset} test set.</div>',
                unsafe_allow_html=True)

"""Live fleet monitoring: the API replays every test engine from its first cycle (api/monitor.py) and this
page follows it, polling the run's status and new alerts once a second."""
import pandas as pd
import plotly.graph_objects as go
import streamlit as st

import api_client
import theme

GRID_COLUMNS = 20
WAITING = "#3a4150"                                  # engines not predicted yet
SYMBOLS = {"Healthy": "circle", "Warning": "triangle-up", "Critical": "square"}   # same shapes as the icons
SPEEDS = [1, 2, 5, 10, 25, 50, 100]

dataset, model = st.session_state.dataset, st.session_state.model
s = api_client.settings()

theme.header("04", "Live monitoring", "Live fleet monitoring",
             "The API replays every test engine from its first cycle, as if each sent a new sensor reading "
             "every tick. Each reading is predicted, saved, and raises an alert when the engine's status changes.")

started = api_client.monitor_status()


def history(status):
    """Status counts at every cycle this page has seen during the run (for the chart over time)."""
    if st.session_state.get("monitor_history", {}).get("run_id") != status["run_id"]:
        st.session_state.monitor_history = {"run_id": status["run_id"], "rows": {}}
    rows = st.session_state.monitor_history["rows"]
    cycle = max((e["cycle"] for e in status["engines"]), default=0)
    if cycle:
        rows[cycle] = status["counts"]
    return pd.DataFrame.from_dict(rows, orient="index").sort_index()


def fleet_grid(engines):
    """One marker per engine, coloured and shaped by its status, in engine order."""
    engines = engines.sort_values("engine").reset_index(drop=True)
    engines["col"], engines["row"] = engines.index % GRID_COLUMNS, engines.index // GRID_COLUMNS
    fig = go.Figure()
    for status, color in [("Not started", WAITING), *theme.STATUS_COLORS.items()]:
        part = engines[engines["status"] == status]
        name = status if status == "Not started" else f"{theme.STATUS_ICONS[status]} {status}"
        fig.add_scatter(
            x=part["col"], y=part["row"], mode="markers", name=name,
            marker=dict(symbol=SYMBOLS.get(status, "circle-open"), size=20, color=color,
                        line=dict(color=theme.PANEL, width=2)),
            customdata=part[["engine", "cycle", "last_cycle", "rul"]],
            hovertemplate="Engine %{customdata[0]}<br>cycle %{customdata[1]} of %{customdata[2]}"
                          "<br>predicted RUL %{customdata[3]:.0f}<extra></extra>")
    rows = engines["row"].max() + 1
    fig.update_xaxes(visible=False, range=[-0.7, GRID_COLUMNS - 0.3])
    fig.update_yaxes(visible=False, range=[rows - 0.4, -0.6])          # engine 1 top left
    return theme.plotly_layout(fig, height=70 + 34 * rows)


def counts_over_time(hist):
    fig = go.Figure()
    for status, color in theme.STATUS_COLORS.items():
        fig.add_scatter(x=hist.index, y=hist[status], name=f"{theme.STATUS_ICONS[status]} {status}",
                        mode="lines", stackgroup="fleet", line=dict(color=color, width=2),
                        hovertemplate=f"cycle %{{x}}<br>{status}: %{{y}} engines<extra></extra>")
    fig.update_layout(xaxis_title="cycle of the replay", yaxis_title="engines")
    return theme.plotly_layout(fig, height=270)


def alert_feed(events):
    if not events:
        st.markdown('<div class="note">No alerts yet in this run.</div>', unsafe_allow_html=True)
        return
    rows = "".join(
        f'<div class="row-item"><div>{"" if e["acknowledged"] else "<b>●</b> "}<b>Engine {e["engine"]}</b> '
        f'<span class="muted">· cycle {e["cycle"]} · RUL {e["rul"]:.0f}</span></div>'
        f'<div>{theme.badge(e["status"])}</div></div>'
        for e in reversed(events[-12:]))
    st.markdown(f'<div style="background:{theme.PANEL};border:1px solid {theme.BORDER};border-radius:10px">'
                f'{rows}</div>', unsafe_allow_html=True)


@st.fragment(run_every=1 if started["running"] else None)   # poll only while a run is going
def live():
    status = api_client.monitor_status()
    if status["running"] != started["running"]:
        st.rerun()                                         # a run started or ended: switch polling on or off

    # ---------- controls ----------
    c1, c2, c3, c4 = st.columns([1.4, 0.8, 0.8, 2.4], vertical_alignment="bottom")
    speed = c1.select_slider("Speed (cycles per second)", SPEEDS, value=10, disabled=status["running"],
                             help="How fast the replay runs. FD001's longest engine has 303 cycles.")
    if c2.button("Start", icon=":material/play_arrow:", type="primary", width="stretch",
                 disabled=status["running"]):
        api_client.start_monitor(dataset, model, speed)
        st.session_state.monitor_seen_id = 0
        st.rerun()
    if c3.button("Stop", icon=":material/stop:", width="stretch", disabled=not status["running"]):
        api_client.stop_monitor()
    if status["running"]:
        c4.markdown(f'<div class="note">● Running {status["dataset"]} · {status["model"].upper()} · '
                    f'{status["speed"]:g} cycles/s · run {status["run_id"]}</div>', unsafe_allow_html=True)
    elif status["run_id"]:
        c4.markdown(f'<div class="note">Last run {status["run_id"]}: {status["dataset"]} · '
                    f'{status["model"].upper()} (finished or stopped)</div>', unsafe_allow_html=True)
    if status["running"] and (status["dataset"], status["model"]) != (dataset, model):
        st.info(f"The run below is {status['dataset']} with {status['model'].upper()}. "
                f"Stop it to start one with {dataset} and {model.upper()}.")
    if status["error"]:
        st.error(f"The run stopped with an error: {status['error']}")

    if not status["run_id"]:
        st.markdown(f'<div class="note" style="margin-top:1rem">No run yet. Press <b>Start</b> to replay the '
                    f'{len(api_client.fleet(dataset, model))} test engines of {dataset} with the '
                    f'{model.upper()} ensemble.</div>', unsafe_allow_html=True)
        return

    engines = pd.DataFrame(status["engines"])
    events = api_client.monitor_events()

    # a toast for every alert that arrived since the last poll (a summary if there are many);
    # alerts that were there before the page opened (seen is None) get none
    seen = st.session_state.get("monitor_seen_id")
    new = [e for e in events if seen is not None and e["id"] > seen]
    if new:   # one toast per poll, the newest Critical alert first, so a fast replay doesn't flood the page
        e = max(new, key=lambda e: (e["status"] == "Critical", e["id"]))
        more = f" · +{len(new) - 1} more" if len(new) > 1 else ""
        st.toast(f"Engine {e['engine']} entered {e['status']} at cycle {e['cycle']} "
                 f"(predicted RUL {e['rul']:.0f}){more}", icon="🚨" if e["status"] == "Critical" else "⚠️")
    st.session_state.monitor_seen_id = events[-1]["id"] if events else 0

    # ---------- progress and KPIs ----------
    done = int((engines["cycle"] == engines["last_cycle"]).sum())
    cycle, longest = int(engines["cycle"].max()), int(engines["last_cycle"].max())
    st.progress(cycle / longest, text=f"Cycle {cycle} of {longest} · {done} of {len(engines)} engines "
                                      f"have reached their last reading")
    counts = status["counts"]
    cards = [(f'{theme.STATUS_ICONS[k]} {k}', counts[k], sub, theme.STATUS_COLORS[k]) for k, sub in [
        ("Healthy", f"RUL > {s['warning_rul']}"),
        ("Warning", f"RUL {s['critical_rul'] + 1}–{s['warning_rul']}: plan maintenance"),
        ("Critical", f"RUL ≤ {s['critical_rul']}: maintain now")]]
    unseen = sum(not e["acknowledged"] for e in events)
    cards.append(("Alerts this run", len(events), f"{unseen} not seen yet", theme.ACCENT))
    for col, card in zip(st.columns(len(cards)), cards):
        col.markdown(theme.kpi(*card), unsafe_allow_html=True)

    st.write("")
    left, right = st.columns([2.1, 1])
    with left:
        theme.panel_title(f"Fleet now · {status['dataset']}")
        st.plotly_chart(fleet_grid(engines), use_container_width=True, key="monitor_grid")
        st.markdown('<div class="note">One marker per engine, engine 1 top left. Hover for its cycle and '
                    'predicted RUL. An engine stops changing once it reaches its last test reading.</div>',
                    unsafe_allow_html=True)
    with right:
        theme.panel_title("Live alerts")
        alert_feed(events)
        if unseen and st.button(f"Mark {unseen} as seen", icon=":material/done_all:", width="stretch",
                                 key="mark_seen"):
            api_client.acknowledge_alerts(e["id"] for e in events if not e["acknowledged"])
            st.rerun(scope="fragment")
        st.markdown('<div class="note">An alert is raised when an engine enters Warning or Critical, '
                    'not again while it stays there.</div>', unsafe_allow_html=True)

    hist = history(status)
    if len(hist) > 1:
        theme.panel_title("Fleet status over the run")
        st.plotly_chart(counts_over_time(hist), use_container_width=True, key="monitor_history_chart")


live()

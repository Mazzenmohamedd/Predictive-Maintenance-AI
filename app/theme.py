"""Colours, CSS and small HTML building blocks shared by every page."""
import streamlit as st

BG = "#0b0d10"
PANEL = "#14171c"
BORDER = "rgba(255,255,255,0.08)"
TEXT = "#e8eaed"
MUTED = "#9aa0a6"
GRID = "#262a31"
ACCENT = "#4da3ff"

STATUS_COLORS = {"Healthy": "#0aac23", "Warning": "#fbb315", "Critical": "#dc3c3d"}
STATUS_ICONS = {"Healthy": "●", "Warning": "▲", "Critical": "■"}   # shape + label, never colour alone
# categorical colours (validated for the dark panel): operating conditions, engine parts, engines
SERIES = ["#338ced", "#e76624", "#00a888", "#d28e05", "#e24d8b", "#0aac23"]

CSS = f"""
<style>
.block-container {{ padding-top: 4.2rem; padding-bottom: 2rem; max-width: 1500px; }}   /* clear of Streamlit Cloud's top bar */
[data-testid="stSidebar"] {{ border-right: 1px solid {BORDER}; }}
.eyebrow {{ color: {ACCENT}; font-size: .78rem; letter-spacing: .14em; text-transform: uppercase; font-weight: 600; }}
.page-title {{ font-size: 1.9rem; font-weight: 700; margin: .1rem 0 .2rem 0; color: {TEXT}; }}
.page-sub {{ color: {MUTED}; font-size: .95rem; margin-bottom: 1.1rem; }}
.kpi {{ background: {PANEL}; border: 1px solid {BORDER}; border-radius: 10px; padding: 14px 16px;
        border-left: 4px solid var(--kpi-color, {ACCENT}); height: 100%; }}
.kpi .label {{ color: {MUTED}; font-size: .78rem; text-transform: uppercase; letter-spacing: .08em; }}
.kpi .value {{ color: {TEXT}; font-size: 2rem; font-weight: 700; line-height: 1.15; margin-top: 4px; }}
.kpi .sub {{ color: {MUTED}; font-size: .8rem; margin-top: 2px; }}
.panel-title {{ color: {TEXT}; font-size: .9rem; font-weight: 600; text-transform: uppercase;
                letter-spacing: .08em; margin: .4rem 0 .5rem 0; }}
.badge {{ display: inline-block; padding: 2px 9px; border-radius: 999px; font-size: .78rem; font-weight: 600;
          border: 1px solid currentColor; white-space: nowrap; }}
.row-item {{ display: flex; justify-content: space-between; align-items: center; padding: 7px 10px;
             border-bottom: 1px solid {BORDER}; font-size: .9rem; }}
.row-item .muted {{ color: {MUTED}; font-size: .8rem; }}
.note {{ color: {MUTED}; font-size: .82rem; }}

/* top bar instead of the sidebar */
[data-testid="stSidebar"], [data-testid="stSidebarCollapsedControl"] {{ display: none; }}
.brand {{ display: flex; align-items: center; gap: 14px; }}
.brand .tile {{ width: 52px; height: 52px; border-radius: 14px; background: {ACCENT}; display: flex;
                align-items: center; justify-content: center; flex-shrink: 0; }}
.brand .name {{ font-size: 1.9rem; font-weight: 800; color: {TEXT}; line-height: 1; letter-spacing: -.01em; }}
.brand .tag {{ color: {MUTED}; font-size: .85rem; margin-top: 5px; white-space: nowrap; }}
.st-key-topnav button {{ min-height: 58px; border-radius: 14px; font-weight: 700; font-size: 1.05rem;
                         background: {PANEL}; border: 1px solid {BORDER}; color: {TEXT};
                         box-shadow: 0 2px 0 rgba(0,0,0,.35); }}
.st-key-topnav button p {{ font-size: clamp(.85rem, 1vw, 1.05rem); font-weight: 700; white-space: nowrap; }}
.st-key-topnav button:hover {{ border-color: {ACCENT}; color: {ACCENT}; }}
.st-key-topnav button[kind="primary"] {{ background: {ACCENT}; border-color: {ACCENT}; color: #06121f; }}
.st-key-topnav button[kind="primary"]:hover {{ color: #06121f; }}
.topnav-rule {{ height: 5px; border-radius: 3px; background: {ACCENT}; opacity: .55; margin: 6px 0 14px 0; }}
.thresholds {{ padding-bottom: 10px; line-height: 2; }}
.thresholds .api {{ opacity: .7; }}
</style>
"""

# logo for the top bar: a fan seen from the front, drawn in plain SVG
LOGO = f"""<div class="brand"><div class="tile">
<svg width="30" height="30" viewBox="-15 -15 30 30" fill="none" stroke="#06121f" stroke-width="2.2"
     stroke-linecap="round"><circle r="12.5"/><circle r="2.6" fill="#06121f"/>
<path d="M0-2.6C3-6 3-9 1-11.5M2.3 1.3C6.7 2.3 9.5 1 10.5-2M-2.3 1.3C-3.7 5.6-2.4 8.4.8 10.5
         M-2.3-1.3C-6.7-2.3-9.5-1-10.5 2"/></svg>
</div><div><div class="name">MaintAI</div>
<div class="tag">Predictive maintenance · C-MAPSS</div></div></div>"""


def apply():
    st.markdown(CSS, unsafe_allow_html=True)


def header(number, eyebrow, title, subtitle):
    st.markdown(f'<div class="eyebrow">{number} · {eyebrow}</div>'
                f'<div class="page-title">{title}</div><div class="page-sub">{subtitle}</div>',
                unsafe_allow_html=True)


def kpi(label, value, sub="", color=ACCENT):
    return (f'<div class="kpi" style="--kpi-color:{color}"><div class="label">{label}</div>'
            f'<div class="value">{value}</div><div class="sub">{sub}</div></div>')


def badge(status):
    color = STATUS_COLORS[status]
    return f'<span class="badge" style="color:{color}">{STATUS_ICONS[status]} {status}</span>'


def panel_title(text):
    st.markdown(f'<div class="panel-title">{text}</div>', unsafe_allow_html=True)


def plotly_layout(fig, height=360, legend=True):
    """Dark, quiet chart chrome: recessive grid and axes, data in front."""
    fig.update_layout(
        height=height, margin=dict(l=10, r=10, t=30, b=10),
        paper_bgcolor=PANEL, plot_bgcolor=PANEL, font=dict(color=TEXT, size=12),
        hoverlabel=dict(bgcolor="#1d2128", bordercolor=BORDER, font_color=TEXT),
        showlegend=legend, legend=dict(orientation="h", yanchor="bottom", y=1.02, x=0, bgcolor="rgba(0,0,0,0)",
                                       font=dict(color=MUTED)),
    )
    fig.update_xaxes(gridcolor=GRID, zerolinecolor=GRID, linecolor="#3a3f47", tickfont=dict(color=MUTED),
                     title_font=dict(color=MUTED))
    fig.update_yaxes(gridcolor=GRID, zerolinecolor=GRID, linecolor="#3a3f47", tickfont=dict(color=MUTED),
                     title_font=dict(color=MUTED))
    return fig


def engine_picker(fleet, dataset, label="Engine"):
    """Engine selectbox shared by the pages. Engine numbers repeat across datasets, so a new dataset
    starts again from its engine closest to failure."""
    engines = fleet.sort_values("rul")["engine"].tolist()
    if st.session_state.get("engine_dataset") != dataset or st.session_state.get("engine") not in engines:
        st.session_state.engine = engines[0]
        st.session_state.engine_dataset = dataset
    labels = {r.engine: f"Engine {r.engine} · {STATUS_ICONS[r.status]} {r.status} · RUL {r.rul:.0f}"
              for r in fleet.itertuples()}
    return st.selectbox(label, engines, key="engine", format_func=labels.get), engines, labels

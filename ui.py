"""Visual layer: CSS, Plotly figures and small HTML components."""
from __future__ import annotations

import plotly.graph_objects as go
import streamlit as st

INK, MUTED, BLUE, ORANGE, PAPER, LINE = "#1B1F2A", "#6B7080", "#2874F0", "#E5581A", "#F7F5EF", "#E4E0D4"
FONT = "Inter, -apple-system, 'Segoe UI', sans-serif"

CSS = f"""
<style>
@import url('https://fonts.googleapis.com/css2?family=Fraunces:opsz,wght@9..144,500;9..144,600&family=Inter:wght@400;500;600&display=swap');
html, body, [class*="css"], .stApp {{ font-family: {FONT}; color: {INK}; }}
#MainMenu, footer, [data-testid="stDecoration"] {{ visibility: hidden; height: 0; }}
.block-container {{ padding-top: 2.2rem; padding-bottom: 3rem; max-width: 1180px; }}
h1, h2, h3, .serif {{ font-family: 'Fraunces', Georgia, serif !important; font-weight: 500 !important; letter-spacing: -0.01em; color: {INK}; }}
h3 {{ font-size: clamp(1.05rem, 1.7vw, 1.25rem) !important; margin-top: .4rem; line-height: 1.3 !important; overflow-wrap: break-word; }}
[data-testid="stSidebar"] {{ background: #FBFAF6; border-right: 1px solid {LINE}; }}
[data-testid="stSidebar"] .block-container {{ padding-top: 1.4rem; }}
.eyebrow {{ font-size: .72rem; letter-spacing: .09em; text-transform: uppercase; color: {MUTED}; font-weight: 600; margin: 1.1rem 0 .3rem; }}
.hero-kicker {{ font-size: .78rem; letter-spacing: .1em; text-transform: uppercase; color: {BLUE}; font-weight: 600; }}
.hero-title {{ font-family: 'Fraunces', Georgia, serif; font-size: clamp(1.45rem, 2.7vw, 2.3rem); line-height: 1.15; margin: .25rem 0 .5rem; font-weight: 500; overflow-wrap: break-word; }}
.hero-sub {{ color: {MUTED}; font-size: clamp(.9rem, 1.2vw, 1.02rem); max-width: 46rem; margin-bottom: 1.2rem; }}
.card {{ background: #fff; border: 1px solid {LINE}; border-radius: 10px; padding: 1rem 1.15rem; height: 100%; }}
.card .label {{ font-size: clamp(.62rem, .8vw, .74rem); letter-spacing: .04em; text-transform: uppercase; color: {MUTED}; font-weight: 600; line-height: 1.25; overflow-wrap: anywhere; }}
.card .value {{ font-family: 'Fraunces', Georgia, serif; font-size: clamp(1.3rem, 2.1vw, 2rem); line-height: 1.15; margin: .2rem 0; overflow-wrap: anywhere; }}
.card .note {{ font-size: clamp(.74rem, .9vw, .86rem); color: {MUTED}; line-height: 1.35; overflow-wrap: anywhere; }}
.verdict {{ border-left: 4px solid var(--c); background: #fff; border-radius: 0 10px 10px 0; padding: .9rem 1.1rem; margin: .4rem 0 1rem; border-top: 1px solid {LINE}; border-right: 1px solid {LINE}; border-bottom: 1px solid {LINE}; }}
.verdict .t {{ font-family: 'Fraunces', Georgia, serif; font-size: clamp(1.1rem, 1.8vw, 1.35rem); overflow-wrap: break-word; }}
.verdict .d {{ color: {MUTED}; font-size: .95rem; margin-top: .15rem; }}
.pill {{ display: inline-block; max-width: 100%; overflow-wrap: anywhere; font-size: .8rem; background: #fff; border: 1px solid {LINE}; border-radius: 999px; padding: .15rem .7rem; margin: 0 .35rem .35rem 0; color: {INK}; }}
.step {{ padding: .55rem .9rem; border-left: 2px solid {LINE}; margin-bottom: .45rem; font-size: .95rem; }}
.byline {{ text-align: right; font-size: .85rem; color: {MUTED}; line-height: 1.5; }}
.byline b {{ color: {INK}; font-size: 1rem; font-family: 'Fraunces', Georgia, serif; font-weight: 600; }}
.byline a {{ color: {INK}; text-decoration: none; border-bottom: 1px solid {BLUE}; }}
@media (max-width: 760px) {{ .byline {{ text-align: left; }} .block-container {{ padding-left: 1rem; padding-right: 1rem; }} .stTabs [data-baseweb="tab-list"] {{ gap: .8rem; overflow-x: auto; }} }}
.footer {{ border-top: 1px solid {LINE}; margin-top: 3rem; padding-top: 1rem; color: {MUTED}; font-size: .85rem; }}
.footer a {{ color: {INK}; text-decoration: none; border-bottom: 1px solid {BLUE}; }}
.footer a:hover {{ color: {BLUE}; }}
.disclaimer {{ margin-top: .7rem; padding: .7rem .9rem; background: #EFECE3; border-radius: 8px; font-size: .8rem; line-height: 1.5; }}
[data-testid="stImage"] img {{ border-radius: 12px; }}
.stTabs [data-baseweb="tab-list"] {{ gap: 1.4rem; border-bottom: 1px solid {LINE}; }}
.stTabs [data-baseweb="tab"] {{ padding: .5rem 0; font-weight: 500; }}
div[data-testid="stButton"] button {{ border-radius: 8px; border: 1px solid {LINE}; background: #fff; font-weight: 500; }}
div[data-testid="stButton"] button:hover {{ border-color: {BLUE}; color: {BLUE}; }}
</style>
"""


def inject_css():
    st.markdown(CSS, unsafe_allow_html=True)


def eyebrow(text: str, sidebar: bool = False):
    (st.sidebar if sidebar else st).markdown(f"<div class='eyebrow'>{text}</div>", unsafe_allow_html=True)


def card(label: str, value: str, note: str = ""):
    st.markdown(f"<div class='card'><div class='label'>{label}</div><div class='value'>{value}</div>"
                f"<div class='note'>{note}</div></div>", unsafe_allow_html=True)


def verdict(title: str, detail: str, colour: str):
    st.markdown(f"<div class='verdict' style='--c:{colour}'><div class='t'>{title}</div><div class='d'>{detail}</div></div>",
                unsafe_allow_html=True)


def byline(name: str, linkedin: str, github: str):
    st.markdown(f"<div class='byline'>Built by<br><b>{name}</b><br>"
                f"<a href='{linkedin}' target='_blank' rel='noopener noreferrer'>LinkedIn</a> &middot; "
                f"<a href='{github}' target='_blank' rel='noopener noreferrer'>GitHub</a></div>", unsafe_allow_html=True)


def footer(name: str, linkedin: str, github: str):
    st.markdown(
        f"<div class='footer'>Designed and built by <b>{name}</b> &middot; "
        f"<a href='{linkedin}' target='_blank' rel='noopener noreferrer'>LinkedIn</a> &middot; "
        f"<a href='{github}' target='_blank' rel='noopener noreferrer'>Source code</a>"
        "<div class='disclaimer'><b>Disclaimer.</b> This is a capstone project built for learning and portfolio purposes. "
        "It uses a historical, publicly shared customer-support dataset (28 Jul - 31 Aug 2023); it is <b>not real, live or current Flipkart data</b>, "
        "and the predictions describe that dataset only. This project is independent and is not affiliated with, sponsored or endorsed by Flipkart. "
        "The Flipkart name and logo are trademarks of their respective owner and are used here only for identification.</div></div>",
        unsafe_allow_html=True)


def _layout(fig, height):
    fig.update_layout(height=height, margin=dict(l=0, r=10, t=10, b=0), paper_bgcolor="rgba(0,0,0,0)", plot_bgcolor="rgba(0,0,0,0)",
                      font=dict(family=FONT, color=INK, size=13), showlegend=False)
    return fig


def risk_bar(p: float, base: float, thr: float):
    """One clean scale: where this contact sits relative to the average and to the flag threshold."""
    fig = go.Figure()
    fig.add_shape(type="rect", x0=0, x1=1, y0=0.35, y1=0.65, fillcolor="#E9E5D9", line_width=0)
    fig.add_shape(type="rect", x0=0, x1=min(p, 1), y0=0.35, y1=0.65, fillcolor=ORANGE if p >= thr else BLUE, line_width=0)
    for x, text in [(base, f"average {base:.0%}"), (thr, f"flag line {thr:.0%}")]:
        fig.add_shape(type="line", x0=x, x1=x, y0=0.2, y1=0.8, line=dict(color=INK, width=1.5, dash="dot"))
        fig.add_annotation(x=x, y=0.95, text=text, showarrow=False, font=dict(size=11, color=MUTED), yanchor="bottom")
    fig.update_xaxes(range=[0, 1], tickformat=".0%", showgrid=False, zeroline=False, tickfont=dict(color=MUTED, size=11))
    fig.update_yaxes(visible=False, range=[0, 1.2])
    return _layout(fig, 120)


def lever_chart(items: list[dict]):
    fig = go.Figure(go.Bar(y=[d["label"] for d in items][::-1], x=[d["delta"] * 100 for d in items][::-1], orientation="h",
                           marker_color=BLUE, text=[f"-{d['delta'] * 100:.0f} pts" for d in items][::-1], textposition="outside",
                           cliponaxis=False, hovertemplate="%{y}<br>risk drops by %{x:.1f} points<extra></extra>"))
    fig.update_xaxes(visible=False, range=[0, max(d["delta"] for d in items) * 100 * 1.35])
    fig.update_yaxes(tickfont=dict(size=13), automargin=True)
    return _layout(fig, 70 + 52 * len(items))


def rate_bars(data: dict, avg: float, order: list | None = None, min_n: int = 0, height: int | None = None):
    """Horizontal bars of low-rating rate per group; orange = worse than average."""
    rows = [(k, v["rate"], v["n"]) for k, v in data.items() if v["n"] >= min_n]
    rows = [r for r in rows if r[0] in order] if order else rows
    rows = sorted(rows, key=lambda r: order.index(r[0])) if order else sorted(rows, key=lambda r: r[1])
    if order:
        rows = rows[::-1]
    fig = go.Figure(go.Bar(y=[r[0] for r in rows], x=[r[1] * 100 for r in rows], orientation="h",
                           marker_color=[ORANGE if r[1] > avg else BLUE for r in rows],
                           text=[f"{r[1]:.1%}" for r in rows], textposition="outside", cliponaxis=False,
                           customdata=[r[2] for r in rows], hovertemplate="%{y}: %{x:.1f}% (n=%{customdata:,})<extra></extra>"))
    fig.add_vline(x=avg * 100, line=dict(color=INK, width=1, dash="dot"))
    fig.update_xaxes(visible=False, range=[0, max(r[1] for r in rows) * 100 * 1.25])
    fig.update_yaxes(automargin=True)
    return _layout(fig, height or 60 + 34 * len(rows))


def importance_bars(items: list[dict]):
    items = items[:8][::-1]
    nice = {"log_response_time": "Response time", "Sub-category": "Issue sub-category", "Agent_name": "Agent", "log_item_price": "Item price",
            "days_since_order": "Days since order", "Supervisor": "Supervisor", "Manager": "Manager", "category": "Issue category",
            "Agent Shift": "Shift", "has_order_id": "Order ID present", "report_hour": "Hour of day", "report_dow": "Weekday"}
    fig = go.Figure(go.Bar(y=[nice.get(d["feature"], d["feature"]) for d in items], x=[d["importance"] for d in items], orientation="h",
                           marker_color=BLUE, text=[f"{d['importance']:.3f}" for d in items], textposition="outside", cliponaxis=False))
    fig.update_xaxes(visible=False, range=[0, max(d["importance"] for d in items) * 1.25])
    fig.update_yaxes(automargin=True)
    return _layout(fig, 70 + 34 * len(items))


def lift_bars(deciles: list[dict], base: float):
    fig = go.Figure(go.Bar(x=[str(d["decile"]) for d in deciles], y=[d["rate"] * 100 for d in deciles],
                           marker_color=[ORANGE if d["rate"] > base else BLUE for d in deciles],
                           text=[f"{d['rate']:.0%}" for d in deciles], textposition="outside", cliponaxis=False))
    fig.add_hline(y=base * 100, line=dict(color=INK, width=1, dash="dot"))
    fig.update_xaxes(title="Risk decile (1 = contacts the model rates riskiest)", tickfont=dict(color=MUTED))
    fig.update_yaxes(visible=False, range=[0, max(d["rate"] for d in deciles) * 100 * 1.2])
    return _layout(fig, 300)

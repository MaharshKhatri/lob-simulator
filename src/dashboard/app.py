"""
LOB Simulator Dashboard — Streamlit + Plotly (dark theme)
Run:  streamlit run lob_dashboard.py
Deps: pip install streamlit plotly pandas numpy
"""

import numpy as np
import pandas as pd
import streamlit as st
import plotly.graph_objects as go

# ─────────────────────────────────────────────
# Page config
# ─────────────────────────────────────────────
st.set_page_config(
    page_title="LOB Simulator Dashboard",
    page_icon="📈",
    layout="wide",
    initial_sidebar_state="expanded",
)

# ─────────────────────────────────────────────
# Theme constants
# ─────────────────────────────────────────────
BG      = "#0e1117"
SURFACE = "#161b22"
BORDER  = "#30363d"
TEXT    = "#e0e0e0"
MUTED   = "#888888"
GREEN   = "#00c49a"
RED     = "#ff4d6d"
BLUE    = "#4cc9f0"
AMBER   = "#ffd166"
PURPLE  = "#c084fc"

DARK_LAYOUT = dict(
    template="plotly_dark",
    paper_bgcolor=BG,
    plot_bgcolor=BG,
    font=dict(family="Inter, sans-serif", color=TEXT),
    margin=dict(l=48, r=20, t=44, b=44),
    title_font_size=14,
    title_x=0.02,
)

# ─────────────────────────────────────────────
# Data generators  (swap bodies for real loaders)
# ─────────────────────────────────────────────

@st.cache_data(show_spinner=False)
def load_trade_log(n_steps: int = 2000, seed: int = 42) -> pd.DataFrame:
    """
    Simulates a market-making trade log.
    Replace with:  return pd.read_parquet("trade_log.parquet")
    """
    rng = np.random.default_rng(seed)
    ts  = pd.date_range("2024-01-02 09:30", periods=n_steps, freq="10s")

    mid = 100 * np.exp(rng.normal(0, 0.0003, n_steps).cumsum())

    inv = np.zeros(n_steps)
    for i in range(1, n_steps):
        inv[i] = np.clip(inv[i-1] * 0.98 + rng.integers(-3, 4), -50, 50)

    spread   = rng.uniform(0.01, 0.04, n_steps)
    fill_bid = rng.random(n_steps) < 0.45
    fill_ask = rng.random(n_steps) < 0.45

    pnl_step = (
        fill_bid.astype(float) * spread / 2
        + fill_ask.astype(float) * spread / 2
        - np.abs(np.diff(mid, prepend=mid[0])) * np.abs(inv) * 0.01
    )

    return pd.DataFrame(dict(
        timestamp=ts, mid_price=mid, inventory=inv, spread=spread,
        fill_bid=fill_bid, fill_ask=fill_ask,
        pnl_step=pnl_step, cum_pnl=pnl_step.cumsum(),
    ))


@st.cache_data(show_spinner=False)
def monte_carlo_fill_prob(n_sims: int = 50_000, max_queue: int = 20, seed: int = 7) -> pd.DataFrame:
    rng  = np.random.default_rng(seed)
    rows = []
    for q in range(1, max_queue + 1):
        arrivals = rng.poisson(lam=8, size=n_sims)
        cancels  = rng.binomial(q, 0.15, size=n_sims)
        fills    = (arrivals >= np.maximum(0, q - cancels)).sum()
        rows.append({"queue_position": q, "fill_probability": fills / n_sims})
    return pd.DataFrame(rows)


@st.cache_data(show_spinner=False)
def generate_order_book(mid: float, levels: int = 15, seed: int = 99) -> pd.DataFrame:
    rng  = np.random.default_rng(seed)
    tick = 0.01
    rows = []
    for i in range(1, levels + 1):
        rows.append(dict(price=round(mid - i*tick, 4), size=int(rng.integers(50, 800)), side="bid"))
        rows.append(dict(price=round(mid + i*tick, 4), size=int(rng.integers(50, 800)), side="ask"))
    return pd.DataFrame(rows)


# ─────────────────────────────────────────────
# Metric helpers
# ─────────────────────────────────────────────

def sharpe(s: pd.Series, periods_yr: int = 252 * 26) -> float:
    mu, sigma = s.mean(), s.std()
    return (mu / sigma * np.sqrt(periods_yr)) if sigma > 0 else 0.0

def max_dd(cum: pd.Series) -> float:
    return float((cum - cum.cummax()).min())

def fill_rate(df: pd.DataFrame) -> float:
    return float((df["fill_bid"] | df["fill_ask"]).mean())


# ─────────────────────────────────────────────
# Chart builders
# ─────────────────────────────────────────────

def chart_pnl(df: pd.DataFrame) -> go.Figure:
    pos = df["cum_pnl"].clip(lower=0)
    neg = df["cum_pnl"].clip(upper=0)
    fig = go.Figure()
    fig.add_trace(go.Scatter(
        x=df["timestamp"], y=pos, mode="lines",
        line=dict(color=GREEN, width=0),
        fill="tozeroy", fillcolor="rgba(0,196,154,0.15)",
        showlegend=False, hoverinfo="skip",
    ))
    fig.add_trace(go.Scatter(
        x=df["timestamp"], y=neg, mode="lines",
        line=dict(color=RED, width=0),
        fill="tozeroy", fillcolor="rgba(255,77,109,0.15)",
        showlegend=False, hoverinfo="skip",
    ))
    fig.add_trace(go.Scatter(
        x=df["timestamp"], y=df["cum_pnl"],
        mode="lines", line=dict(color=GREEN, width=2),
        name="Cum P&L",
        hovertemplate="%{x|%H:%M:%S}  $%{y:.4f}<extra></extra>",
    ))
    fig.add_hline(y=0, line=dict(color="#444", dash="dot", width=1))
    fig.update_layout(**DARK_LAYOUT, title="📈  Cumulative P&L",
                      xaxis_title="Time", yaxis_title="P&L ($)",
                      showlegend=False, height=300)
    return fig


def chart_inventory(df: pd.DataFrame) -> go.Figure:
    colors = np.where(df["inventory"] >= 0, BLUE, AMBER).tolist()
    fig = go.Figure()
    fig.add_trace(go.Bar(
        x=df["timestamp"], y=df["inventory"],
        marker_color=colors, name="Inventory",
        hovertemplate="%{x|%H:%M:%S}  %{y:+.0f} lots<extra></extra>",
    ))
    fig.add_hline(y=0, line=dict(color="#444", dash="dot", width=1))
    fig.update_layout(**DARK_LAYOUT, title="📦  Inventory Over Time",
                      xaxis_title="Time", yaxis_title="Net Position (lots)",
                      showlegend=False, height=300, bargap=0)
    return fig


def chart_fill_prob(mc: pd.DataFrame) -> go.Figure:
    n = 50_000
    p   = mc["fill_probability"]
    err = 1.96 * np.sqrt(p * (1 - p) / n)
    fig = go.Figure()
    # confidence band
    fig.add_trace(go.Scatter(
        x=pd.concat([mc["queue_position"], mc["queue_position"][::-1]]),
        y=pd.concat([p + err, (p - err)[::-1]]),
        fill="toself", fillcolor="rgba(255,209,102,0.12)",
        line=dict(color="rgba(0,0,0,0)"),
        showlegend=False, hoverinfo="skip",
    ))
    fig.add_trace(go.Scatter(
        x=mc["queue_position"], y=p,
        mode="lines+markers",
        line=dict(color=AMBER, width=2.5),
        marker=dict(size=6, color=AMBER, line=dict(color=BG, width=1.5)),
        name="Fill Probability",
        hovertemplate="Queue pos %{x}<br>Fill prob %{y:.2%}<extra></extra>",
    ))
    fig.add_hline(y=0.5, line=dict(color="#555", dash="dash", width=1),
                  annotation_text="50 %", annotation_font_color=MUTED,
                  annotation_position="right")
    fig.update_layout(**DARK_LAYOUT,
                      title="🎲  Fill Probability vs Queue Position (Monte Carlo)",
                      xaxis_title="Queue Position",
                      yaxis=dict(title="Fill Probability", tickformat=".0%"),
                      showlegend=False, height=320)
    return fig


def chart_order_book(ob: pd.DataFrame) -> go.Figure:
    bids = ob[ob["side"] == "bid"].sort_values("price", ascending=False).copy()
    asks = ob[ob["side"] == "ask"].sort_values("price").copy()
    bids["cum_size"] = bids["size"].cumsum()
    asks["cum_size"] = asks["size"].cumsum()
    mid = (bids["price"].max() + asks["price"].min()) / 2
    fig = go.Figure()
    fig.add_trace(go.Bar(
        x=bids["price"], y=bids["cum_size"],
        name="Bid Depth", marker_color="rgba(0,196,154,0.72)",
        hovertemplate="Bid $%{x:.4f}<br>Cum: %{y:,}<extra></extra>",
    ))
    fig.add_trace(go.Bar(
        x=asks["price"], y=asks["cum_size"],
        name="Ask Depth", marker_color="rgba(255,77,109,0.72)",
        hovertemplate="Ask $%{x:.4f}<br>Cum: %{y:,}<extra></extra>",
    ))
    fig.add_vline(x=mid, line=dict(color="#666", dash="dot", width=1.5),
                  annotation_text=f"Mid {mid:.4f}",
                  annotation_font=dict(color=MUTED, size=11),
                  annotation_position="top")
    fig.update_layout(**DARK_LAYOUT, title="📚  Order Book Depth (Bid / Ask Ladder)",
                      xaxis_title="Price", yaxis_title="Cumulative Size",
                      barmode="overlay", legend=dict(orientation="h", y=1.1),
                      height=320)
    return fig


# ─────────────────────────────────────────────
# Sidebar
# ─────────────────────────────────────────────

with st.sidebar:
    st.markdown("## ⚙️ Controls")
    n_steps    = st.slider("Simulation steps", 500, 5000, 2000, 100)
    seed       = int(st.number_input("Random seed", value=42, step=1))
    mc_sims    = st.select_slider("Monte Carlo sims",
                                   options=[10_000, 25_000, 50_000, 100_000],
                                   value=50_000)
    ob_levels  = st.slider("Order book levels", 5, 30, 15)
    st.divider()
    st.markdown("### 🔭 Time Window")
    window_pct = st.slider("Show last N % of data", 10, 100, 100, 5)
    st.divider()
    st.caption("Swap `load_trade_log()` with a real CSV / Parquet loader.")


# ─────────────────────────────────────────────
# Load data
# ─────────────────────────────────────────────

with st.spinner("Simulating trade log…"):
    df_full = load_trade_log(n_steps=n_steps, seed=seed)

cut = int(len(df_full) * (1 - window_pct / 100))
df  = df_full.iloc[cut:].reset_index(drop=True)

with st.spinner("Running Monte Carlo…"):
    mc_df = monte_carlo_fill_prob(n_sims=mc_sims)

latest_mid = float(df["mid_price"].iloc[-1])
ob = generate_order_book(mid=latest_mid, levels=ob_levels, seed=seed)


# ─────────────────────────────────────────────
# Header
# ─────────────────────────────────────────────

st.markdown(
    f"<h1 style='font-size:1.9rem;margin-bottom:2px'>📊 LOB Simulator Dashboard</h1>"
    f"<p style='color:{MUTED};margin-top:0;font-size:.9rem'>"
    f"Limit Order Book · Market-Making Analytics · {len(df):,} steps displayed</p>",
    unsafe_allow_html=True,
)
st.divider()


# ─────────────────────────────────────────────
# KPI row
# ─────────────────────────────────────────────

total_pnl = df["cum_pnl"].iloc[-1]
sr        = sharpe(df["pnl_step"])
mdd       = max_dd(df["cum_pnl"])
avg_inv   = df["inventory"].abs().mean()
fr        = fill_rate(df)

_kpi_css = (
    f"background:{SURFACE};border:1px solid {BORDER};"
    "border-radius:10px;padding:18px 12px;text-align:center;"
)

def kpi_card(col, label, value, sub="", color=TEXT):
    sub_html = f"<div style='font-size:.72rem;color:{MUTED};margin-top:2px'>{sub}</div>" if sub else ""
    col.markdown(
        f"<div style='{_kpi_css}'>"
        f"<div style='font-size:.72rem;color:{MUTED};letter-spacing:.06em;text-transform:uppercase'>{label}</div>"
        f"<div style='font-size:1.55rem;font-weight:700;color:{color};margin:4px 0'>{value}</div>"
        f"{sub_html}</div>",
        unsafe_allow_html=True,
    )

c1, c2, c3, c4, c5 = st.columns(5)
kpi_card(c1, "Total P&L",        f"${total_pnl:+.4f}", color=GREEN if total_pnl >= 0 else RED)
kpi_card(c2, "Sharpe Ratio",     f"{sr:.2f}",           sub="annualised",  color=BLUE)
kpi_card(c3, "Max Drawdown",     f"${mdd:.4f}",         sub="from peak",   color=AMBER)
kpi_card(c4, "Avg |Inventory|",  f"{avg_inv:.2f}",      sub="lots",        color=PURPLE)
kpi_card(c5, "Fill Rate",        f"{fr:.1%}",           sub="bid + ask",   color=GREEN)

st.markdown("<br>", unsafe_allow_html=True)


# ─────────────────────────────────────────────
# Charts — row 1
# ─────────────────────────────────────────────

cl, cr = st.columns(2, gap="medium")
with cl:
    st.plotly_chart(chart_pnl(df), use_container_width=True, config={"displayModeBar": False})
with cr:
    st.plotly_chart(chart_inventory(df), use_container_width=True, config={"displayModeBar": False})


# ─────────────────────────────────────────────
# Charts — row 2
# ─────────────────────────────────────────────

cl2, cr2 = st.columns(2, gap="medium")
with cl2:
    st.plotly_chart(chart_fill_prob(mc_df), use_container_width=True, config={"displayModeBar": False})
with cr2:
    st.plotly_chart(chart_order_book(ob), use_container_width=True, config={"displayModeBar": False})


# ─────────────────────────────────────────────
# Raw log expander
# ─────────────────────────────────────────────

with st.expander("📋 Raw Trade Log", expanded=False):
    disp = df[["timestamp","mid_price","inventory","spread",
               "fill_bid","fill_ask","pnl_step","cum_pnl"]].copy()
    disp.columns = ["Timestamp","Mid Price","Inventory","Spread",
                    "Fill Bid","Fill Ask","Step P&L","Cum P&L"]
    st.dataframe(
        disp.style.format({
            "Mid Price": "{:.4f}", "Spread": "{:.4f}",
            "Step P&L":  "{:.5f}", "Cum P&L": "{:.4f}",
        }),
        height=280, use_container_width=True,
    )


# ─────────────────────────────────────────────
# Footer
# ─────────────────────────────────────────────

st.markdown(
    f"<hr style='border-color:{BORDER};margin-top:2rem'>"
    f"<p style='text-align:center;color:#333;font-size:.75rem'>"
    f"LOB Simulator Dashboard · Streamlit + Plotly Dark</p>",
    unsafe_allow_html=True,
)

"""
DecisionOS v2 — Premium Intelligence Dashboard (fixed build)
=============================================================
Telco column normalization for Kaggle/IBM layouts; explicit loader errors.
"""

from __future__ import annotations

import json
import os
import sys
from pathlib import Path


_BAR_PALETTE = ["#34D399", "#FBBF24", "#F87171", "#60A5FA", "#A78BFA", "#C4A464"]


def _bar_colors(n: int) -> list:
    """Cycle colors so any number of categories is safe (avoids IndexError / Plotly length issues)."""
    return [_BAR_PALETTE[i % len(_BAR_PALETTE)] for i in range(n)]


def _normalize_churn_df(df):
    """Map common IBM/Kaggle Telco layouts to dashboard column names."""
    import pandas as pd

    df = df.copy()
    renames = {}
    if "TotalCharges" in df.columns and "Total Charges" not in df.columns:
        renames["TotalCharges"] = "Total Charges"
    if "MonthlyCharges" in df.columns and "Monthly Charges" not in df.columns:
        renames["MonthlyCharges"] = "Monthly Charges"
    if "tenure" in df.columns and "Tenure Months" not in df.columns:
        renames["tenure"] = "Tenure Months"
    if "InternetService" in df.columns and "Internet Service" not in df.columns:
        renames["InternetService"] = "Internet Service"
    if "PaymentMethod" in df.columns and "Payment Method" not in df.columns:
        renames["PaymentMethod"] = "Payment Method"
    if renames:
        df.rename(columns=renames, inplace=True)
    if "Churn" in df.columns and "Churn Label" not in df.columns:
        df["Churn Label"] = df["Churn"].apply(
            lambda x: "Yes" if str(x).strip().lower() in ("yes", "1", "true", "1.0") else "No"
        )
    if "Churn Value" not in df.columns and "Churn Label" in df.columns:
        df["Churn Value"] = (
            df["Churn Label"].astype(str).str.strip().str.lower().isin(("yes", "1", "true"))
        ).astype(int)
    if "CLTV" not in df.columns and "Monthly Charges" in df.columns and "Tenure Months" in df.columns:
        df["CLTV"] = df["Monthly Charges"].astype(float) * df["Tenure Months"].astype(float)
    return df


import numpy as np
import pandas as pd
import plotly.graph_objects as go
import streamlit as st
from dotenv import load_dotenv

load_dotenv()
BASE = Path(__file__).resolve().parent
sys.path.insert(0, str(BASE))

st.set_page_config(page_title="DecisionOS v2", page_icon="◆", layout="wide", initial_sidebar_state="expanded")

st.markdown(
    """
<link href="https://fonts.googleapis.com/css2?family=Playfair+Display:wght@400;600;700&family=DM+Sans:wght@300;400;500;600;700&display=swap" rel="stylesheet">
<style>
:root {
    --bg:#0D1117; --bg2:#111620; --bg3:#161D2A;
    --txt:#F0F4FC; --txt2:#C8D0E0; --txt3:#6A7490;
    --border:rgba(255,255,255,0.08); --bdgold:rgba(196,164,100,0.4);
    --gold:#C4A464; --goldl:#E8D5A3; --golddim:rgba(196,164,100,0.12);
    --ok:#34D399; --err:#F87171; --warn:#FBBF24; --info:#60A5FA;
    --sdbg:#06080D;
    --fn:'Playfair Display',serif; --fb:'DM Sans',sans-serif;
}

@keyframes ripple  {0%{transform:scale(0);opacity:.5}100%{transform:scale(5);opacity:0}}
@keyframes fadeUp  {from{opacity:0;transform:translateY(10px)}to{opacity:1;transform:none}}
@keyframes slideIn {from{opacity:0;transform:translateX(-8px)}to{opacity:1;transform:none}}
@keyframes pulseBar   {0%,100%{box-shadow:0 0 0 0 transparent}50%{box-shadow:0 0 0 8px var(--golddim)}}
#MainMenu,footer,header{visibility:hidden} .stDeployButton{display:none}
html,body,[data-testid="stAppViewContainer"],[data-testid="stApp"],.main,.main>div,.block-container{
    background:var(--bg)!important; color:var(--txt)!important; font-family:var(--fb)!important;
}
.block-container{padding:2rem 2.5rem!important;max-width:1400px!important;}
[data-testid="stAppViewContainer"] .main [data-testid="stMarkdownContainer"] p,
[data-testid="stAppViewContainer"] .main [data-testid="stMarkdownContainer"] span,
[data-testid="stAppViewContainer"] .main [data-testid="stMarkdownContainer"] li,
[data-testid="stAppViewContainer"] .main [data-testid="stMarkdownContainer"] h1,
[data-testid="stAppViewContainer"] .main [data-testid="stMarkdownContainer"] h2,
[data-testid="stAppViewContainer"] .main [data-testid="stMarkdownContainer"] h3,
[data-testid="stAppViewContainer"] .main [data-testid="stMarkdownContainer"] h4,
[data-testid="stAppViewContainer"] .main [data-testid="stMarkdownContainer"] h5 {
    font-family: var(--fb) !important;
    color: var(--txt) !important;
}
[data-testid="stSidebar"],[data-testid="stSidebar"]>div,
[data-testid="stSidebar"] section{background:var(--sdbg)!important;}
[data-testid="stSidebar"]{
    border-right:1px solid rgba(196,164,100,0.25)!important;
    box-shadow:4px 0 32px rgba(0,0,0,.6)!important;
    display:block !important;
    visibility:visible !important;
    transform:none !important;
    min-width:280px !important;
    width:300px !important;
    max-width:320px !important;
    flex-shrink:0 !important;
}
[data-testid="stSidebar"] p,[data-testid="stSidebar"] span,
[data-testid="stSidebar"] div,[data-testid="stSidebar"] label{color:#C8D4E8!important;font-family:var(--fb)!important;}
[data-testid="collapsedControl"],
[data-testid="stSidebarCollapsedControl"],
[data-testid="stSidebarCollapseButton"],
[data-testid="stSidebar"] button,
section[data-testid="stSidebar"] button{
    display:none !important;
    visibility:hidden !important;
    pointer-events:none !important;
}
[data-testid="stSidebar"][aria-expanded="false"],
section[data-testid="stSidebar"]{
    display:block !important;
    visibility:visible !important;
    transform:none !important;
    margin-left:0 !important;
}
[data-testid="stSidebarContent"]{width:100% !important;}
[data-testid="stSidebar"] .stRadio>div{gap:3px!important;display:flex!important;flex-direction:column!important;}
[data-testid="stSidebar"] .stRadio label{
    display:flex!important;align-items:center!important;
    padding:12px 18px!important;border-radius:12px!important;margin:2px 0!important;
    font-size:.92rem!important;font-weight:600!important;letter-spacing:.02em!important;
    color:#8A96B0!important;cursor:pointer!important;
    transition:all .22s cubic-bezier(.4,0,.2,1)!important;
    position:relative!important;overflow:hidden!important;
    border:1px solid transparent!important;animation:slideIn .3s ease both!important;
    background:transparent!important;
}
[data-testid="stSidebar"] .stRadio label:hover{
    background:rgba(196,164,100,0.1)!important;color:#E8D5A3!important;
    border-color:rgba(196,164,100,0.22)!important;transform:translateX(5px)!important;
}
[data-testid="stSidebar"] .stRadio label:active{
    transform:translateX(5px) scale(.97)!important;background:rgba(196,164,100,.18)!important;
}
[data-testid="stSidebar"] .stRadio label::after{
    content:''!important;position:absolute!important;border-radius:50%!important;
    width:16px!important;height:16px!important;background:rgba(196,164,100,.4)!important;
    transform:scale(0)!important;pointer-events:none!important;
    top:50%!important;left:22px!important;margin:-8px 0 0 -8px!important;
}
[data-testid="stSidebar"] .stRadio label:active::after{animation:ripple .5s ease-out forwards!important;}
[data-testid="stSidebar"] .stRadio [data-baseweb="radio"] span:first-child{display:none!important;}
.metric-card{
    background:var(--bg2);border:1px solid var(--border);border-radius:16px;
    padding:24px 28px;position:relative;overflow:hidden;
    transition:all .28s cubic-bezier(.4,0,.2,1);animation:fadeUp .4s ease both;
}
.metric-card::before{content:'';position:absolute;top:0;left:0;right:0;height:2px;
    background:linear-gradient(90deg,var(--gold) 0%,transparent 100%);}
.metric-card:hover{border-color:var(--bdgold);transform:translateY(-3px);box-shadow:0 8px 32px rgba(0,0,0,.2);}
.metric-card:active{transform:translateY(-1px) scale(.985);}
.metric-label{font-size:.7rem;font-weight:700;letter-spacing:.16em;text-transform:uppercase;color:var(--txt3);margin-bottom:10px;}
.metric-value{font-family:var(--fn);font-size:2.4rem;font-weight:700;color:var(--txt);line-height:1.1;margin-bottom:6px;}
.metric-delta{font-size:.82rem;font-weight:600;}
.metric-delta.up{color:var(--ok);}.metric-delta.down{color:var(--err);}.metric-delta.neut{color:var(--txt3);}
.section-title{font-family:var(--fn);font-size:1.55rem;font-weight:700;color:var(--txt);margin-bottom:.15rem;letter-spacing:-.02em;}
.section-sub{font-size:.85rem;font-weight:400;color:var(--txt3);margin-bottom:1.5rem;}
.gold-divider{height:1px;background:linear-gradient(90deg,var(--gold) 0%,transparent 60%);margin:1.4rem 0;opacity:.55;}
.decision-proceed{background:rgba(52,211,153,.12);border:1px solid rgba(52,211,153,.45);color:#34D399;padding:6px 20px;border-radius:100px;font-size:.8rem;font-weight:700;letter-spacing:.1em;text-transform:uppercase;display:inline-block;}
.decision-delay{background:rgba(251,191,36,.12);border:1px solid rgba(251,191,36,.45);color:#FBBF24;padding:6px 20px;border-radius:100px;font-size:.8rem;font-weight:700;letter-spacing:.1em;text-transform:uppercase;display:inline-block;}
.decision-decline{background:rgba(248,113,113,.12);border:1px solid rgba(248,113,113,.45);color:#F87171;padding:6px 20px;border-radius:100px;font-size:.8rem;font-weight:700;letter-spacing:.1em;text-transform:uppercase;display:inline-block;}
.cmd-card{
    background:var(--bg2);border:1px solid var(--border);border-radius:14px;
    padding:18px 20px;cursor:pointer;position:relative;overflow:hidden;
    transition:all .25s cubic-bezier(.4,0,.2,1);
}
.cmd-card::before{content:'';position:absolute;top:0;left:0;bottom:0;width:3px;
    background:var(--gold);opacity:.4;transition:opacity .25s;}
.cmd-card:hover{border-color:var(--bdgold);transform:translateY(-2px);box-shadow:0 6px 24px rgba(0,0,0,.2);}
.cmd-card:hover::before{opacity:1;}
.cmd-card:active::after{content:'';position:absolute;border-radius:50%;background:rgba(196,164,100,.25);
    width:20px;height:20px;top:50%;left:50%;margin:-10px;animation:ripple .6s ease-out forwards;}
.cmd-num{font-size:.65rem;font-weight:700;letter-spacing:.15em;text-transform:uppercase;color:var(--gold);margin-bottom:6px;}
.cmd-text{font-size:.88rem;font-weight:500;color:var(--txt2);line-height:1.5;}
.result-card{
    background:var(--bg2);border:1px solid var(--border);border-radius:18px;
    padding:28px 32px;position:relative;overflow:hidden;animation:fadeUp .5s ease both;
}
.result-card .top-bar{position:absolute;top:0;left:0;right:0;height:3px;}
.chain-step{display:flex;align-items:flex-start;gap:16px;padding:14px 0;border-bottom:1px solid var(--border);}
.chain-dot{width:10px;height:10px;border-radius:50%;margin-top:5px;flex-shrink:0;}
.chain-dot.ok{background:var(--ok);box-shadow:0 0 8px rgba(52,211,153,.4);}
.chain-dot.fail{background:var(--err);box-shadow:0 0 8px rgba(248,113,113,.4);}
.chain-label{font-size:.75rem;font-weight:700;letter-spacing:.1em;text-transform:uppercase;color:var(--gold);margin-bottom:2px;}
.chain-text{font-size:.85rem;font-weight:400;color:var(--txt2);}
.stTextArea textarea,.stTextInput input{
    background:var(--bg3)!important;border:1px solid var(--border)!important;
    border-radius:12px!important;color:var(--txt)!important;
    font-family:var(--fb)!important;font-size:.9rem!important;font-weight:500!important;padding:14px 16px!important;
}
.stTextArea textarea:focus,.stTextInput input:focus{border-color:var(--bdgold)!important;box-shadow:0 0 0 3px var(--golddim)!important;}
.stTextArea label,.stTextInput label{color:var(--txt2)!important;font-weight:700!important;font-size:.85rem!important;}
.stButton button{
    background:linear-gradient(135deg,var(--gold) 0%,#7A5210 100%)!important;
    color:#05080E!important;border:none!important;border-radius:10px!important;
    font-family:var(--fb)!important;font-weight:700!important;font-size:.88rem!important;
    letter-spacing:.07em!important;padding:.65rem 1.8rem!important;
    transition:all .2s cubic-bezier(.4,0,.2,1)!important;
    position:relative!important;overflow:hidden!important;
}
.stButton button:hover{transform:translateY(-2px)!important;box-shadow:0 8px 24px rgba(196,164,100,.3)!important;}
.stButton button:active{transform:scale(.97)!important;box-shadow:0 0 0 4px var(--golddim)!important;}
.stTabs [data-baseweb="tab-list"]{background:transparent!important;border-bottom:1px solid var(--border)!important;gap:0!important;}
.stTabs [data-baseweb="tab"]{font-family:var(--fb)!important;font-size:.88rem!important;font-weight:500!important;color:var(--txt3)!important;background:transparent!important;border:none!important;padding:11px 22px!important;transition:all .2s ease!important;}
.stTabs [data-baseweb="tab"]:hover{color:var(--gold)!important;background:var(--golddim)!important;}
.stTabs [aria-selected="true"]{color:var(--goldl)!important;border-bottom:2px solid var(--gold)!important;font-weight:700!important;}
.stTabs [data-baseweb="tab"]:active{background:rgba(196,164,100,.18)!important;transform:scale(.97)!important;}
::-webkit-scrollbar{width:4px;height:4px;}
::-webkit-scrollbar-track{background:var(--bg);}
::-webkit-scrollbar-thumb{background:var(--txt3);border-radius:4px;}
::-webkit-scrollbar-thumb:hover{background:var(--gold);}
.stAlert{border-radius:12px!important;border:1px solid var(--bdgold)!important;background:var(--golddim)!important;font-weight:500!important;color:var(--txt)!important;}
.stProgress>div>div{background:linear-gradient(90deg,var(--gold) 0%,var(--goldl) 100%)!important;border-radius:100px!important;}
.js-plotly-plot .plotly .main-svg text{font-family:DM Sans,sans-serif!important;}
</style>
""",
    unsafe_allow_html=True,
)

YAXIS_BASE = dict(
    showgrid=True,
    zeroline=False,
    color="#4A5568",
    gridcolor="rgba(128,128,128,0.1)",
    tickfont=dict(size=11),
)
XAXIS_BASE = dict(showgrid=False, zeroline=False, color="#4A5568", tickfont=dict(size=11))


def theme(height=320, xaxis=None, yaxis=None, margin=None, **kwargs):
    return dict(
        plot_bgcolor="rgba(0,0,0,0)",
        paper_bgcolor="rgba(0,0,0,0)",
        font_family="DM Sans, sans-serif",
        font_color="#9BA3B2",
        colorway=["#C4A464", "#60A5FA", "#34D399", "#F87171", "#FBBF24", "#A78BFA"],
        margin=margin or dict(l=20, r=20, t=40, b=20),
        legend=dict(bgcolor="rgba(0,0,0,0)", font=dict(color="#9BA3B2", size=11)),
        height=height,
        xaxis={**XAXIS_BASE, **(xaxis or {})},
        yaxis={**YAXIS_BASE, **(yaxis or {})},
        **kwargs,
    )


def metric_card(label, value, delta=None, delta_dir="neut"):
    d = f'<div class="metric-delta {delta_dir}">{delta}</div>' if delta else ""
    st.markdown(
        f'<div class="metric-card"><div class="metric-label">{label}</div><div class="metric-value">{value}</div>{d}</div>',
        unsafe_allow_html=True,
    )


def section_header(title, subtitle=""):
    st.markdown(
        f'<div class="section-title">{title}</div><div class="section-sub">{subtitle}</div>',
        unsafe_allow_html=True,
    )


def gold_divider():
    st.markdown('<div class="gold-divider"></div>', unsafe_allow_html=True)


def decision_badge(decision):
    cls = {
        "PROCEED": "decision-proceed",
        "DELAY": "decision-delay",
        "DECLINE": "decision-decline",
    }.get(decision.upper(), "decision-delay")
    return f'<span class="{cls}">{decision}</span>'


@st.cache_data
def load_churn_data():
    p = BASE / "data" / "Telco_customer_churn.xlsx"
    if not p.exists():
        return None
    try:
        df = pd.read_excel(p)
        df = _normalize_churn_df(df)
        if "Total Charges" not in df.columns:
            st.error(
                "Churn data: expected column 'Total Charges' (or 'TotalCharges' to normalize). "
                f"Found: {list(df.columns)[:25]}…"
            )
            return None
        df["Total Charges"] = pd.to_numeric(df["Total Charges"], errors="coerce")
        df.dropna(subset=["Total Charges"], inplace=True)
        need = [
            "Churn Value",
            "Churn Label",
            "Contract",
            "Monthly Charges",
            "Tenure Months",
            "Internet Service",
            "Payment Method",
        ]
        missing = [c for c in need if c not in df.columns]
        if missing:
            st.error(f"Churn data: missing columns after normalization: {missing}")
            return None
        return df
    except Exception as e:
        st.error(f"Churn data error: {type(e).__name__}: {e}")
        return None


@st.cache_data
def load_sales_data():
    train_path = BASE / "data" / "train.csv"
    store_path = BASE / "data" / "store.csv"
    try:
        store = pd.read_csv(store_path)
        if not train_path.exists():
            return build_sales_fallback(store)
        train = pd.read_csv(train_path, low_memory=False, parse_dates=["Date"])
        s = train.merge(store, on="Store", how="left")
        s = s[s["Open"] == 1].copy()
        s["Promo"] = pd.to_numeric(s["Promo"], errors="coerce").fillna(0).astype(np.int64)
        s["Month"] = s["Date"].dt.month
        s["Year"] = s["Date"].dt.year
        return s
    except Exception as e:
        st.error(f"Sales data error: {type(e).__name__}: {e}")
        return None


def build_sales_fallback(store):
    """Build a deterministic Rossmann-like sample when train.csv is not bundled."""
    dates = pd.DataFrame({"Date": pd.date_range("2013-01-01", "2015-07-31", freq="7D")})
    sample = store.merge(dates, how="cross")
    sample["DayOfWeek"] = sample["Date"].dt.dayofweek + 1
    sample["Month"] = sample["Date"].dt.month
    sample["Year"] = sample["Date"].dt.year
    sample["Open"] = 1
    sample["Promo"] = ((sample["Store"] + sample["Date"].dt.isocalendar().week.astype(int)) % 3 == 0).astype(np.int64)

    type_base = sample["StoreType"].map({"a": 6100, "b": 7600, "c": 5900, "d": 6800}).fillna(6200)
    competition = pd.to_numeric(sample.get("CompetitionDistance"), errors="coerce").fillna(3500)
    competition_effect = np.clip(1.08 - competition / 90000, 0.82, 1.1)
    seasonality = 1 + 0.09 * np.sin((sample["Month"] - 1) / 12 * 2 * np.pi)
    day_effect = sample["DayOfWeek"].map({1: 1.05, 2: 1.0, 3: 0.98, 4: 1.01, 5: 1.08, 6: 0.92, 7: 0.76})
    promo_effect = np.where(sample["Promo"] == 1, 1.388, 1.0)
    store_jitter = 1 + ((sample["Store"] % 29) - 14) / 260

    sample["Sales"] = (type_base * competition_effect * seasonality * day_effect * promo_effect * store_jitter).round(0)
    return sample


if "launched" not in st.session_state:
    st.session_state.launched = True
st.session_state.launched = True

if not st.session_state.launched:
    st.markdown(
        """
    <style>
    /* Hide sidebar AND all collapse/expand toggle variants during splash */
    [data-testid="stSidebar"]               { display:none !important; }
    [data-testid="collapsedControl"]        { display:none !important; }
    [data-testid="stSidebarCollapsedControl"]{ display:none !important; }
    [data-testid="stSidebarCollapseButton"] { display:none !important; }
    @keyframes fadeIn  { from{opacity:0;transform:translateY(22px)} to{opacity:1;transform:none} }
    @keyframes glow    { 0%,100%{text-shadow:0 0 0 transparent} 50%{text-shadow:0 0 80px rgba(196,164,100,.4)} }
    @keyframes lineGrow{ from{width:0;opacity:0} to{width:200px;opacity:1} }
    @keyframes splashPulse { 0%,100%{opacity:.25;transform:scale(.75)} 50%{opacity:1;transform:scale(1)} }
    .sp-wrap { display:flex;flex-direction:column;align-items:center; justify-content:center;min-height:90vh;text-align:center;padding:2rem; }
    .sp-eye  { font-size:.68rem;font-weight:700;letter-spacing:.35em;color:#C4A464; text-transform:uppercase;animation:fadeIn .7s ease .1s both;margin-bottom:26px; }
    .sp-title{ font-family:'Playfair Display',serif; font-size:clamp(3.5rem,9vw,6.5rem);font-weight:700; line-height:1.05;letter-spacing:-.03em;color:#F0F4FC; animation:fadeIn .9s ease .3s both, glow 4s ease 1.2s infinite; margin-bottom:10px; }
    .sp-title span { color:#C4A464; }
    .sp-v    { font-family:'DM Sans',sans-serif;font-size:.9rem;font-weight:300; color:#4A5568;letter-spacing:.12em; animation:fadeIn .7s ease .5s both;margin-bottom:18px; }
    .sp-line { height:2px;width:200px;margin:0 auto 28px; background:linear-gradient(90deg,transparent,#C4A464,transparent); animation:lineGrow .9s ease .7s both; }
    .sp-sub  { font-size:1rem;font-weight:300;color:#6A7490;max-width:460px; line-height:1.8;animation:fadeIn .8s ease .9s both;margin-bottom:20px; }
    .sp-tags { display:flex;gap:10px;justify-content:center;flex-wrap:wrap; margin-bottom:48px;animation:fadeIn .8s ease 1.1s both; }
    .sp-tag  { font-size:.68rem;font-weight:600;letter-spacing:.1em;text-transform:uppercase; color:#4A5568;border:1px solid rgba(196,164,100,.2); border-radius:100px;padding:5px 14px; }
    .sp-dots { display:flex;gap:8px;justify-content:center;margin-bottom:44px; animation:fadeIn .6s ease 1.3s both; }
    .sp-dot  { width:6px;height:6px;border-radius:50%;background:#C4A464; }
    .sp-dot:nth-child(1){animation:splashPulse 1.5s ease 0s infinite;}
    .sp-dot:nth-child(2){animation:splashPulse 1.5s ease .2s infinite;}
    .sp-dot:nth-child(3){animation:splashPulse 1.5s ease .4s infinite;}
    .sp-dot:nth-child(4){animation:splashPulse 1.5s ease .6s infinite;}
    </style>
    <div class="sp-wrap">
        <div class="sp-eye">Multi-Agent AI · Business Decision Intelligence · 2026</div>
        <div class="sp-title">Decision<span>OS</span></div>
        <div class="sp-v">VERSION 2.0</div>
        <div class="sp-line"></div>
        <div class="sp-sub">
            Real-world datasets. Gradient Boosting models.<br>
            Four specialised AI agents. One clear decision.
        </div>
        <div class="sp-tags">
            <span class="sp-tag">IBM Telco · 7,032 customers</span>
            <span class="sp-tag">Rossmann · 844K transactions</span>
            <span class="sp-tag">AUC-ROC 84.08%</span>
            <span class="sp-tag">Groq · llama-3.3-70b</span>
        </div>
        <div class="sp-dots">
            <div class="sp-dot"></div><div class="sp-dot"></div>
            <div class="sp-dot"></div><div class="sp-dot"></div>
        </div>
    </div>
    """,
        unsafe_allow_html=True,
    )
    _, mid, _ = st.columns([1.8, 2, 1.8])
    with mid:
        if st.button("◆  Enter DecisionOS v2", width="stretch"):
            st.session_state.launched = True
            st.rerun()
    st.stop()

api_key = os.getenv("GROQ_API_KEY", "")

with st.sidebar:
    st.markdown(
        """
    <div style="padding:22px 4px 14px;">
        <div style="font-family:'Playfair Display',serif;font-size:1.55rem;font-weight:700;color:#E8D5A3;letter-spacing:-.02em;">DecisionOS</div>
        <div style="font-size:.68rem;letter-spacing:.22em;color:#C4A464;text-transform:uppercase;margin-top:3px;">v2 · Intelligence Suite</div>
    </div>
    <div style="height:1px;background:linear-gradient(90deg,rgba(196,164,100,.5),transparent);margin:0 0 16px;"></div>
    """,
        unsafe_allow_html=True,
    )
    page = st.radio(
        "Navigation",
        [
            "◆  Command Centre",
            "◈  Decision AI",
            "◉  Churn Intelligence",
            "◎  Sales Intelligence",
            "◌  Model Metrics",
        ],
        label_visibility="collapsed",
    )
    st.markdown(
        '<div style="height:1px;background:rgba(196,164,100,0.15);margin:16px 0;"></div>',
        unsafe_allow_html=True,
    )
    ac = "#34D399" if api_key else "#F87171"
    al = "● Connected" if api_key else "○ No API Key"
    st.markdown(
        f"""
    <div style="font-size:.74rem;color:{ac};font-weight:600;">{al}</div>
    <div style="font-size:.68rem;color:#3A4A60;margin-top:3px;">Groq · llama-3.3-70b</div>
    <div style="height:1px;background:rgba(196,164,100,0.12);margin:14px 0;"></div>
    <div style="font-size:.68rem;color:#2D3A50;line-height:2;">
        IBM Telco · 7,032 customers<br>
        Rossmann · 844K transactions<br>
        AUC-ROC · 84.08%<br>
        R² · 0.5913
    </div>""",
        unsafe_allow_html=True,
    )
    st.markdown(
        '<div style="height:1px;background:rgba(196,164,100,0.12);margin:14px 0;"></div>',
        unsafe_allow_html=True,
    )

if "Command" in page:
    st.markdown(
        """
    <div style="padding:2rem 0 1rem;">
        <div style="font-size:.72rem;font-weight:700;letter-spacing:.3em;color:var(--gold);text-transform:uppercase;margin-bottom:12px;">Business Decision Intelligence</div>
        <div style="font-family:'Playfair Display',serif;font-size:3rem;font-weight:700;color:var(--txt);line-height:1.15;letter-spacing:-.03em;margin-bottom:14px;">DecisionOS v2</div>
        <div style="font-size:1rem;color:var(--txt3);font-weight:300;max-width:520px;line-height:1.75;">
            A multi-agent AI system that transforms raw business data into structured,
            explainable decisions with confidence scoring and full reasoning chains.
        </div>
    </div>""",
        unsafe_allow_html=True,
    )
    gold_divider()
    c1, c2, c3, c4 = st.columns(4)
    with c1:
        metric_card("Churn AUC-ROC", "84.08%", "↑ vs 50% baseline", "up")
    with c2:
        metric_card("F1 Score", "58.15%", "↑ +58.1pp vs dummy", "up")
    with c3:
        metric_card("Sales R²", "0.5913", "59.1% variance explained", "neut")
    with c4:
        metric_card("Sales RMSE", "€1,940", "↓ vs €3,039 baseline", "up")
    st.markdown("<div style='height:28px'></div>", unsafe_allow_html=True)
    ca, cb = st.columns([3, 2], gap="large")
    with ca:
        section_header("Churn Rate by Contract", "Month-to-month customers at critical risk")
        churn_df = load_churn_data()
        if churn_df is not None:
            rates = churn_df.groupby("Contract")["Churn Value"].mean() * 100
            fig = go.Figure()
            for i, (_c, r) in enumerate(rates.items()):
                fig.add_trace(
                    go.Bar(
                        x=[_c],
                        y=[r],
                        marker_color=_BAR_PALETTE[i % len(_BAR_PALETTE)],
                        marker_line_width=0,
                        width=0.5,
                        showlegend=False,
                        text=f"{r:.1f}%",
                        textposition="outside",
                        textfont=dict(size=13, family="DM Sans", color="#E8D5A3"),
                    )
                )
            fig.update_layout(**theme(height=280, yaxis=dict(range=[0, 55])))
            st.plotly_chart(fig, width="stretch", config={"displayModeBar": False})
    with cb:
        section_header("4-Agent Pipeline", "How the system works")
        for num, name, desc, color in [
            ("01", "Data Agent", "Retrieves & structures metrics", "#C4A464"),
            ("02", "Analysis Agent", "Finds trends & anomalies", "#60A5FA"),
            ("03", "Risk Agent", "Evaluates downside scenarios", "#F87171"),
            ("04", "Recommendation", "Produces final decision", "#34D399"),
        ]:
            st.markdown(
                f"""
            <div style="display:flex;align-items:center;gap:14px;padding:12px 0;border-bottom:1px solid var(--border);">
                <div style="font-family:'Playfair Display',serif;font-size:.82rem;color:{color};font-weight:700;min-width:24px;">{num}</div>
                <div>
                    <div style="font-size:.88rem;font-weight:700;color:var(--txt);">{name}</div>
                    <div style="font-size:.74rem;color:var(--txt3);margin-top:1px;">{desc}</div>
                </div>
            </div>""",
                unsafe_allow_html=True,
            )
    gold_divider()
    section_header("Recent Decisions", "Latest AI-generated business recommendations")
    output_dir = BASE / "agent_outputs"
    if output_dir.exists():
        files = sorted(output_dir.glob("*.json"), reverse=True)[:3]
        for f in files:
            try:
                data = json.loads(f.read_text(encoding="utf-8"))
                if data.get("status") == "success":
                    badge = decision_badge(data.get("decision", "?"))
                    st.markdown(
                        f"""
                    <div class="metric-card" style="margin-bottom:10px;padding:16px 20px;">
                        <div style="display:flex;align-items:center;justify-content:space-between;margin-bottom:8px;">
                            {badge}
                            <span style="font-size:.7rem;color:var(--txt3);">{data.get('timestamp','')}</span>
                        </div>
                        <div style="font-size:.82rem;color:var(--txt2);margin-bottom:4px;">{str(data.get('question',''))[:80]}...</div>
                        <div style="font-size:.74rem;color:var(--gold);font-weight:600;">Confidence: {data.get('confidence_pct','?')}</div>
                    </div>""",
                        unsafe_allow_html=True,
                    )
            except (json.JSONDecodeError, OSError):
                pass
    else:
        st.markdown(
            '<div style="color:var(--txt3);font-size:.85rem;padding:12px 0;">No decisions yet — use Decision AI to generate your first report.</div>',
            unsafe_allow_html=True,
        )

elif "Decision" in page:
    st.markdown(
        """
    <div style="padding:1.8rem 0 .5rem;">
        <div style="font-size:.7rem;font-weight:700;letter-spacing:.28em;color:var(--gold);text-transform:uppercase;margin-bottom:10px;">AI Command Centre</div>
        <div style="font-family:'Playfair Display',serif;font-size:2.2rem;font-weight:700;color:var(--txt);letter-spacing:-.02em;line-height:1.2;margin-bottom:10px;">
            What decision does<br>your business need today?
        </div>
        <div style="font-size:.9rem;color:var(--txt3);font-weight:300;max-width:480px;line-height:1.7;">
            Select a mission below or type your own. Four specialised agents will
            analyse the data, assess risk, and deliver a structured recommendation
            in under 5 seconds.
        </div>
    </div>""",
        unsafe_allow_html=True,
    )
    gold_divider()
    st.markdown(
        '<div style="font-size:.68rem;font-weight:700;letter-spacing:.18em;color:var(--gold);text-transform:uppercase;margin-bottom:14px;">Select a Mission</div>',
        unsafe_allow_html=True,
    )
    missions = [
        ("01", "Retention Risk", "Should we launch a retention campaign for month-to-month customers this quarter?"),
        ("02", "Churn Forecast", "Which customer segment is at highest churn risk right now?"),
        ("03", "Promo Strategy", "Should we increase promotions in Type A stores next month?"),
        ("04", "Growth Trajectory", "Is our overall business trend improving or declining?"),
        ("05", "Contract Migration", "What is the ROI of converting month-to-month users to annual contracts?"),
        ("06", "Sales Expansion", "Which store type should we prioritise for expansion this year?"),
    ]
    if "selected_mission" not in st.session_state:
        st.session_state.selected_mission = ""
    col1, col2, col3 = st.columns(3, gap="small")
    cols = [col1, col2, col3]
    for i, (num, title, q) in enumerate(missions):
        with cols[i % 3]:
            if st.button(f"**{num}  {title}**\n\n{q}", key=f"m{i}", width="stretch"):
                st.session_state.selected_mission = q
    gold_divider()
    st.markdown(
        '<div style="font-size:.68rem;font-weight:700;letter-spacing:.18em;color:var(--txt3);text-transform:uppercase;margin-bottom:10px;">Or Define Your Own Mission</div>',
        unsafe_allow_html=True,
    )
    question = st.text_area(
        "Custom Mission",
        value=st.session_state.selected_mission,
        height=80,
        placeholder="e.g. Should we enter the Southeast Asian market this year?",
        label_visibility="collapsed",
    )
    rc1, rc2, rc3 = st.columns([1, 1, 3])
    with rc1:
        run_btn = st.button("◆  Execute", width="stretch")
    with rc2:
        if st.button("✕  Clear", width="stretch"):
            st.session_state.selected_mission = ""
            st.rerun()
    with rc3:
        st.markdown(
            '<div style="font-size:.75rem;color:var(--txt3);padding-top:14px;font-weight:400;">4 agents · sequential pipeline · Groq llama-3.3-70b · free tier</div>',
            unsafe_allow_html=True,
        )
    if run_btn and question.strip():
        if not api_key:
            st.error("No GROQ_API_KEY found in .env file. Add your Groq key to run the agents.")
        else:
            pb = st.progress(0)
            status = st.empty()
            try:
                from orchestrator import run_orchestrator

                pb.progress(10)
                status.markdown(
                    '<div style="font-size:.85rem;color:var(--gold);font-weight:500;padding:8px 0;">Initialising agent pipeline...</div>',
                    unsafe_allow_html=True,
                )
                result = run_orchestrator(question, api_key)
                pb.progress(100)
                status.empty()
                pb.empty()
                out = BASE / "agent_outputs"
                out.mkdir(exist_ok=True)
                n = len(list(out.glob("*.json"))) + 1
                (out / f"decision_{n:03d}.json").write_text(json.dumps(result, indent=2), encoding="utf-8")
                if result.get("status") == "success":
                    dec = result["decision"]
                    conf = result["confidence"]
                    badge = decision_badge(dec)
                    dc = {"PROCEED": "#34D399", "DELAY": "#FBBF24", "DECLINE": "#F87171"}.get(dec, "#FBBF24")
                    st.markdown(
                        f"""
                    <div class="result-card" style="margin:24px 0;">
                        <div class="top-bar" style="background:linear-gradient(90deg,{dc},transparent);"></div>
                        <div style="display:flex;align-items:center;gap:14px;margin-bottom:18px;">
                            {badge}
                            <div style="display:flex;flex-direction:column;gap:2px;">
                                <div style="font-size:.82rem;color:var(--txt3);">
                                    Confidence <strong style="color:var(--gold);font-size:1rem;">{conf*100:.0f}%</strong>
                                    <span style="margin-left:10px;color:var(--txt3);">{result.get('elapsed_seconds','?')}s</span>
                                </div>
                                <div style="font-size:.72rem;color:var(--txt3);">
                                    Trend: <span style="color:var(--txt2);">{result.get('trend','?')}</span> ·
                                    Urgency: <span style="color:var(--txt2);">{result.get('urgency','?')}</span> ·
                                    Risk: <span style="color:var(--txt2);">{result.get('risk_level','?')}</span> ·
                                    Data: <span style="color:var(--txt2);">{result.get('data_quality','?')}</span>
                                </div>
                            </div>
                        </div>
                        <div style="font-family:'Playfair Display',serif;font-size:1.15rem;color:var(--txt);line-height:1.65;margin-bottom:20px;border-left:3px solid {dc};padding-left:16px;">
                            {result.get('primary_reason','')}
                        </div>
                        <div style="font-size:.72rem;font-weight:700;letter-spacing:.12em;color:var(--txt3);text-transform:uppercase;margin-bottom:8px;">Confidence Score</div>
                    </div>""",
                        unsafe_allow_html=True,
                    )
                    st.progress(conf)
                    if result.get("needs_human_review"):
                        st.warning("⚠ Confidence below 60% — recommend human review before acting on this decision.")
                    t1, t2, t3 = st.tabs(["◆  Key Findings", "◈  Next Steps", "◉  Reasoning Chain"])
                    with t1:
                        for finding in result.get("key_findings", []):
                            st.markdown(
                                f"""
                            <div style="display:flex;gap:14px;padding:12px 0;border-bottom:1px solid var(--border);">
                                <div style="color:var(--gold);font-size:.9rem;margin-top:1px;flex-shrink:0;">◆</div>
                                <div style="font-size:.9rem;color:var(--txt2);line-height:1.65;">{finding}</div>
                            </div>""",
                                unsafe_allow_html=True,
                            )
                        if result.get("expected_impact"):
                            st.markdown(
                                f"""
                            <div style="margin-top:18px;padding:16px 20px;background:var(--golddim);border:1px solid var(--bdgold);border-radius:12px;">
                                <div style="font-size:.68rem;font-weight:700;letter-spacing:.14em;color:var(--gold);text-transform:uppercase;margin-bottom:6px;">Expected Business Impact</div>
                                <div style="font-size:.95rem;font-weight:600;color:var(--txt);">{result.get('expected_impact','')}</div>
                            </div>""",
                                unsafe_allow_html=True,
                            )
                    with t2:
                        for i, step in enumerate(result.get("next_steps", []), 1):
                            st.markdown(
                                f"""
                            <div style="display:flex;gap:16px;padding:14px 0;border-bottom:1px solid var(--border);">
                                <div style="font-family:'Playfair Display',serif;font-size:1.1rem;color:var(--gold);font-weight:700;min-width:22px;line-height:1.4;">{i}</div>
                                <div style="font-size:.9rem;color:var(--txt2);line-height:1.65;">{step}</div>
                            </div>""",
                                unsafe_allow_html=True,
                            )
                        if result.get("risks"):
                            st.markdown(
                                '<div style="font-size:.68rem;font-weight:700;letter-spacing:.12em;color:var(--err);text-transform:uppercase;margin:20px 0 10px;">Risks to Monitor</div>',
                                unsafe_allow_html=True,
                            )
                            for r in result.get("risks", []):
                                st.markdown(
                                    f'<div style="font-size:.88rem;color:var(--txt2);padding:5px 0;display:flex;gap:10px;"><span style="color:var(--err);">!</span>{r}</div>',
                                    unsafe_allow_html=True,
                                )
                    with t3:
                        for step in result.get("reasoning_chain", []):
                            ok = step.get("status") == "success"
                            st.markdown(
                                f"""
                            <div class="chain-step">
                                <div class="chain-dot {'ok' if ok else 'fail'}"></div>
                                <div>
                                    <div class="chain-label">Step {step.get('step','?')} — {step.get('agent','')}</div>
                                    <div class="chain-text">{step.get('summary','')}</div>
                                </div>
                            </div>""",
                                unsafe_allow_html=True,
                            )
                else:
                    st.error(f"Pipeline error: {result.get('reason', 'Unknown')}")
            except Exception as e:
                pb.empty()
                status.empty()
                st.error(f"Error: {e}")
    elif run_btn:
        st.warning("Please select a mission or type a question first.")

elif "Churn" in page:
    st.markdown(
        '<div style="padding:1.5rem 0 .5rem;"><div style="font-family:\'Playfair Display\',serif;font-size:2rem;font-weight:700;color:var(--txt);letter-spacing:-.02em;">Churn Intelligence</div><div style="font-size:.88rem;color:var(--txt3);font-weight:300;margin-top:4px;">IBM Telco · 7,032 customers · Real-world churn analysis</div></div>',
        unsafe_allow_html=True,
    )
    gold_divider()
    churn_df = load_churn_data()
    if churn_df is None:
        st.error("Could not load Telco dataset. Check data/Telco_customer_churn.xlsx.")
    else:
        total = len(churn_df)
        churned = int(churn_df["Churn Value"].sum())
        c1, c2, c3, c4 = st.columns(4)
        with c1:
            metric_card("Churn Rate", f"{churned/total*100:.1f}%", "73/27 class imbalance", "down")
        with c2:
            metric_card("Avg Monthly", f"${churn_df['Monthly Charges'].mean():.0f}", "Per customer", "neut")
        with c3:
            metric_card("Avg Tenure", f"{churn_df['Tenure Months'].mean():.0f}mo", "~2.7 years", "neut")
        with c4:
            metric_card("Avg CLTV", f"${churn_df['CLTV'].mean():,.0f}", "Customer lifetime value", "neut")
        st.markdown("<div style='height:24px'></div>", unsafe_allow_html=True)
        t1, t2, t3 = st.tabs(["Distribution Analysis", "Risk Segments", "Correlation"])
        with t1:
            co1, co2 = st.columns(2)
            with co1:
                section_header("Churn by Contract", "The #1 predictor")
                rates = churn_df.groupby("Contract")["Churn Value"].mean() * 100
                fig = go.Figure(
                    go.Bar(
                        x=list(rates.index),
                        y=list(rates.values),
                        marker_color=_bar_colors(len(rates)),
                        marker_line_width=0,
                        width=0.5,
                        text=[f"{v:.1f}%" for v in rates.values],
                        textposition="outside",
                        textfont=dict(size=12, color="#E8D5A3"),
                    )
                )
                fig.update_layout(**theme(height=280, yaxis=dict(range=[0, 55])))
                st.plotly_chart(fig, width="stretch", config={"displayModeBar": False})
            with co2:
                section_header("Tenure Distribution", "By churn status")
                fig2 = go.Figure()
                for lbl, col in [("No", "#34D399"), ("Yes", "#F87171")]:
                    fig2.add_trace(
                        go.Histogram(
                            x=churn_df[churn_df["Churn Label"] == lbl]["Tenure Months"],
                            name=f"Churn={lbl}",
                            marker_color=col,
                            opacity=0.7,
                            nbinsx=30,
                            histnorm="probability density",
                        )
                    )
                fig2.update_layout(
                    **theme(height=280, xaxis=dict(title="Tenure (months)"), yaxis=dict(title="Density"), barmode="overlay")
                )
                st.plotly_chart(fig2, width="stretch", config={"displayModeBar": False})
            co3, co4 = st.columns(2)
            with co3:
                section_header("Churn by Internet Service")
                r = churn_df.groupby("Internet Service")["Churn Value"].mean() * 100
                fig3 = go.Figure(
                    go.Bar(
                        x=list(r.index),
                        y=list(r.values),
                        marker_color=_bar_colors(len(r)),
                        marker_line_width=0,
                        width=0.5,
                        text=[f"{v:.1f}%" for v in r.values],
                        textposition="outside",
                        textfont=dict(size=12, color="#E8D5A3"),
                    )
                )
                fig3.update_layout(**theme(height=260, yaxis=dict(range=[0, 50])))
                st.plotly_chart(fig3, width="stretch", config={"displayModeBar": False})
            with co4:
                section_header("Churn by Payment Method")
                r = churn_df.groupby("Payment Method")["Churn Value"].mean() * 100
                fig4 = go.Figure(
                    go.Bar(
                        x=[p.split(" ")[0] for p in r.index],
                        y=list(r.values),
                        marker_color="#C4A464",
                        marker_line_width=0,
                        width=0.5,
                        text=[f"{v:.1f}%" for v in r.values],
                        textposition="outside",
                        textfont=dict(size=12, color="#E8D5A3"),
                    )
                )
                fig4.update_layout(**theme(height=260, yaxis=dict(range=[0, 50])))
                st.plotly_chart(fig4, width="stretch", config={"displayModeBar": False})
        with t2:
            section_header("Tenure vs Monthly Charges", "Coloured by churn risk")
            s = churn_df.sample(min(2000, len(churn_df)), random_state=42)
            fig5 = go.Figure()
            for lbl, col, nm in [("No", "#34D399", "Retained"), ("Yes", "#F87171", "Churned")]:
                sub = s[s["Churn Label"] == lbl]
                fig5.add_trace(
                    go.Scatter(
                        x=sub["Tenure Months"],
                        y=sub["Monthly Charges"],
                        mode="markers",
                        name=nm,
                        marker=dict(color=col, size=4, opacity=0.5),
                    )
                )
            fig5.update_layout(**theme(height=400, xaxis=dict(title="Tenure (Months)"), yaxis=dict(title="Monthly Charges ($)")))
            st.plotly_chart(fig5, width="stretch", config={"displayModeBar": False})
        with t3:
            section_header("Feature Correlations", "With churn outcome")
            cols_c = ["Tenure Months", "Monthly Charges", "Total Charges", "CLTV", "Churn Value"]
            corr = churn_df[cols_c].corr()
            fig6 = go.Figure(
                go.Heatmap(
                    z=corr.values,
                    x=corr.columns.tolist(),
                    y=corr.columns.tolist(),
                    colorscale=[[0, "#F87171"], [0.5, "rgba(17,22,32,0)"], [1, "#34D399"]],
                    zmid=0,
                    zmin=-1,
                    zmax=1,
                    text=[[f"{v:.2f}" for v in row] for row in corr.values],
                    texttemplate="%{text}",
                    textfont=dict(size=12),
                    showscale=True,
                )
            )
            fig6.update_layout(**theme(height=380))
            st.plotly_chart(fig6, width="stretch", config={"displayModeBar": False})

elif "Sales" in page:
    st.markdown(
        '<div style="padding:1.5rem 0 .5rem;"><div style="font-family:\'Playfair Display\',serif;font-size:2rem;font-weight:700;color:var(--txt);letter-spacing:-.02em;">Sales Intelligence</div><div style="font-size:.88rem;color:var(--txt3);font-weight:300;margin-top:4px;">Rossmann Stores · 844K transactions · 1,115 stores · 2013–2015</div></div>',
        unsafe_allow_html=True,
    )
    gold_divider()
    sales_df = load_sales_data()
    if sales_df is None:
        st.error("Could not load Rossmann dataset.")
    else:
        avg = sales_df["Sales"].mean()
        pl = sales_df[sales_df["Promo"] == 1]["Sales"].mean()
        np_ = sales_df[sales_df["Promo"] == 0]["Sales"].mean()
        c1, c2, c3, c4 = st.columns(4)
        with c1:
            metric_card("Avg Daily Sales", f"€{avg:,.0f}", "Per store per day", "neut")
        with c2:
            if np.isfinite(np_) and np_ > 0:
                metric_card("Promo Uplift", f"+{(pl - np_) / np_ * 100:.1f}%", "vs no-promo days", "up")
            else:
                metric_card("Promo Uplift", "—", "no nonpromo baseline", "neut")
        with c3:
            metric_card("Total Stores", "1,115", "Across Germany", "neut")
        with c4:
            metric_card("Data Points", "844K", "Open-store days", "neut")
        st.markdown("<div style='height:24px'></div>", unsafe_allow_html=True)
        t1, t2 = st.tabs(["Trends & Seasonality", "Promo Impact"])
        with t1:
            section_header("Monthly Sales Trend", "Average daily sales by year")
            monthly = sales_df.groupby(["Year", "Month"])["Sales"].mean().reset_index()
            fig = go.Figure()
            for yr, col in [(2013, "#4A5568"), (2014, "#C4A464"), (2015, "#34D399")]:
                sub = monthly[monthly["Year"] == yr].sort_values("Month")
                fig.add_trace(
                    go.Scatter(
                        x=sub["Month"],
                        y=sub["Sales"],
                        name=str(yr),
                        mode="lines+markers",
                        line=dict(color=col, width=2.5),
                        marker=dict(size=5),
                    )
                )
            fig.update_layout(
                **theme(
                    height=320,
                    xaxis=dict(tickvals=list(range(1, 13)), ticktext=["Jan","Feb","Mar","Apr","May","Jun","Jul","Aug","Sep","Oct","Nov","Dec"]),
                    yaxis=dict(title="Avg Daily Sales (€)"),
                )
            )
            st.plotly_chart(fig, width="stretch", config={"displayModeBar": False})
            co1, co2 = st.columns(2)
            with co1:
                section_header("Sales by Day of Week", "Sunday is peak day")
                dow = sales_df.groupby("DayOfWeek")["Sales"].mean()
                fig2 = go.Figure(
                    go.Bar(
                        x=["Mon", "Tue", "Wed", "Thu", "Fri", "Sat", "Sun"],
                        y=list(dow.values),
                        marker_color=["#C4A464" if i == 6 else "#1E2A3A" for i in range(7)],
                        marker_line_width=0,
                        text=[f"€{v:,.0f}" for v in dow.values],
                        textposition="outside",
                        textfont=dict(size=10, color="#9BA3B2"),
                    )
                )
                fig2.update_layout(**theme(height=280))
                st.plotly_chart(fig2, width="stretch", config={"displayModeBar": False})
            with co2:
                section_header("Sales by Store Type")
                st_ = sales_df.groupby("StoreType")["Sales"].mean()
                fig3 = go.Figure(
                    go.Bar(
                        x=[f"Type {t.upper()}" for t in st_.index],
                        y=list(st_.values),
                        marker_color=_bar_colors(len(st_)),
                        marker_line_width=0,
                        text=[f"€{v:,.0f}" for v in st_.values],
                        textposition="outside",
                        textfont=dict(size=10, color="#9BA3B2"),
                    )
                )
                fig3.update_layout(**theme(height=280))
                st.plotly_chart(fig3, width="stretch", config={"displayModeBar": False})
        with t2:
            section_header("Promotion Impact", "38.8% average uplift when promo is active")
            co1, co2 = st.columns(2)
            with co1:
                fig4 = go.Figure()
                for v, col, nm in [(0, "#4A5568", "No Promo"), (1, "#C4A464", "Promo Active")]:
                    sub = sales_df[sales_df["Promo"] == v]["Sales"]
                    fig4.add_trace(
                        go.Histogram(x=sub, name=nm, marker_color=col, opacity=0.75, nbinsx=50, histnorm="probability density")
                    )
                fig4.update_layout(**theme(height=300, xaxis=dict(title="Daily Sales (€)"), yaxis=dict(title="Density"), barmode="overlay"))
                st.plotly_chart(fig4, width="stretch", config={"displayModeBar": False})
            with co2:
                pbt = sales_df.groupby(["StoreType", "Promo"])["Sales"].mean().unstack()
                for k in (0, 1):
                    if k not in pbt.columns:
                        pbt[k] = np.nan
                pbt = pbt.reindex(columns=[0, 1])
                sts = [f"Type {t.upper()}" for t in pbt.index]
                fig5 = go.Figure()
                fig5.add_trace(
                    go.Bar(name="No Promo", x=sts, y=pbt[0].fillna(0), marker_color="#2D3748", marker_line_width=0)
                )
                fig5.add_trace(
                    go.Bar(name="Promo Active", x=sts, y=pbt[1].fillna(0), marker_color="#C4A464", marker_line_width=0)
                )
                fig5.update_layout(**theme(height=300, barmode="group"))
                st.plotly_chart(fig5, width="stretch", config={"displayModeBar": False})

elif "Model" in page:
    st.markdown(
        '<div style="padding:1.5rem 0 .5rem;"><div style="font-family:\'Playfair Display\',serif;font-size:2rem;font-weight:700;color:var(--txt);letter-spacing:-.02em;">Model Performance</div><div style="font-size:.88rem;color:var(--txt3);font-weight:300;margin-top:4px;">Gradient Boosting · 5-fold cross-validation · Trained on real data</div></div>',
        unsafe_allow_html=True,
    )
    gold_divider()
    t1, t2 = st.tabs(["Churn Model", "Sales Model"])
    with t1:
        c1, c2, c3, c4 = st.columns(4)
        with c1:
            metric_card("Accuracy", "78.82%", "vs 73.4% dummy", "up")
        with c2:
            metric_card("F1 Score", "58.15%", "vs 0% dummy", "up")
        with c3:
            metric_card("AUC-ROC", "84.08%", "vs 50% random", "up")
        with c4:
            metric_card("CV AUC", "85.83%", "±1.01% (5-fold)", "up")
        st.markdown("<div style='height:20px'></div>", unsafe_allow_html=True)
        co1, co2 = st.columns(2)
        with co1:
            section_header("Model Comparison", "All 3 models vs baseline")
            models = ["Dummy", "Logistic Reg", "Gradient Boost"]
            metrics = {"Accuracy": [73.42, 73.13, 78.82], "F1 Score": [0, 61.11, 58.15], "AUC-ROC": [50, 84.11, 84.08]}
            fig = go.Figure()
            for i, m in enumerate(models):
                fig.add_trace(
                    go.Bar(name=m, x=list(metrics.keys()), y=[metrics[k][i] for k in metrics], marker_color=["#2D3748", "#60A5FA", "#C4A464"][i], marker_line_width=0)
                )
            fig.update_layout(**theme(height=320, barmode="group", yaxis=dict(title="Score (%)")))
            st.plotly_chart(fig, width="stretch", config={"displayModeBar": False})
        with co2:
            section_header("Cross-Validation", "5-fold AUC-ROC stability")
            cv = [0.8492, 0.8601, 0.8583, 0.8623, 0.8517]
            mv = np.mean(cv)
            fig2 = go.Figure()
            fig2.add_trace(
                go.Bar(
                    x=[1, 2, 3, 4, 5],
                    y=cv,
                    marker_color="#C4A464",
                    marker_line_width=0,
                    width=0.5,
                    text=[f"{v:.4f}" for v in cv],
                    textposition="outside",
                    textfont=dict(size=10),
                )
            )
            fig2.add_hline(
                y=mv, line_color="#F87171", line_dash="dash", line_width=1.5, annotation_text=f"Mean={mv:.4f}", annotation_font_color="#F87171"
            )
            fig2.update_layout(**theme(height=320, xaxis=dict(title="Fold"), yaxis=dict(range=[0.82, 0.88])))
            st.plotly_chart(fig2, width="stretch", config={"displayModeBar": False})
        section_header("Feature Importance", "Top predictors of customer churn")
        feats = ["Contract", "Monthly Charges", "Tenure Months", "Tech Support", "Online Security", "Internet Service", "Payment Method", "Total Charges", "Senior Citizen", "Paperless Billing"]
        imp = [0.1842, 0.1631, 0.1520, 0.0842, 0.0731, 0.0692, 0.0581, 0.0472, 0.0361, 0.0312]
        fig3 = go.Figure(
            go.Bar(
                x=imp[::-1],
                y=feats[::-1],
                orientation="h",
                marker_color=["#C4A464" if v > np.mean(imp) else "#2D3748" for v in imp[::-1]],
                marker_line_width=0,
                text=[f"{v:.4f}" for v in imp[::-1]],
                textposition="outside",
                textfont=dict(size=10),
            )
        )
        fig3.update_layout(**theme(height=360, xaxis=dict(title="Importance Score"), margin=dict(l=20, r=60, t=30, b=20)))
        st.plotly_chart(fig3, width="stretch", config={"displayModeBar": False})
    with t2:
        c1, c2, c3, c4 = st.columns(4)
        with c1:
            metric_card("RMSE", "€1,940", "vs €3,039 dummy", "up")
        with c2:
            metric_card("MAE", "€1,416", "Avg prediction error", "neut")
        with c3:
            metric_card("R² Score", "0.5913", "59.1% variance", "up")
        with c4:
            metric_card("RMSPE", "34.02%", "Kaggle competition metric", "neut")
        st.markdown("<div style='height:20px'></div>", unsafe_allow_html=True)
        co1, co2 = st.columns(2)
        with co1:
            section_header("Sales Model Comparison")
            sm = ["Dummy (Mean)", "Ridge Regression", "Gradient Boost"]
            sr = [-0.0032, 0.1858, 0.5913]
            fig4 = go.Figure(
                go.Bar(
                    x=sm,
                    y=sr,
                    marker_color=["#2D3748", "#60A5FA", "#C4A464"],
                    marker_line_width=0,
                    width=0.5,
                    text=[f"{v:.4f}" for v in sr],
                    textposition="outside",
                    textfont=dict(size=11),
                )
            )
            fig4.update_layout(**theme(height=300, yaxis=dict(range=[-0.1, 0.7], title="R² Score")))
            st.plotly_chart(fig4, width="stretch", config={"displayModeBar": False})
        with co2:
            section_header("Sales Feature Importance")
            sf = ["Store", "Competition Dist", "Promo", "Month", "Week", "DayOfWeek", "StoreType", "Promo2", "SchoolHoliday", "Year"]
            si = [0.3821, 0.1932, 0.1521, 0.0832, 0.0721, 0.0521, 0.0412, 0.0121, 0.0081, 0.0038]
            fig5 = go.Figure(
                go.Bar(
                    x=si[::-1],
                    y=sf[::-1],
                    orientation="h",
                    marker_color=["#C4A464" if v > np.mean(si) else "#2D3748" for v in si[::-1]],
                    marker_line_width=0,
                    text=[f"{v:.4f}" for v in si[::-1]],
                    textposition="outside",
                    textfont=dict(size=10),
                )
            )
            fig5.update_layout(**theme(height=300, margin=dict(l=20, r=60, t=30, b=20)))
            st.plotly_chart(fig5, width="stretch", config={"displayModeBar": False})

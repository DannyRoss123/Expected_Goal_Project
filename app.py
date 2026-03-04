"""
Goal Predictor — Expected Goals (xG) Model
Built by Daniel Ross

Data:  StatsBomb open data — La Liga 2004-2021
Model: XGBoost + Isotonic calibration
"""

import json
import pickle
import numpy as np
import pandas as pd
import plotly.graph_objects as go
import streamlit as st
from sklearn.neighbors import NearestNeighbors
from sklearn.preprocessing import StandardScaler
from xgboost import XGBClassifier

st.set_page_config(
    page_title="Goal Predictor",
    layout="wide",
    initial_sidebar_state="collapsed",
)

st.markdown("""
<style>
    html, body, .stApp, .main { background-color: #f7f7f7 !important; }
    .block-container { padding-top: 2rem; max-width: 1100px; }
    * { color: #111111; font-family: -apple-system, BlinkMacSystemFont, 'Segoe UI', Roboto, sans-serif; }

    /* Remove ALL default Streamlit widget borders and backgrounds */
    div[data-testid="metric-container"] {
        background: transparent !important;
        border: none !important;
        box-shadow: none !important;
        padding: 0 !important;
    }
    div[data-testid="metric-container"] label {
        color: #999999 !important; font-size: 11px !important;
        font-weight: 600; letter-spacing: 1px; text-transform: uppercase;
    }
    div[data-testid="stMetricValue"] {
        color: #111111 !important; font-size: 28px !important; font-weight: 700 !important;
    }

    /* Selectbox */
    div[data-baseweb="select"] > div {
        background-color: #ffffff !important; border: 1px solid #e0e0e0 !important;
        border-radius: 8px !important; color: #111111 !important;
    }
    div[data-baseweb="select"] span { color: #111111 !important; }
    div[data-baseweb="popover"] { background-color: #ffffff !important; }
    li[role="option"] { background-color: #ffffff !important; color: #111111 !important; }
    li[role="option"]:hover { background-color: #f4f4f4 !important; }

    /* Radio / checkbox */
    .stRadio label, .stCheckbox label, .stSlider label { color: #111111 !important; }

    /* Tabs */
    .stTabs [data-baseweb="tab-list"] { border-bottom: 1px solid #e0e0e0; background: transparent; gap: 8px; }
    .stTabs [data-baseweb="tab"] {
        font-size: 14px; font-weight: 500; color: #999 !important;
        padding: 8px 20px; background: transparent !important; border: none !important;
    }
    .stTabs [aria-selected="true"] {
        color: #111111 !important; border-bottom: 2px solid #111111 !important; font-weight: 600;
    }
    .stTabs [data-baseweb="tab-panel"] { padding-top: 1.5rem; }

    /* Expander */
    details summary { color: #111111 !important; font-weight: 500; }
    .stCaption, small { color: #aaaaaa !important; }

    hr { border: none; border-top: 1px solid #e8e8e8; margin: 2rem 0; }

    /* Section label */
    .label {
        font-size: 10px; font-weight: 700; letter-spacing: 2px;
        text-transform: uppercase; color: #aaaaaa !important; margin-bottom: 4px;
    }
</style>
""", unsafe_allow_html=True)


# ── Model ──────────────────────────────────────────────────────────────────────
@st.cache_resource
def load_model():
    xgb = XGBClassifier()
    xgb.load_model("models/xg_model.json")
    with open("models/calibrator.pkl", "rb") as f:
        calibrator = pickle.load(f)
    with open("models/meta.json") as f:
        meta = json.load(f)
    return xgb, calibrator, meta

try:
    xgb, calibrator, meta = load_model()
except FileNotFoundError:
    st.error("Model not found. Run `python train.py` first.")
    st.stop()


# ── Shot data + KNN (optional) ─────────────────────────────────────────────────
KNN_FEATURES = [
    "x", "y", "is_header", "is_penalty", "is_free_kick",
    "under_pressure", "is_first_time", "one_on_one",
]

@st.cache_data
def load_shots():
    try:
        return pd.read_parquet("models/shots.parquet")
    except FileNotFoundError:
        return None

@st.cache_resource
def build_knn(shots_hash: int):
    shots = load_shots()
    if shots is None:
        return None, None
    X = shots[KNN_FEATURES].values.astype(float)
    scaler = StandardScaler()
    X_sc = scaler.fit_transform(X)
    knn = NearestNeighbors(n_neighbors=5, metric="euclidean")
    knn.fit(X_sc)
    return knn, scaler

shots_df = load_shots()
shots_hash = len(shots_df) if shots_df is not None else 0
knn_model, knn_scaler = build_knn(shots_hash)


# ── Session state ──────────────────────────────────────────────────────────────
if "shot_x" not in st.session_state:
    st.session_state.shot_x = 105.0
    st.session_state.shot_y = 40.0


def compute_xg(x, y, is_header, is_penalty, is_free_kick,
               under_pressure, is_first_time, one_on_one):
    GOAL_X, GOAL_Y, HW = 120.0, 40.0, 3.66
    dist  = np.sqrt((x - GOAL_X) ** 2 + (y - GOAL_Y) ** 2)
    dx    = GOAL_X - x
    angle = abs(
        np.arctan2((GOAL_Y + HW) - y, dx) -
        np.arctan2((GOAL_Y - HW) - y, dx)
    )
    row = pd.DataFrame([{
        "x": x, "y": y, "distance": dist, "angle": angle,
        "is_header": int(is_header), "is_penalty": int(is_penalty),
        "is_free_kick": int(is_free_kick), "under_pressure": int(under_pressure),
        "is_first_time": int(is_first_time), "one_on_one": int(one_on_one),
    }])
    raw = float(xgb.predict_proba(row)[0, 1])
    return float(calibrator.predict([raw])[0]), dist, np.degrees(angle)


def get_neighbors(x, y, is_header, is_penalty, is_free_kick,
                  under_pressure, is_first_time, one_on_one, k=3):
    if shots_df is None or knn_model is None:
        return None
    q = np.array([[x, y, is_header, is_penalty, is_free_kick,
                   under_pressure, is_first_time, one_on_one]], dtype=float)
    q_sc = knn_scaler.transform(q)
    _, idxs = knn_model.kneighbors(q_sc, n_neighbors=k)
    return shots_df.iloc[idxs[0]].reset_index(drop=True)


def build_pitch_fig(shot_x, shot_y, xg, threshold,
                    is_header, is_penalty, is_free_kick,
                    under_pressure, is_first_time, one_on_one):

    PITCH_A = "#1e4620"
    PITCH_B = "#1a3d1c"
    LINE    = "rgba(255,255,255,0.85)"
    LW      = 2

    is_goal   = xg >= threshold
    dot_color = "#27ae60" if is_goal else "#e74c3c"
    verdict   = "GOAL" if is_goal else "NO GOAL"

    # Dense invisible click grid — 1-yard spacing, fully overlapping hit areas
    cxs = np.arange(60, 121, 1.0)
    cys = np.arange(0,  81, 1.0)
    cxx, cyy = np.meshgrid(cxs, cys)

    traces = [
        # Trace 0: invisible click targets
        go.Scatter(
            x=cxx.ravel(), y=cyy.ravel(),
            mode="markers",
            marker=dict(size=26, opacity=0, color="rgba(0,0,0,0)"),
            selected=dict(marker=dict(opacity=0, size=26)),
            unselected=dict(marker=dict(opacity=0, size=26)),
            customdata=np.column_stack([cxx.ravel(), cyy.ravel()]),
            hovertemplate="Click to place shot<extra></extra>",
            showlegend=False, name="__grid__",
        ),
        # Trace 1: shot marker
        go.Scatter(
            x=[shot_x], y=[shot_y],
            mode="markers+text",
            marker=dict(color=dot_color, size=22, line=dict(color="white", width=3)),
            text=[verdict],
            textposition="top center",
            textfont=dict(color="white", size=11, family="Arial Black"),
            hovertemplate=f"<b>xG: {xg:.4f}</b><br>{verdict}<extra></extra>",
            showlegend=False, name="shot",
        ),
    ]

    fig = go.Figure(data=traces)

    # Grass stripes
    stripe_w, x0, i = 7.5, 60, 0
    while x0 < 120:
        fig.add_shape(type="rect", x0=x0, y0=0, x1=min(x0 + stripe_w, 120), y1=80,
                      fillcolor=PITCH_A if i % 2 == 0 else PITCH_B,
                      line_width=0, layer="below")
        x0 += stripe_w; i += 1

    # White pitch markings
    for s in [
        dict(type="rect", x0=60,  y0=0,     x1=120, y1=80,    line=dict(color=LINE, width=LW), fillcolor="rgba(0,0,0,0)"),
        dict(type="rect", x0=102, y0=18,    x1=120, y1=62,    line=dict(color=LINE, width=LW), fillcolor="rgba(0,0,0,0)"),
        dict(type="rect", x0=114, y0=30,    x1=120, y1=50,    line=dict(color=LINE, width=LW), fillcolor="rgba(0,0,0,0)"),
        dict(type="rect", x0=120, y0=36.34, x1=122, y1=43.66, line=dict(color=LINE, width=3),  fillcolor="rgba(255,255,255,0.12)"),
        dict(type="line", x0=60,  y0=0,     x1=60,  y1=80,    line=dict(color=LINE, width=LW)),
    ]:
        fig.add_shape(**s)

    fig.add_trace(go.Scatter(x=[108], y=[40], mode="markers",
                             marker=dict(color=LINE, size=5),
                             hoverinfo="skip", showlegend=False))

    theta = np.linspace(0, 2 * np.pi, 300)
    ax_c, ay_c = 108 + 10.06 * np.cos(theta), 40 + 10.06 * np.sin(theta)
    mask = ax_c < 101.8
    fig.add_trace(go.Scatter(x=np.where(mask, ax_c, None), y=np.where(mask, ay_c, None),
                             mode="lines", line=dict(color=LINE, width=LW),
                             hoverinfo="skip", showlegend=False, connectgaps=False))

    for cx, cy, a0, a1 in [(60, 0, -90, 0), (60, 80, 0, 90)]:
        t = np.linspace(np.radians(a0), np.radians(a1), 30)
        fig.add_trace(go.Scatter(x=cx + 2*np.cos(t), y=cy + 2*np.sin(t),
                                 mode="lines", line=dict(color=LINE, width=LW),
                                 hoverinfo="skip", showlegend=False))

    fig.update_layout(
        xaxis=dict(range=[58, 124], showgrid=False, zeroline=False,
                   showticklabels=False, fixedrange=True),
        yaxis=dict(range=[-2, 82], showgrid=False, zeroline=False,
                   showticklabels=False, fixedrange=True,
                   scaleanchor="x", scaleratio=1),
        plot_bgcolor="#1e4620", paper_bgcolor="#f7f7f7",
        margin=dict(l=0, r=10, t=6, b=6), height=500,
        showlegend=False, dragmode="select", clickmode="event+select",
    )
    return fig


# ── Header ─────────────────────────────────────────────────────────────────────
st.markdown(
    "<h1 style='text-align:center; color:#111; margin:0 0 4px; font-size:34px; font-weight:800;'>"
    "Goal Predictor</h1>"
    "<p style='text-align:center; color:#888; font-size:14px; margin:0 0 1.5rem;'>"
    "Expected Goals (xG) — how likely is any shot to result in a goal?"
    "</p>",
    unsafe_allow_html=True,
)

tab_info, tab_sim = st.tabs(["Overview", "Simulator"])


# ════════════════════════════════════════════════════════════════════════════════
#  OVERVIEW TAB
# ════════════════════════════════════════════════════════════════════════════════
with tab_info:
    st.markdown("<br>", unsafe_allow_html=True)

    # Problem
    st.markdown("<p class='label'>The Problem</p>", unsafe_allow_html=True)
    st.markdown(
        "<h2 style='font-size:24px; font-weight:700; margin:4px 0 10px;'>"
        "Raw goal counts don't tell the full story.</h2>",
        unsafe_allow_html=True,
    )
    st.markdown(
        "<p style='color:#555; line-height:1.8; font-size:15px; max-width:700px;'>"
        "A striker who scores 10 goals from 10 tap-ins is less impressive than one who scores "
        "10 from 30 difficult long-range chances. <strong>Expected Goals (xG)</strong> assigns "
        "each shot a probability based on where it was taken, how it was struck, and the game "
        "situation — giving analysts a precise measure of shot quality beyond raw counts. "
        "It's now standard across Sky Sports, ESPN, and all top club analytics departments."
        "</p>",
        unsafe_allow_html=True,
    )

    st.markdown("<hr>", unsafe_allow_html=True)

    # How it works + features
    c1, c2 = st.columns(2, gap="large")
    with c1:
        st.markdown("<p class='label'>How It Works</p>", unsafe_allow_html=True)
        st.markdown(
            "<h3 style='font-size:17px; font-weight:700; margin:4px 0 14px;'>"
            "End-to-end pipeline</h3>",
            unsafe_allow_html=True,
        )
        for step, text in [
            ("1  Data",
             "16,000+ shot events from 18 La Liga seasons (2004–2021) via StatsBomb's free open data."),
            ("2  Feature Engineering",
             "Raw coordinates → distance to goal and angle subtended by the goal mouth. "
             "These two geometric features capture shot difficulty far better than x/y alone."),
            ("3  XGBoost Model",
             "Binary classifier: goal vs. no goal. Chosen over logistic regression because "
             "angle matters much more at close range — a nonlinear interaction tree models "
             "capture naturally."),
            ("4  Isotonic Calibration",
             "Fitted on a held-out set so xG = 0.15 means a real-world 15% goal rate. "
             "Verified with a calibration curve."),
        ]:
            st.markdown(
                f"<p style='margin:0 0 12px;'>"
                f"<span style='font-weight:700; font-size:12px; color:#aaa; letter-spacing:1px;'>{step}</span>"
                f"<br><span style='color:#555; font-size:14px; line-height:1.7;'>{text}</span></p>",
                unsafe_allow_html=True,
            )

    with c2:
        st.markdown("<p class='label'>Model Features</p>", unsafe_allow_html=True)
        st.markdown(
            "<h3 style='font-size:17px; font-weight:700; margin:4px 0 14px;'>"
            "What the model sees</h3>",
            unsafe_allow_html=True,
        )
        for name, desc in [
            ("Distance to goal", "Euclidean yards to the center of the goal mouth"),
            ("Angle to goal", "Angle subtended by the 7.32-yard goal opening"),
            ("Body part", "Header vs. foot — headers convert at lower rates"),
            ("Shot type", "Open play, free kick, or penalty"),
            ("Under pressure", "Defender within closing distance"),
            ("First time", "Shot struck without a controlling touch"),
            ("One-on-one", "Through on goal, keeper only to beat"),
        ]:
            st.markdown(
                f"<p style='margin:0 0 10px;'>"
                f"<span style='font-weight:600; font-size:14px;'>{name}</span>"
                f"<span style='color:#aaa; font-size:13px;'> — {desc}</span></p>",
                unsafe_allow_html=True,
            )
        st.markdown(
            "<p style='color:#ccc; font-size:12px; margin-top:8px;'>"
            "Goalkeeper position and defender coords are unavailable in the open data "
            "— the single biggest improvement if added.</p>",
            unsafe_allow_html=True,
        )

    st.markdown("<hr>", unsafe_allow_html=True)

    # Metrics
    st.markdown("<p class='label' style='margin-bottom:16px;'>Model Performance</p>",
                unsafe_allow_html=True)
    m1, m2, m3, m4, m5 = st.columns(5)
    m1.metric("Training shots", f"{meta['n_train']:,}")
    m2.metric("Goal rate",      f"{meta['goal_rate']*100:.1f}%")
    m3.metric("ROC-AUC",        f"{meta['auc']:.3f}",
              help="0.5 = random, 1.0 = perfect.")
    m4.metric("Brier score",    f"{meta['brier']:.4f}",
              help="Mean squared error on probabilities.")
    m5.metric("Log loss",       f"{meta['logloss']:.4f}")

    st.markdown("<hr>", unsafe_allow_html=True)

    # Key findings
    st.markdown("<p class='label'>Key Findings</p>", unsafe_allow_html=True)
    st.markdown(
        "<h3 style='font-size:17px; font-weight:700; margin:4px 0 18px;'>"
        "What the model learned</h3>",
        unsafe_allow_html=True,
    )
    f1, f2, f3 = st.columns(3, gap="large")
    for col, title, body in [
        (f1, "Location dominates",
         "Distance and angle are the two strongest predictors. A shot from 5 yards out "
         "directly in front has xG > 0.60. The same shot from 30 yards drops below 0.03."),
        (f2, "Context adds signal",
         "One-on-one situations lift xG by ~0.08 at the same location. "
         "Under pressure costs ~0.04. First-time shots score slightly more often."),
        (f3, "Headers convert less",
         "From identical positions, headers have lower xG than foot shots — reflecting "
         "the difficulty of precise direction versus a controlled strike."),
    ]:
        with col:
            st.markdown(
                f"<p style='font-weight:700; font-size:14px; margin:0 0 6px;'>{title}</p>"
                f"<p style='color:#666; font-size:13px; line-height:1.7;'>{body}</p>",
                unsafe_allow_html=True,
            )

    st.markdown("<hr>", unsafe_allow_html=True)
    with st.expander("Data & attribution"):
        st.markdown("""
**Data:** StatsBomb open data — La Liga 2004–2021, free under the
[StatsBomb open data license](https://github.com/statsbomb/open-data).

**What I built:** Feature engineering pipeline, model architecture, isotonic calibration
design, parallelized data loading with `ThreadPoolExecutor`, and this app.

**Libraries:** `statsbombpy`, `xgboost`, `scikit-learn`, `plotly`, `streamlit`.
        """)


# ════════════════════════════════════════════════════════════════════════════════
#  SIMULATOR TAB
# ════════════════════════════════════════════════════════════════════════════════
with tab_sim:

    col_pitch, col_panel = st.columns([3, 1], gap="large")

    # ── Right panel: settings only ─────────────────────────────────────────
    # Run this block first so widget values are available before we compute
    # xG and render the pitch below.
    with col_panel:
        st.markdown("<p class='label' style='margin-bottom:10px;'>Shot Settings</p>",
                    unsafe_allow_html=True)

        body_part    = st.radio("Body part", ["Foot", "Head"], horizontal=True)
        is_header    = body_part == "Head"
        situation    = st.selectbox("Situation", ["Open Play", "Free Kick", "Penalty"])
        is_penalty   = situation == "Penalty"
        is_free_kick = situation == "Free Kick"

        st.markdown("<div style='height:6px'></div>", unsafe_allow_html=True)
        under_pressure = st.checkbox("Under pressure", value=True)
        is_first_time  = st.checkbox("First time shot")
        one_on_one     = st.checkbox("One-on-one with keeper")

        st.markdown("<div style='height:10px'></div>", unsafe_allow_html=True)
        threshold = st.slider("Goal threshold", 0.05, 0.50, 0.15, 0.01,
                              help="Shots with xG above this are marked as goals")

        st.markdown("<div style='height:10px'></div>", unsafe_allow_html=True)
        st.markdown("<p class='label' style='margin-bottom:6px;'>Shot Position</p>",
                    unsafe_allow_html=True)
        st.caption("Click the pitch or drag these sliders")

        slider_x = st.slider("Yards from goal", 0, 60,
                             int(120 - st.session_state.shot_x), 1)
        slider_y = st.slider("Side (0 = left, 40 = center)", 0, 80,
                             int(st.session_state.shot_y), 1)

        new_x_s = float(120 - slider_x)
        new_y_s = float(slider_y)
        if new_x_s != st.session_state.shot_x or new_y_s != st.session_state.shot_y:
            st.session_state.shot_x = new_x_s
            st.session_state.shot_y = new_y_s

    # ── Compute xG after sliders have updated session_state ────────────────
    xg, dist, angle_deg = compute_xg(
        st.session_state.shot_x, st.session_state.shot_y,
        is_header, is_penalty, is_free_kick,
        under_pressure, is_first_time, one_on_one,
    )
    is_goal = xg >= threshold
    verdict = "GOAL" if is_goal else "NO GOAL"
    v_color = "#27ae60" if is_goal else "#c0392b"
    xg_d    = max(xg, 0.0001)

    # ── Left: pitch ────────────────────────────────────────────────────────
    with col_pitch:
        st.caption("Click anywhere on the pitch to place a shot")

        fig = build_pitch_fig(
            st.session_state.shot_x, st.session_state.shot_y,
            xg, threshold,
            is_header, is_penalty, is_free_kick,
            under_pressure, is_first_time, one_on_one,
        )

        event = st.plotly_chart(
            fig, key="pitch_chart", on_select="rerun", use_container_width=True,
        )

        if event.selection.points:
            pt    = event.selection.points[0]
            raw_x = pt.get("x") or (pt.get("customdata") or [None, None])[0]
            raw_y = pt.get("y") or (pt.get("customdata") or [None, None])[1]
            if raw_x is not None and raw_y is not None:
                nx = float(np.clip(raw_x, 60, 120))
                ny = float(np.clip(raw_y,  0,  80))
                if abs(nx - st.session_state.shot_x) > 0.1 or abs(ny - st.session_state.shot_y) > 0.1:
                    st.session_state.shot_x = nx
                    st.session_state.shot_y = ny
                    st.rerun()

    # ══════════════════════════════════════════════════════════════════════
    #  PREDICTION — full width below the pitch
    #  Use st.columns instead of CSS flexbox (Streamlit strips flex styles)
    # ══════════════════════════════════════════════════════════════════════
    st.markdown("<hr>", unsafe_allow_html=True)

    pr1, pr2, _gap, pr3, pr4 = st.columns([1.4, 1.8, 0.1, 1, 1])

    with pr1:
        st.markdown(
            f"<p style='font-size:10px; font-weight:700; letter-spacing:2px; "
            f"text-transform:uppercase; color:#bbb; margin:0 0 4px;'>Expected Goals</p>"
            f"<p style='font-size:58px; font-weight:800; color:{v_color}; "
            f"line-height:1; margin:0;'>{xg_d:.3f}</p>",
            unsafe_allow_html=True,
        )

    with pr2:
        st.markdown(
            f"<p style='font-size:30px; font-weight:800; color:{v_color}; margin:0 0 4px;'>"
            f"{verdict}</p>"
            f"<p style='font-size:13px; color:#bbb; margin:0;'>"
            f"{xg_d*100:.2f}% chance of scoring</p>",
            unsafe_allow_html=True,
        )

    with pr3:
        st.markdown(
            f"<p style='font-size:10px; font-weight:700; letter-spacing:2px; "
            f"text-transform:uppercase; color:#bbb; margin:0 0 4px;'>Distance</p>"
            f"<p style='font-size:26px; font-weight:700; color:#111; margin:0;'>{dist:.1f} yd</p>",
            unsafe_allow_html=True,
        )

    with pr4:
        st.markdown(
            f"<p style='font-size:10px; font-weight:700; letter-spacing:2px; "
            f"text-transform:uppercase; color:#bbb; margin:0 0 4px;'>Angle</p>"
            f"<p style='font-size:26px; font-weight:700; color:#111; margin:0;'>{angle_deg:.1f}°</p>",
            unsafe_allow_html=True,
        )

    # ══════════════════════════════════════════════════════════════════════
    #  KNN — 3 closest real shots, below prediction
    # ══════════════════════════════════════════════════════════════════════
    st.markdown("<hr>", unsafe_allow_html=True)
    st.markdown("<p class='label' style='margin-bottom:16px;'>3 Closest Real Shots</p>",
                unsafe_allow_html=True)

    if shots_df is None or knn_model is None:
        st.markdown(
            "<p style='color:#bbb; font-size:13px;'>"
            "Run <code>python precompute_neighbors.py</code> once to enable this feature.</p>",
            unsafe_allow_html=True,
        )
    else:
        neighbors = get_neighbors(
            st.session_state.shot_x, st.session_state.shot_y,
            is_header, is_penalty, is_free_kick,
            under_pressure, is_first_time, one_on_one,
            k=3,
        )

        if neighbors is not None and len(neighbors) > 0:
            ncols = st.columns(3, gap="large")
            for col, (_, nb) in zip(ncols, neighbors.iterrows()):
                with col:
                    goal_val  = int(nb.get("goal", 0))
                    gc        = "#27ae60" if goal_val else "#c0392b"
                    outcome_t = "GOAL" if goal_val else "NO GOAL"

                    home   = str(nb.get("home_team", nb.get("home_team_name", "?")))
                    away   = str(nb.get("away_team", nb.get("away_team_name", "?")))
                    season = str(nb.get("season_name", ""))
                    player = str(nb.get("player_name", "Unknown"))
                    body   = str(nb.get("body_part", ""))
                    stype  = str(nb.get("shot_type_label", "Open Play"))
                    d_yd   = float(nb.get("distance", 0))

                    nb_xg, _, _ = compute_xg(
                        float(nb["x"]), float(nb["y"]),
                        int(nb["is_header"]), int(nb["is_penalty"]),
                        int(nb["is_free_kick"]), int(nb["under_pressure"]),
                        int(nb["is_first_time"]), int(nb["one_on_one"]),
                    )
                    nb_xg = max(nb_xg, 0.0001)

                    st.markdown(f"""
                    <div style='border-left:3px solid {gc}; padding:2px 0 8px 16px;'>
                        <div style='font-size:14px; font-weight:700; color:#111; line-height:1.4;'>
                            {home} vs {away}
                        </div>
                        <div style='font-size:11px; color:#bbb; margin:3px 0 10px;'>{season}</div>
                        <div style='font-size:13px; color:#333; font-weight:500;'>{player}</div>
                        <div style='font-size:12px; color:#aaa; margin:3px 0 10px;'>
                            {body} &middot; {stype} &middot; {d_yd:.1f} yd from goal
                        </div>
                        <div style='font-size:24px; font-weight:800; color:{gc};'>{outcome_t}</div>
                        <div style='font-size:11px; color:#ccc; margin-top:3px;'>
                            Model xG: {nb_xg:.3f}
                        </div>
                    </div>
                    """, unsafe_allow_html=True)

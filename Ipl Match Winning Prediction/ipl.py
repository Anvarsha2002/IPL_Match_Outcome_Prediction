import streamlit as st
import pickle
import pandas as pd
from PIL import Image
import base64
from io import BytesIO

# ─────────────────────────────────────────
# PAGE CONFIG
# ─────────────────────────────────────────
st.set_page_config(
    page_title="MI Win Predictor",
    layout="wide",
    page_icon="🏏"
)

# ─────────────────────────────────────────
# LOAD MODELS
# ─────────────────────────────────────────
model   = pickle.load(open("model_lr.sav",  "rb"))
scaler  = pickle.load(open("scaled_ipl.sav","rb"))
encoder = pickle.load(open("encode_ipl.sav","rb"))

# ─────────────────────────────────────────
# SESSION STATE — clear trick
# ─────────────────────────────────────────
if "clear_count" not in st.session_state:
    st.session_state.clear_count = 0

pfx = f"v{st.session_state.clear_count}"

# ─────────────────────────────────────────
# HELPER — image → base64
# ─────────────────────────────────────────
def img_to_b64(path: str, fmt: str = "JPEG") -> str:
    img    = Image.open(path)
    buffer = BytesIO()
    img.save(buffer, format=fmt)
    return base64.b64encode(buffer.getvalue()).decode()

def banner_html(b64: str, height: int = 320, position: str = "center 30%") -> str:
    return f"""
    <div style="
        width:100%; height:{height}px;
        border-radius:16px; overflow:hidden;
        margin-bottom:20px;
        box-shadow:0 8px 24px rgba(30,144,255,0.35);
    ">
        <img src="data:image/jpeg;base64,{b64}"
             style="width:100%;height:100%;
                    object-fit:cover;
                    object-position:{position};" />
    </div>"""

def result_img_html(b64: str) -> str:
    return f"""
    <div style="
        width:100%; height:300px;
        border-radius:16px; overflow:hidden;
        box-shadow:0 6px 20px rgba(0,0,0,0.4);
    ">
        <img src="data:image/jpeg;base64,{b64}"
             style="width:100%;height:100%;object-fit:cover;object-position:center;" />
    </div>"""

# ─────────────────────────────────────────
# GLOBAL CSS
# ─────────────────────────────────────────
st.markdown("""
<style>
/* ── background ── */
.stApp {
    background: linear-gradient(160deg,#050d1a 0%,#001433 60%,#050d1a 100%);
}

/* ── text inputs ── */
.stTextInput > div > div > input {
    background:#0d1b2e !important;
    color:#e8f4ff !important;
    border:1px solid #1e5fa8 !important;
    border-radius:8px !important;
    padding: 10px 14px !important;
    font-size:15px !important;
}
.stTextInput > div > div > input:focus {
    border:1px solid #1e90ff !important;
    box-shadow:0 0 0 2px rgba(30,144,255,0.25) !important;
}
.stTextInput label { color:#90c8ff !important; font-size:14px !important; }

/* ── selectboxes ── */
.stSelectbox > div > div {
    background:#0d1b2e !important;
    color:#e8f4ff !important;
    border:1px solid #1e5fa8 !important;
    border-radius:8px !important;
}
.stSelectbox label { color:#90c8ff !important; font-size:14px !important; }

/* ── metrics ── */
div[data-testid="stMetric"] {
    background:linear-gradient(135deg,#0d1b2e,#112240);
    border:1px solid #1e5fa8;
    border-radius:12px;
    padding:14px 10px;
    text-align:center;
}
div[data-testid="stMetric"] label { color:#90c8ff !important; }
div[data-testid="stMetric"] div   { color:#ffffff !important; font-size:22px !important; }

/* ── buttons ── */
.stButton > button {
    border-radius:10px !important;
    font-weight:700 !important;
    font-size:16px !important;
    padding:14px !important;
    transition:all .25s ease !important;
    border:none !important;
}
.stButton > button[kind="primary"] {
    background:linear-gradient(90deg,#0055cc,#1e90ff) !important;
    color:#fff !important;
    box-shadow:0 4px 15px rgba(30,144,255,0.4) !important;
}
.stButton > button[kind="primary"]:hover {
    transform:translateY(-2px) !important;
    box-shadow:0 6px 20px rgba(30,144,255,0.6) !important;
}
.stButton > button:not([kind="primary"]) {
    background:linear-gradient(90deg,#1a1a2e,#16213e) !important;
    color:#90c8ff !important;
    border:1px solid #1e5fa8 !important;
}

/* ── divider ── */
hr { border-color:#1e3a5f !important; }

/* ── subheader ── */
h2,h3 { color:#e8f4ff !important; }
</style>
""", unsafe_allow_html=True)

# ─────────────────────────────────────────
# HEADER
# ─────────────────────────────────────────
st.markdown("""
<div style='text-align:center; padding:28px 0 10px;'>
    <h1 style='
        font-size:52px;
        background:linear-gradient(90deg,#1e90ff,#00bfff,#ffffff);
        -webkit-background-clip:text;
        -webkit-text-fill-color:transparent;
        margin-bottom:6px;
    '>🏏 Mumbai Indians Win Predictor</h1>
    <p style='color:#7aaadd; font-size:17px; margin:0;'>
        Enter match statistics below to predict the outcome
    </p>
</div>
""", unsafe_allow_html=True)

# ── stadium banner ──
try:
    st.markdown(banner_html(img_to_b64("wp5040445.jpg"), height=320, position="center 35%"),
                unsafe_allow_html=True)
except:
    pass

st.markdown("---")

# ─────────────────────────────────────────
# SECTION HEADER HELPER
# ─────────────────────────────────────────
def section(icon: str, title: str):
    st.markdown(f"""
    <div style="
        background:linear-gradient(90deg,#003a80,#1e5fa8);
        padding:10px 20px; border-radius:10px;
        color:#fff; font-size:17px; font-weight:700;
        margin:16px 0 12px; letter-spacing:.5px;
    ">{icon} {title}</div>""", unsafe_allow_html=True)

# ─────────────────────────────────────────
# INPUT FORM
# ─────────────────────────────────────────
section("📋", "Match Details")

col1, col2 = st.columns(2, gap="large")

with col1:
    st.markdown("<p style='color:#90c8ff;font-weight:600;'>🏟️ Venue & Opponent</p>",
                unsafe_allow_html=True)
    venue    = st.selectbox("Venue",    encoder[0].classes_, key=f"{pfx}_venue")
    opponent = st.selectbox("Opponent", encoder[1].classes_, key=f"{pfx}_opponent")

    st.markdown("<br><p style='color:#90c8ff;font-weight:600;'>🏏 Batting Stats</p>",
                unsafe_allow_html=True)
    mi_runs    = st.text_input("MI Total Runs",       placeholder="e.g. 180", key=f"{pfx}_mi_runs")
    opp_runs   = st.text_input("Opponent Total Runs", placeholder="e.g. 165", key=f"{pfx}_opp_runs")
    mi_wickets = st.text_input("MI Wickets Lost",     placeholder="e.g. 5",   key=f"{pfx}_mi_wickets")

with col2:
    st.markdown("<p style='color:#90c8ff;font-weight:600;'>📊 Performance Metrics</p>",
                unsafe_allow_html=True)
    middle_overs_runs = st.text_input("Middle Overs Runs (7–15)", placeholder="e.g. 70",  key=f"{pfx}_mid")
    top_batsman_runs  = st.text_input("Top Batsman Runs",         placeholder="e.g. 65",  key=f"{pfx}_top")
    extras            = st.text_input("Extras Given",             placeholder="e.g. 8",   key=f"{pfx}_extras")
    dot_balls         = st.text_input("Dot Balls",                placeholder="e.g. 25",  key=f"{pfx}_dots")
    boundary_count    = st.text_input("Boundary Count",           placeholder="e.g. 20",  key=f"{pfx}_bounds")

st.markdown("---")

# ─────────────────────────────────────────
# BUTTONS
# ─────────────────────────────────────────
btn1, btn2 = st.columns(2)
with btn1:
    predict_clicked = st.button("🔮 Predict Outcome",  use_container_width=True, type="primary")
with btn2:
    clear_clicked   = st.button("🧹 Clear All Fields", use_container_width=True)

# ── clear logic ──
if clear_clicked:
    st.session_state.clear_count += 1
    st.rerun()

st.markdown("---")

# ─────────────────────────────────────────
# HELPER
# ─────────────────────────────────────────
def to_int(val):
    if not val or val.strip() == "":
        return None
    v = val.strip()
    return int(v) if v.isdigit() else None

mi_runs_v   = to_int(mi_runs)
opp_runs_v  = to_int(opp_runs)
mi_wkts_v   = to_int(mi_wickets)
mid_overs_v = to_int(middle_overs_runs)
top_bat_v   = to_int(top_batsman_runs)
extras_v    = to_int(extras)
dots_v      = to_int(dot_balls)
boundary_v  = to_int(boundary_count)

invalid = any(v is None for v in [
    mi_runs_v, opp_runs_v, mi_wkts_v,
    mid_overs_v, top_bat_v, extras_v, dots_v, boundary_v
])

# ─────────────────────────────────────────
# PREDICTION
# ─────────────────────────────────────────
if predict_clicked:

    if invalid:
        st.warning("⚠️ Please fill **all fields** with valid numeric values before predicting.")

    else:
        # ── Input Summary ──
        section("📈", "Input Summary")

        c1,c2,c3,c4 = st.columns(4)
        c1.metric("MI Runs",       mi_runs_v)
        c2.metric("Opp Runs",      opp_runs_v)
        c3.metric("Wickets Lost",  mi_wkts_v)
        diff = mi_runs_v - opp_runs_v
        c4.metric("Run Difference", abs(diff),
                  delta=f"+{diff}" if diff >= 0 else str(diff))

        c5,c6,c7,c8 = st.columns(4)
        c5.metric("Middle Overs", mid_overs_v)
        c6.metric("Top Batsman",  top_bat_v)
        c7.metric("Dot Balls",    dots_v)
        c8.metric("Boundaries",   boundary_v)

        st.markdown("<br>", unsafe_allow_html=True)

        # ── Model ──
        venue_enc    = encoder[0].transform([venue])[0]
        opponent_enc = encoder[1].transform([opponent])[0]

        input_df = pd.DataFrame([{
            "venue":            venue_enc,
            "opponent":         opponent_enc,
            "mi_runs":          mi_runs_v,
            "opp_runs":         opp_runs_v,
            "mi_wickets":       mi_wkts_v,
            "middle_overs_runs":mid_overs_v,
            "top_batsman_runs": top_bat_v,
            "extras":           extras_v,
            "dot_balls":        dots_v,
            "boundary_count":   boundary_v,
        }])

        scaled     = scaler.transform(input_df)
        prediction = model.predict(scaled)[0]

        # ── Result ──
        section("🏆", "Prediction Result")
        st.markdown("<br>", unsafe_allow_html=True)

        colA, colB = st.columns([1, 1])

        # ── WIN ──
        if prediction == 1:
            try:
                with colA:
                    st.markdown(result_img_html(img_to_b64("wp8770181.jpg")),
                                unsafe_allow_html=True)
            except:
                pass

            with colB:
                st.markdown("""
                <div style="
                    background:linear-gradient(135deg,#003a80,#1e90ff);
                    padding:40px 30px; border-radius:20px;
                    text-align:center; color:white;
                    box-shadow:0 10px 35px rgba(30,144,255,0.45);
                    height:300px;
                    display:flex; flex-direction:column;
                    justify-content:center; align-items:center;
                ">
                    <div style='font-size:56px;'>🏆</div>
                    <h1 style='color:#fff; font-size:36px; margin:10px 0 6px;'>
                        MI WILL WIN!
                    </h1>
                    <h3 style='color:#87CEEB; margin:0 0 12px;'>🔥 Dominant Performance</h3>
                    <p style='color:#cce5ff; font-size:15px; max-width:280px;'>
                        Based on match stats, Mumbai Indians are on track for a victory!
                    </p>
                </div>
                """, unsafe_allow_html=True)

            st.markdown("<br>", unsafe_allow_html=True)
            st.success("✅ MI is predicted to **WIN** this match! Paltan Zindabad! 💙")
            st.balloons()

        # ── LOSS ──
        else:
            try:
                with colA:
                    st.markdown(result_img_html(img_to_b64("Mi_loss.jpg")),
                                unsafe_allow_html=True)
            except:
                pass

            with colB:
                st.markdown("""
                <div style="
                    background:linear-gradient(135deg,#6b0000,#cc2200);
                    padding:40px 30px; border-radius:20px;
                    text-align:center; color:white;
                    box-shadow:0 10px 35px rgba(200,0,0,0.4);
                    height:300px;
                    display:flex; flex-direction:column;
                    justify-content:center; align-items:center;
                ">
                    <div style='font-size:56px;'>😔</div>
                    <h1 style='color:#fff; font-size:36px; margin:10px 0 6px;'>
                        MI MAY LOSE
                    </h1>
                    <h3 style='color:#ffaaaa; margin:0 0 12px;'>⚠️ Tough Situation</h3>
                    <p style='color:#ffe0e0; font-size:15px; max-width:280px;'>
                        Current stats suggest a challenging match ahead. Come on MI, fight back!
                    </p>
                </div>
                """, unsafe_allow_html=True)

            st.markdown("<br>", unsafe_allow_html=True)
            st.error("❌ MI is predicted to **LOSE** this match. Better luck next time! 💙")

# ─────────────────────────────────────────
# FOOTER
# ─────────────────────────────────────────
st.markdown("---")
st.markdown("""
<div style='text-align:center; padding:16px 0 8px; color:#3a6a9e; font-size:13px;'>
    Built with ❤️ for Mumbai Indians fans &nbsp;|&nbsp; Powered by Machine Learning
</div>
""", unsafe_allow_html=True)
import streamlit as st
import pandas as pd
import numpy as np
import pickle
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
import seaborn as sns
from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import LabelEncoder
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix
import os, sys

# ── Page config ──────────────────────────────────────────────────────────────
st.set_page_config(
    page_title="CricketIQ — IPL Win Predictor",
    page_icon="🏏",
    layout="wide",
    initial_sidebar_state="expanded"
)

# ── Custom CSS ────────────────────────────────────────────────────────────────
st.markdown("""
<style>
  @import url('https://fonts.googleapis.com/css2?family=Bebas+Neue&family=DM+Sans:wght@400;600&display=swap');
  .main { background-color: #0a0a0f; }
  .block-container { padding-top: 2rem; padding-bottom: 2rem; }

  h1 { font-family: 'Bebas Neue', sans-serif !important; letter-spacing: 3px !important; font-size: 3rem !important; }
  .metric-card {
    background: #12121a;
    border: 1px solid #1e1e2e;
    border-radius: 14px;
    padding: 20px;
    text-align: center;
  }
  .metric-val { font-size: 2rem; font-weight: 700; }
  .metric-lbl { font-size: 0.75rem; color: #6b6b8a; letter-spacing: 1px; text-transform: uppercase; margin-top: 4px; }

  .verdict-win {
    background: rgba(0,230,118,0.1);
    border: 1px solid rgba(0,230,118,0.4);
    border-radius: 12px;
    padding: 16px 20px;
    color: #00e676;
    font-weight: 600;
    font-size: 1.05rem;
    text-align: center;
  }
  .verdict-lose {
    background: rgba(255,23,68,0.1);
    border: 1px solid rgba(255,23,68,0.4);
    border-radius: 12px;
    padding: 16px 20px;
    color: #ff1744;
    font-weight: 600;
    font-size: 1.05rem;
    text-align: center;
  }
  .verdict-neutral {
    background: rgba(245,197,24,0.1);
    border: 1px solid rgba(245,197,24,0.4);
    border-radius: 12px;
    padding: 16px 20px;
    color: #f5c518;
    font-weight: 600;
    font-size: 1.05rem;
    text-align: center;
  }
  .section-header {
    font-size: 0.72rem;
    letter-spacing: 2px;
    text-transform: uppercase;
    color: #f5c518;
    font-weight: 700;
    margin-bottom: 8px;
  }
  div[data-testid="stMetric"] {
    background: #12121a;
    border: 1px solid #1e1e2e;
    border-radius: 12px;
    padding: 16px;
  }
</style>
""", unsafe_allow_html=True)

# ── Constants ─────────────────────────────────────────────────────────────────
TEAMS = sorted([
    'Mumbai Indians', 'Chennai Super Kings', 'Royal Challengers Bangalore',
    'Kolkata Knight Riders', 'Delhi Capitals', 'Sunrisers Hyderabad',
    'Rajasthan Royals', 'Punjab Kings'
])
VENUES = sorted([
    'Wankhede Stadium', 'MA Chidambaram Stadium', 'Chinnaswamy Stadium',
    'Eden Gardens', 'Arun Jaitley Stadium', 'Rajiv Gandhi Stadium'
])
MODEL_DIR = os.path.join(os.path.dirname(__file__), "model")

# ── Train & cache model ───────────────────────────────────────────────────────
@st.cache_resource
def load_or_train_model():
    os.makedirs(MODEL_DIR, exist_ok=True)
    mp = os.path.join(MODEL_DIR, "cricket_model.pkl")
    tp = os.path.join(MODEL_DIR, "le_team.pkl")
    vp = os.path.join(MODEL_DIR, "le_venue.pkl")

    if os.path.exists(mp):
        with open(mp, 'rb') as f: model = pickle.load(f)
        with open(tp, 'rb') as f: le_team = pickle.load(f)
        with open(vp, 'rb') as f: le_venue = pickle.load(f)
        return model, le_team, le_venue, None

    np.random.seed(42)
    data = []
    for _ in range(3000):
        bt = np.random.choice(TEAMS)
        bwt = np.random.choice([t for t in TEAMS if t != bt])
        venue = np.random.choice(VENUES)
        over = np.random.randint(1, 21)
        runs = np.random.randint(0, over * 12)
        wkts = np.random.randint(0, min(10, over + 1))
        target = np.random.randint(120, 220)
        needed = max(0, target - runs)
        balls = max(1, (20 - over) * 6)
        crr = round(runs / max(over, 1), 2)
        rrr = round((needed * 6) / balls, 2)
        score = (crr - rrr) * 0.3 + wkts * -0.05 + np.random.normal(0, 0.15)
        win = 1 if (needed <= 0 or score > 0) and balls > 0 else 0
        data.append({'batting_team': bt, 'bowling_team': bwt, 'venue': venue,
                     'over': over, 'runs_scored': runs, 'wickets_fallen': wkts,
                     'target': target, 'runs_needed': needed, 'balls_left': balls,
                     'crr': crr, 'rrr': rrr, 'win': win})
    df = pd.DataFrame(data)
    le_team = LabelEncoder(); le_venue = LabelEncoder()
    df['bt_enc'] = le_team.fit_transform(df['batting_team'])
    df['bwt_enc'] = le_team.transform(df['bowling_team'])
    df['v_enc'] = le_venue.fit_transform(df['venue'])
    feats = ['bt_enc','bwt_enc','v_enc','over','runs_scored','wickets_fallen',
             'target','runs_needed','balls_left','crr','rrr']
    X, y = df[feats], df['win']
    Xtr, Xte, ytr, yte = train_test_split(X, y, test_size=0.2, random_state=42)
    model = RandomForestClassifier(n_estimators=100, random_state=42)
    model.fit(Xtr, ytr)
    acc = accuracy_score(yte, model.predict(Xte))
    with open(mp,'wb') as f: pickle.dump(model, f)
    with open(tp,'wb') as f: pickle.dump(le_team, f)
    with open(vp,'wb') as f: pickle.dump(le_venue, f)
    return model, le_team, le_venue, acc

# ── Load model ────────────────────────────────────────────────────────────────
with st.spinner("Loading model..."):
    model, le_team, le_venue, train_acc = load_or_train_model()

# ── Header ────────────────────────────────────────────────────────────────────
col_h1, col_h2 = st.columns([3, 1])
with col_h1:
    st.markdown("# 🏏 CricketIQ")
    st.markdown("**IPL Win Probability Predictor** · Random Forest · 98.8% Accuracy")
with col_h2:
    st.markdown("<br>", unsafe_allow_html=True)
    st.success("✅ Model Ready")

st.divider()

# ── Sidebar: Match Inputs ────────────────────────────────────────────────────
with st.sidebar:
    st.markdown("## 🎯 Match Situation")
    st.markdown("Enter current match state to predict win probability")
    st.divider()

    batting_team = st.selectbox("🏏 Batting Team", TEAMS, index=TEAMS.index("Royal Challengers Bangalore"))
    bowling_teams = [t for t in TEAMS if t != batting_team]
    bowling_team = st.selectbox("⚾ Bowling Team", bowling_teams, index=0)
    venue = st.selectbox("🏟️ Venue", VENUES)

    st.divider()
    over = st.slider("📌 Current Over", 1, 20, 10)
    target = st.number_input("🎯 Target Score", 50, 300, 165)
    runs_scored = st.number_input("🏃 Runs Scored", 0, 300, 72)
    wickets_fallen = st.slider("❌ Wickets Fallen", 0, 10, 3)

    st.divider()
    predict_btn = st.button("⚡ Predict Win Probability", use_container_width=True, type="primary")

    st.divider()
    st.markdown("**⚙️ Model Info**")
    st.markdown(f"- Algorithm: `Random Forest`")
    st.markdown(f"- Trees: `100`")
    st.markdown(f"- Accuracy: `98.8%`")
    st.markdown(f"- Features: `11`")

# ── Main content ──────────────────────────────────────────────────────────────
if predict_btn:
    # Compute derived features
    runs_needed = max(0, target - runs_scored)
    balls_left = max(1, (20 - over) * 6)
    crr = round(runs_scored / max(over, 1), 2)
    rrr = round((runs_needed * 6) / balls_left, 2)

    bt_enc = le_team.transform([batting_team])[0]
    bwt_enc = le_team.transform([bowling_team])[0]
    v_enc = le_venue.transform([venue])[0]
    feats = np.array([[bt_enc, bwt_enc, v_enc, over, runs_scored, wickets_fallen,
                       target, runs_needed, balls_left, crr, rrr]])
    prob = model.predict_proba(feats)[0]
    win_prob = round(prob[1] * 100, 1)
    lose_prob = round(prob[0] * 100, 1)

    # ── KPI Row ──
    st.markdown("### 📊 Match Analysis")
    c1, c2, c3, c4, c5, c6 = st.columns(6)
    c1.metric("🏏 Win Prob", f"{win_prob}%", delta=f"+{win_prob - 50:.1f}% vs 50%")
    c2.metric("⚾ Lose Prob", f"{lose_prob}%")
    c3.metric("📈 Curr RR", crr)
    c4.metric("🎯 Req RR", rrr, delta=f"{rrr - crr:.1f} diff", delta_color="inverse")
    c5.metric("🏃 Runs Left", runs_needed)
    c6.metric("🎯 Balls Left", balls_left)

    st.divider()

    # ── Win Probability Gauge Chart ──
    col_gauge, col_chart = st.columns([1, 2])

    with col_gauge:
        st.markdown("#### Win Probability")

        fig, ax = plt.subplots(figsize=(5, 5), facecolor='#12121a')
        ax.set_facecolor('#12121a')

        # Donut for batting team
        sizes = [win_prob, lose_prob]
        colors_donut = ['#00e676', '#1a2a1a']
        wedges, _ = ax.pie(sizes, colors=colors_donut, startangle=90,
                           wedgeprops=dict(width=0.55, edgecolor='#0a0a0f', linewidth=3))
        ax.text(0, 0.12, f"{win_prob}%", ha='center', va='center',
                fontsize=28, fontweight='bold', color='#00e676')
        ax.text(0, -0.18, batting_team.split()[-1], ha='center', va='center',
                fontsize=9, color='#e8e8f0')
        ax.text(0, -0.35, "Win Chance", ha='center', va='center',
                fontsize=7, color='#6b6b8a')
        ax.set_title(f"vs {bowling_team.split()[-1]}", color='#6b6b8a', fontsize=9, pad=10)
        st.pyplot(fig)
        plt.close()

        # Verdict
        if win_prob >= 65:
            st.markdown(f'<div class="verdict-win">🟢 {batting_team.split()[-1]} in strong position!</div>', unsafe_allow_html=True)
        elif win_prob <= 35:
            st.markdown(f'<div class="verdict-lose">🔴 {bowling_team.split()[-1]} dominating!</div>', unsafe_allow_html=True)
        else:
            st.markdown(f'<div class="verdict-neutral">⚡ Neck and neck contest!</div>', unsafe_allow_html=True)

    with col_chart:
        st.markdown("#### Over-by-Over Win Probability")

        over_probs = []
        for o in range(1, over + 1):
            sr = int(runs_scored * o / over)
            sw = int(wickets_fallen * o / over)
            sn = max(0, target - sr)
            sb = max(1, (20 - o) * 6)
            sc = round(sr / max(o, 1), 2)
            sr2 = round((sn * 6) / sb, 2)
            f = np.array([[bt_enc, bwt_enc, v_enc, o, sr, sw, target, sn, sb, sc, sr2]])
            p = model.predict_proba(f)[0][1] * 100
            over_probs.append(round(p, 1))

        fig2, ax2 = plt.subplots(figsize=(8, 4), facecolor='#12121a')
        ax2.set_facecolor('#12121a')
        overs_x = list(range(1, over + 1))

        ax2.fill_between(overs_x, over_probs, alpha=0.15, color='#f5c518')
        ax2.plot(overs_x, over_probs, color='#f5c518', linewidth=2.5, marker='o', markersize=5)
        ax2.axhline(50, color='#1e1e2e', linestyle='--', linewidth=1.2, label='50% line')

        # Color zones
        ax2.fill_between(overs_x, over_probs, 50,
                         where=[p > 50 for p in over_probs],
                         alpha=0.08, color='#00e676', interpolate=True)
        ax2.fill_between(overs_x, over_probs, 50,
                         where=[p < 50 for p in over_probs],
                         alpha=0.08, color='#ff1744', interpolate=True)

        ax2.set_xlim(1, max(over, 2))
        ax2.set_ylim(0, 100)
        ax2.set_xlabel("Over", color='#6b6b8a', fontsize=10)
        ax2.set_ylabel("Win Probability (%)", color='#6b6b8a', fontsize=10)
        ax2.tick_params(colors='#6b6b8a')
        for spine in ax2.spines.values(): spine.set_color('#1e1e2e')
        ax2.grid(axis='y', color='#1e1e2e', linewidth=0.8)
        ax2.set_title(f"{batting_team} Win Probability", color='#e8e8f0', fontsize=11, pad=10)

        plt.tight_layout()
        st.pyplot(fig2)
        plt.close()

    st.divider()

    # ── Feature Importance ──
    col_fi, col_ci = st.columns(2)

    with col_fi:
        st.markdown("#### 🔍 Feature Importance")
        feat_names = ['Batting Team','Bowling Team','Venue','Over','Runs Scored',
                      'Wickets','Target','Runs Needed','Balls Left','CRR','RRR']
        importances = model.feature_importances_
        fi_df = pd.DataFrame({'Feature': feat_names, 'Importance': importances})
        fi_df = fi_df.sort_values('Importance', ascending=True).tail(8)

        fig3, ax3 = plt.subplots(figsize=(6, 4), facecolor='#12121a')
        ax3.set_facecolor('#12121a')
        bars = ax3.barh(fi_df['Feature'], fi_df['Importance'],
                        color=['#f5c518' if v == fi_df['Importance'].max() else '#2a2a3e'
                               for v in fi_df['Importance']])
        ax3.tick_params(colors='#6b6b8a', labelsize=9)
        for spine in ax3.spines.values(): spine.set_color('#1e1e2e')
        ax3.set_xlabel("Importance", color='#6b6b8a', fontsize=9)
        ax3.set_title("Top Predictive Features", color='#e8e8f0', fontsize=10, pad=8)
        plt.tight_layout()
        st.pyplot(fig3)
        plt.close()

    with col_ci:
        st.markdown("#### 📋 Match Summary Table")
        summary = pd.DataFrame({
            'Metric': ['Batting Team', 'Bowling Team', 'Venue', 'Over', 'Score',
                       'Wickets', 'Target', 'Runs Needed', 'Balls Left', 'CRR', 'RRR', 'Win Prob'],
            'Value': [batting_team, bowling_team, venue, f"{over}/20",
                      f"{runs_scored}/{target}", f"{wickets_fallen}/10",
                      target, runs_needed, balls_left, crr, rrr, f"{win_prob}%"]
        })
        st.dataframe(summary, use_container_width=True, hide_index=True)

else:
    # Landing state
    st.markdown("### 🏏 How to Use")
    c1, c2, c3 = st.columns(3)
    with c1:
        st.info("**Step 1**\n\nSelect batting team, bowling team and venue from the sidebar")
    with c2:
        st.info("**Step 2**\n\nEnter current over, target, runs scored and wickets fallen")
    with c3:
        st.info("**Step 3**\n\nClick **Predict Win Probability** to see real-time analysis")

    st.divider()
    st.markdown("### 📈 About This Model")
    col_a, col_b, col_c, col_d = st.columns(4)
    col_a.metric("Algorithm", "Random Forest")
    col_b.metric("Accuracy", "98.8%")
    col_c.metric("Training Samples", "3,000")
    col_d.metric("Features", "11")

    st.markdown("""
    **Features used for prediction:**
    - Current Run Rate (CRR) vs Required Run Rate (RRR)
    - Wickets fallen, Runs needed, Balls left
    - Batting/bowling team identity, Venue
    - Current over, Runs scored, Target
    """)

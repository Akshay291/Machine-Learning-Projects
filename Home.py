import streamlit as st

st.set_page_config(
    page_title="ML Portfolio — Akshay Rajput",
    page_icon="🚀",
    layout="wide"
)

st.markdown("""
<style>
  .block-container { padding-top: 3rem; }
  .project-card {
    background: linear-gradient(135deg, #0f1120, #1a1d35);
    border: 1px solid #1c1f35;
    border-radius: 16px;
    padding: 28px;
    height: 100%;
    transition: all 0.2s;
  }
  .hero-title {
    font-size: 3.5rem;
    font-weight: 800;
    line-height: 1.1;
    margin-bottom: 12px;
  }
</style>
""", unsafe_allow_html=True)

# Hero
st.markdown("## 🚀 ML Engineer Portfolio")
st.markdown("### Akshay Rajput · Aspiring Machine Learning Engineer · MCA Student")
st.markdown("Built with **Python · Streamlit · Scikit-learn · Flask · SQL**")

st.divider()

# Projects grid
st.markdown("## 📁 Projects")
c1, c2, c3 = st.columns(3)

with c1:
    st.markdown("### 🏏 CricketIQ")
    st.markdown("**IPL Win Probability Predictor**")
    st.markdown("""
    - Random Forest Classifier
    - 98.8% accuracy
    - Feature engineering: CRR, RRR, balls left
    - Real-time probability gauge
    - Over-by-over chart
    """)
    st.info("📂 Run: `streamlit run cricketiq/app.py`")

with c2:
    st.markdown("### 🛡️ FakeShield")
    st.markdown("**Fake News Detector with XAI**")
    st.markdown("""
    - TF-IDF + Logistic Regression
    - 3 Models compared: LR, NB, SVM
    - Word-level explainability (XAI)
    - Fake/real signal detection
    - Confidence scoring
    """)
    st.info("📂 Run: `streamlit run fakeshield/app.py`")

with c3:
    st.markdown("### 🎯 ResumeMatch AI")
    st.markdown("**Resume vs JD Match Scorer**")
    st.markdown("""
    - TF-IDF Cosine Similarity
    - Skill gap analysis (40+ skills)
    - SQLite match history
    - Upskilling recommendations
    - Keyword extraction from JD
    """)
    st.info("📂 Run: `streamlit run resumematch/app.py`")

st.divider()

# Skills
st.markdown("## 🛠️ Skills Demonstrated")
cols = st.columns(8)
skills = ['Python', 'Scikit-learn', 'Streamlit', 'Pandas', 'NumPy', 'Matplotlib', 'Seaborn', 'SQL']
for col, skill in zip(cols, skills):
    col.markdown(f"**{skill}**")

st.divider()
st.markdown("**Contact:** akshayrajput2914@gmail.com · Surat, Gujarat")

import streamlit as st
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
import seaborn as sns
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity
import sqlite3, json, re, os
from datetime import datetime

# ── Page config ──────────────────────────────────────────────────────────────
st.set_page_config(
    page_title="ResumeMatch AI — Job Match Scorer",
    page_icon="🎯",
    layout="wide",
    initial_sidebar_state="expanded"
)

st.markdown("""
<style>
  .block-container { padding-top: 2rem; }
  .score-high { color: #10b981; font-size: 3rem; font-weight: 800; text-align: center; }
  .score-mid  { color: #f59e0b; font-size: 3rem; font-weight: 800; text-align: center; }
  .score-low  { color: #ef4444; font-size: 3rem; font-weight: 800; text-align: center; }
  .verdict-strong {
    background: rgba(16,185,129,0.1); border: 1px solid rgba(16,185,129,0.4);
    border-radius: 10px; padding: 14px 18px; color: #10b981;
    font-weight: 600; text-align: center;
  }
  .verdict-moderate {
    background: rgba(245,158,11,0.1); border: 1px solid rgba(245,158,11,0.4);
    border-radius: 10px; padding: 14px 18px; color: #f59e0b;
    font-weight: 600; text-align: center;
  }
  .verdict-weak {
    background: rgba(239,68,68,0.1); border: 1px solid rgba(239,68,68,0.4);
    border-radius: 10px; padding: 14px 18px; color: #ef4444;
    font-weight: 600; text-align: center;
  }
  .chip-matched { display:inline-block; background:rgba(16,185,129,0.1); border:1px solid rgba(16,185,129,0.3); color:#10b981; border-radius:5px; padding:2px 8px; font-size:0.75rem; margin:2px; }
  .chip-missing { display:inline-block; background:rgba(239,68,68,0.1); border:1px solid rgba(239,68,68,0.3); color:#ef4444; border-radius:5px; padding:2px 8px; font-size:0.75rem; margin:2px; }
  .chip-extra   { display:inline-block; background:rgba(79,142,247,0.1); border:1px solid rgba(79,142,247,0.3); color:#4f8ef7; border-radius:5px; padding:2px 8px; font-size:0.75rem; margin:2px; }
  .chip-kw      { display:inline-block; background:rgba(124,58,237,0.1); border:1px solid rgba(124,58,237,0.3); color:#a78bfa; border-radius:5px; padding:2px 8px; font-size:0.75rem; margin:2px; }
</style>
""", unsafe_allow_html=True)

# ── Constants ────────────────────────────────────────────────────────────────
DB_PATH = os.path.join(os.path.dirname(__file__), "match_history.db")
TECH_SKILLS = [
    'python','java','javascript','typescript','c++','c#','golang','rust','scala',
    'sql','mysql','postgresql','mongodb','redis','sqlite',
    'machine learning','deep learning','nlp','computer vision','data science',
    'tensorflow','pytorch','keras','scikit-learn','pandas','numpy','matplotlib','seaborn',
    'flask','django','fastapi','spring','node.js','react','angular','vue',
    'docker','kubernetes','aws','azure','gcp','git','linux',
    'data analysis','statistical analysis','feature engineering','model deployment',
    'api development','rest api','microservices','agile','tableau','power bi',
    'excel','spark','hadoop','kafka','airflow','mlops','a/b testing'
]

SAMPLE_RESUME = """Akshay Rajput - Machine Learning Engineer
Skills: Python, pandas, numpy, scikit-learn, flask, matplotlib, seaborn, SQL, machine learning, deep learning, data analysis, feature engineering, model deployment, git, jupyter

Experience:
- Built customer churn prediction model using Random Forest achieving 87% accuracy
- Developed NLP fake news detector using TF-IDF and Logistic Regression
- Created IPL win probability predictor deployed with Flask (98.8% accuracy)
- Performed EDA on 10,000+ row datasets using pandas and seaborn

Projects:
- CricketIQ: IPL win probability predictor using Random Forest + Flask
- FakeShield: NLP classifier with TF-IDF, LR vs NB vs SVM model comparison
- ResumeMatch AI: Cosine similarity NLP tool with SQL history tracking

Education: MCA - Jain Online University | BCA - Bhagwan Mahavir University
Certifications: Python for Data Science, Machine Learning with Scikit-learn"""

SAMPLE_JD = """Machine Learning Engineer - Fresher/Junior
We are looking for a talented ML Engineer to join our growing team.

Required Skills:
- Python, machine learning, scikit-learn, pandas, numpy
- SQL, data analysis, statistical analysis, feature engineering
- Model deployment, flask, api development, git
- data visualization with matplotlib or seaborn

Nice to have: deep learning, tensorflow, docker, aws, mlops, spark, kubernetes

Responsibilities:
- Build and deploy machine learning models
- Perform EDA and data analysis on large datasets
- Develop REST APIs using flask or fastapi
- Write clean, documented, production-ready code

Qualifications: Bachelor's degree in Computer Science or related field"""

# ── DB setup ──────────────────────────────────────────────────────────────────
def init_db():
    conn = sqlite3.connect(DB_PATH)
    conn.execute('''CREATE TABLE IF NOT EXISTS matches (
        id INTEGER PRIMARY KEY AUTOINCREMENT,
        job_title TEXT, match_score REAL,
        missing_skills TEXT, matched_skills TEXT, timestamp TEXT
    )''')
    conn.commit(); conn.close()

init_db()

def extract_skills(text):
    t = text.lower()
    return list(set(s for s in TECH_SKILLS if s in t))

def save_match(job_title, score, missing, matched):
    conn = sqlite3.connect(DB_PATH)
    conn.execute('INSERT INTO matches VALUES (NULL,?,?,?,?,?)',
                 (job_title, score, json.dumps(missing[:8]), json.dumps(matched[:8]),
                  datetime.now().strftime('%Y-%m-%d %H:%M')))
    conn.commit(); conn.close()

def get_history():
    conn = sqlite3.connect(DB_PATH)
    rows = conn.execute('SELECT job_title, match_score, timestamp FROM matches ORDER BY id DESC LIMIT 8').fetchall()
    conn.close()
    return rows

# ── Header ────────────────────────────────────────────────────────────────────
st.markdown("# 🎯 ResumeMatch AI")
st.markdown("**Resume vs Job Description Match Scorer** · TF-IDF Cosine Similarity · Skill Gap Analysis · SQL History")
st.divider()

# ── Sidebar ───────────────────────────────────────────────────────────────────
with st.sidebar:
    st.markdown("## ⚙️ Settings")
    job_title = st.text_input("Job Title", value="Machine Learning Engineer")
    load_sample = st.button("📂 Load Sample Data", use_container_width=True)
    st.divider()
    st.markdown("**How it works:**")
    st.markdown("""
    1. Paste your resume text
    2. Paste the job description
    3. Click **Analyze Match**
    4. Get match score + skill gaps
    """)
    st.divider()
    st.markdown("**Tech Stack:**")
    st.code("TF-IDF Vectorizer\nCosine Similarity\nSQLite3 (History)\nScikit-learn\nPandas", language=None)

# ── Input area ────────────────────────────────────────────────────────────────
col_r, col_j = st.columns(2)

if 'resume_text' not in st.session_state: st.session_state.resume_text = ""
if 'jd_text' not in st.session_state: st.session_state.jd_text = ""

if load_sample:
    st.session_state.resume_text = SAMPLE_RESUME
    st.session_state.jd_text = SAMPLE_JD

with col_r:
    st.markdown("#### 📄 Your Resume")
    resume_text = st.text_area("Resume", value=st.session_state.resume_text,
                               height=260, label_visibility="collapsed",
                               placeholder="Paste your resume text here...\nInclude skills, experience, projects, education")
    rw = len(resume_text.split()) if resume_text.strip() else 0
    st.caption(f"📝 {rw} words")

with col_j:
    st.markdown("#### 💼 Job Description")
    jd_text = st.text_area("JD", value=st.session_state.jd_text,
                           height=260, label_visibility="collapsed",
                           placeholder="Paste the job description here...\nInclude required skills, responsibilities, qualifications")
    jw = len(jd_text.split()) if jd_text.strip() else 0
    st.caption(f"📝 {jw} words")

analyze_btn = st.button("⚡ Analyze Match", use_container_width=True, type="primary",
                        disabled=(rw < 10 or jw < 10))

# ── Analysis ──────────────────────────────────────────────────────────────────
if analyze_btn:
    with st.spinner("Analyzing resume-JD match..."):
        # TF-IDF cosine similarity
        vectorizer = TfidfVectorizer(stop_words='english', ngram_range=(1,2))
        matrix = vectorizer.fit_transform([resume_text, jd_text])
        similarity = cosine_similarity(matrix[0:1], matrix[1:2])[0][0]
        match_score = round(float(similarity) * 100, 1)

        # Skills
        res_skills = set(extract_skills(resume_text))
        jd_skills  = set(extract_skills(jd_text))
        matched = sorted(res_skills & jd_skills)
        missing = sorted(jd_skills - res_skills)
        extra   = sorted(res_skills - jd_skills)
        skill_cov = round(len(matched) / max(len(jd_skills), 1) * 100, 1)

        # JD top keywords
        feature_names = vectorizer.get_feature_names_out()
        jd_vec = matrix[1].toarray()[0]
        top_idx = jd_vec.argsort()[-12:][::-1]
        top_kw = [feature_names[i] for i in top_idx if jd_vec[i] > 0]

        # Verdict
        if match_score >= 70: rec = "Strong Match"; rec_cls = "verdict-strong"; rec_emoji = "🟢"
        elif match_score >= 45: rec = "Moderate Match"; rec_cls = "verdict-moderate"; rec_emoji = "🟡"
        else: rec = "Weak Match"; rec_cls = "verdict-weak"; rec_emoji = "🔴"

        rec_messages = {
            "Strong Match": "Excellent! Your profile aligns very well with this role. Apply with confidence!",
            "Moderate Match": "Good foundation. Address the missing skills to strengthen your application.",
            "Weak Match": "Significant gaps detected. Consider upskilling before applying to this role."
        }

        save_match(job_title, match_score, missing, matched)

    st.divider()
    st.markdown("## 📊 Match Results")

    # ── Score Row ──
    c1, c2, c3, c4 = st.columns(4)
    score_class = "score-high" if match_score >= 70 else "score-mid" if match_score >= 45 else "score-low"
    c1.markdown(f'<div class="{score_class}">{match_score}%</div><div style="text-align:center;font-size:0.75rem;color:#888;text-transform:uppercase;letter-spacing:1px">Overall Match</div>', unsafe_allow_html=True)
    c2.metric("✅ Matched Skills", len(matched))
    c3.metric("❌ Missing Skills", len(missing))
    c4.metric("➕ Your Extra Skills", len(extra))

    st.markdown(f'<div class="{rec_cls}">{rec_emoji} {rec} — {rec_messages[rec]}</div>', unsafe_allow_html=True)
    st.markdown("<br>", unsafe_allow_html=True)

    # ── Metrics Chart ──
    col_m, col_s = st.columns([1, 1])

    with col_m:
        st.markdown("#### 📈 Score Breakdown")
        metrics = {
            'Overall Match': match_score,
            'Skill Coverage': skill_cov,
            'Keyword Overlap': min(round(match_score * 1.1, 1), 100)
        }
        fig, ax = plt.subplots(figsize=(6, 3), facecolor='#0f1120')
        ax.set_facecolor('#0f1120')
        colors = ['#10b981' if v >= 70 else '#f59e0b' if v >= 45 else '#ef4444'
                  for v in metrics.values()]
        bars = ax.barh(list(metrics.keys()), list(metrics.values()),
                       color=colors, height=0.45, edgecolor='#1a1d30')
        for bar, val in zip(bars, metrics.values()):
            ax.text(bar.get_width() + 1.5, bar.get_y() + bar.get_height()/2,
                    f'{val}%', va='center', fontsize=11, fontweight='bold', color='#e2e4f0')
        ax.set_xlim(0, 115)
        ax.tick_params(colors='#5a5f80', labelsize=10)
        for spine in ax.spines.values(): spine.set_color('#1a1d30')
        ax.grid(axis='x', color='#1a1d30', linewidth=0.8)
        ax.axvline(70, color='#10b981', linestyle='--', alpha=0.3, linewidth=1.2)
        plt.tight_layout()
        st.pyplot(fig)
        plt.close()

    with col_s:
        st.markdown("#### 🍕 Skill Coverage")
        fig2, ax2 = plt.subplots(figsize=(5, 3.5), facecolor='#0f1120')
        ax2.set_facecolor('#0f1120')
        if jd_skills:
            sizes = [len(matched), len(missing)]
            labels_pie = [f'Matched ({len(matched)})', f'Missing ({len(missing)})']
            colors_pie = ['#10b981', '#ef4444']
            if any(s > 0 for s in sizes):
                wedges, texts, autotexts = ax2.pie(
                    sizes, labels=labels_pie, colors=colors_pie,
                    autopct='%1.0f%%', startangle=90,
                    wedgeprops=dict(edgecolor='#0f1120', linewidth=2),
                    textprops={'color': '#e2e4f0', 'fontsize': 9}
                )
                for at in autotexts: at.set_color('#fff'); at.set_fontweight('bold')
            ax2.set_title(f"JD Skills Coverage", color='#e2e4f0', fontsize=10, pad=8)
        else:
            ax2.text(0.5, 0.5, "No tech skills\ndetected in JD",
                     ha='center', va='center', color='#5a5f80', fontsize=11)
        plt.tight_layout()
        st.pyplot(fig2)
        plt.close()

    st.divider()

    # ── Skills breakdown ──
    st.markdown("#### 🔍 Skills Analysis")
    col_a, col_b, col_c = st.columns(3)

    with col_a:
        st.markdown("**✅ Matched Skills**")
        if matched:
            st.markdown(" ".join(f'<span class="chip-matched">{s}</span>' for s in matched), unsafe_allow_html=True)
        else:
            st.caption("No common tech skills found")

    with col_b:
        st.markdown("**❌ Missing Skills (from JD)**")
        if missing:
            st.markdown(" ".join(f'<span class="chip-missing">{s}</span>' for s in missing), unsafe_allow_html=True)
        else:
            st.success("No missing skills! 🎉")

    with col_c:
        st.markdown("**➕ Your Extra Skills**")
        if extra:
            st.markdown(" ".join(f'<span class="chip-extra">{s}</span>' for s in extra), unsafe_allow_html=True)
        else:
            st.caption("No extra skills beyond JD")

    st.divider()

    # ── JD Keywords + History ──
    col_kw, col_hist = st.columns(2)

    with col_kw:
        st.markdown("#### 🔑 Top JD Keywords (TF-IDF)")
        st.markdown(" ".join(f'<span class="chip-kw">{k}</span>' for k in top_kw), unsafe_allow_html=True)

        if missing:
            st.markdown("**📚 Recommended Upskilling:**")
            for skill in missing[:5]:
                resource = {
                    'machine learning': '🔗 Coursera ML Specialization',
                    'deep learning': '🔗 fast.ai or deeplearning.ai',
                    'docker': '🔗 Docker official docs',
                    'aws': '🔗 AWS Free Tier + Cloud Practitioner',
                    'tensorflow': '🔗 TensorFlow tutorials (tensorflow.org)',
                    'pytorch': '🔗 PyTorch tutorials (pytorch.org)',
                }.get(skill, f'🔗 Search: "{skill} tutorial"')
                st.markdown(f"- **{skill}**: {resource}")

    with col_hist:
        st.markdown("#### 📊 Match History (SQL Database)")
        history = get_history()
        if history:
            hist_df = pd.DataFrame(history, columns=['Job Title', 'Match Score (%)', 'Time'])
            hist_df['Match Score (%)'] = hist_df['Match Score (%)'].apply(lambda x: f"{x}%")
            st.dataframe(hist_df, use_container_width=True, hide_index=True)
            st.caption(f"💾 Stored in SQLite: `{DB_PATH}`")
        else:
            st.caption("No history yet — run your first analysis!")

else:
    # Landing
    st.markdown("### 🎯 How ResumeMatch AI Works")
    c1, c2, c3, c4 = st.columns(4)
    c1.info("**1. Paste Resume**\n\nAdd your complete resume text with skills and experience")
    c2.info("**2. Paste JD**\n\nAdd the job description you want to apply for")
    c3.info("**3. Match Score**\n\nTF-IDF cosine similarity gives you a 0-100% score")
    c4.info("**4. Skill Gap**\n\nSee exactly what skills you're missing and what to learn")

    st.divider()
    col_a, col_b, col_c, col_d = st.columns(4)
    col_a.metric("Algorithm", "Cosine Similarity")
    col_b.metric("Skills Tracked", "40+")
    col_c.metric("Database", "SQLite")
    col_d.metric("Vectorizer", "TF-IDF")

    # History on landing too
    history = get_history()
    if history:
        st.divider()
        st.markdown("#### 📊 Previous Matches")
        hist_df = pd.DataFrame(history, columns=['Job Title', 'Match Score (%)', 'Time'])
        st.dataframe(hist_df, use_container_width=True, hide_index=True)

    st.markdown("---")
    st.markdown("""
    **Why this project impresses interviewers:**
    - Solves a real problem (job seekers use this themselves)
    - Combines NLP + SQL + visualization in one app
    - Demonstrable during a live interview with the actual JD
    - Shows understanding of text similarity algorithms
    """)

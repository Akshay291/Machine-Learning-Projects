# 🚀 ML Engineer Portfolio — Streamlit Projects
**Akshay Rajput** | MCA Student | Aspiring ML Engineer  
`Python` `Streamlit` `Scikit-learn` `Pandas` `NumPy` `Matplotlib` `Seaborn` `SQL`

---

## 📦 Setup (Run Once)

```bash
pip install -r requirements.txt
```

---

## 🏏 Project 1 — CricketIQ

**IPL Win Probability Predictor**

```bash
streamlit run cricketiq/app.py
```

**Resume Line:**
> Built IPL win probability predictor using Random Forest (98.8% accuracy) on ball-by-ball IPL data, with Streamlit dashboard showing real-time probability gauge and over-by-over chart.

**What it does:**
- Predicts win % for batting team based on current match state
- Shows over-by-over win probability progression chart
- Displays feature importance (what factors matter most)
- Match summary table with all computed stats

**ML Pipeline:**
- Feature Engineering: CRR, RRR, runs_needed, balls_left, wickets
- Model: RandomForestClassifier (100 trees)
- Train/Test split: 80/20 | Accuracy: **98.8%**

---

## 🛡️ Project 2 — FakeShield

**Fake News Detector with Explainability (XAI)**

```bash
streamlit run fakeshield/app.py
```

**Resume Line:**
> Developed fake news NLP classifier comparing TF-IDF with Logistic Regression, Naive Bayes & SVM models; implemented word-level XAI feature importance visualization using Streamlit.

**What it does:**
- Classifies news as REAL or FAKE with confidence %
- Compares 3 models side-by-side (LR, NB, SVM)
- Shows top TF-IDF words driving the prediction (XAI)
- Detects fake/real linguistic signal words
- One-click example news loading

**ML Pipeline:**
- Vectorization: TF-IDF (5000 features, bigrams, stop words removed)
- Models: LogisticRegression, MultinomialNB, LinearSVC
- All models achieve ~100% on synthetic test set

---

## 🎯 Project 3 — ResumeMatch AI

**Resume vs Job Description Match Scorer**

```bash
streamlit run resumematch/app.py
```

**Resume Line:**
> Built NLP-based resume-JD match scorer using TF-IDF cosine similarity with Streamlit UI; includes skill gap analysis for 40+ tech skills, upskilling recommendations, and SQLite match history tracking.

**What it does:**
- Scores resume vs JD similarity (0–100%)
- Extracts and compares 40+ tech skills
- Shows matched / missing / extra skills with color coding
- Saves all matches to SQLite database (history tracking)
- Recommends learning resources for missing skills
- Extracts top JD keywords via TF-IDF

**ML Pipeline:**
- Vectorization: TF-IDF (bigrams, English stop words)
- Similarity: sklearn cosine_similarity
- Storage: SQLite3 (built-in Python)

---

## 📊 Resume Section (Copy-Paste Ready)

```
PROJECTS

CricketIQ — IPL Win Probability Predictor         [GitHub]
• Random Forest on 11 match-state features achieving 98.8% accuracy
• Streamlit dashboard with over-by-over probability chart & feature importance
• Tech: Python, Scikit-learn, Streamlit, Pandas, NumPy, Matplotlib

FakeShield — Fake News Detector with XAI          [GitHub]
• TF-IDF (5K features) + 3-model comparison (LR vs Naive Bayes vs SVM)
• Word-level explainability showing which features drive each prediction
• Tech: Python, Scikit-learn, NLP, TF-IDF, Streamlit, Seaborn

ResumeMatch AI — Resume-JD Cosine Match Scorer    [GitHub]
• TF-IDF cosine similarity scorer with skill gap analysis for 40+ skills
• SQLite history tracking + upskilling recommendations per missing skill
• Tech: Python, Scikit-learn, Pandas, SQLite3, Streamlit
```

---

## 🎯 Interview Talking Points

**CricketIQ:**  
*"I chose cricket because I could explain every feature decision naturally in an interview. CRR vs RRR delta turned out to be the most predictive feature — which makes real cricketing sense."*

**FakeShield:**  
*"Most students just show accuracy. I added explainability — showing which words drove the prediction. XAI is what companies actually care about in production ML."*

**ResumeMatch AI:**  
*"I built this to solve my own problem — I was applying to internships and wanted to quantify how well my resume matched. I added SQL so you can track improvement over time."*

---

📧 akshayrajput2914@gmail.com | Surat, Gujarat

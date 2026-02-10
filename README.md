# 🧠 Linguistic Burnout Risk Profiler 🚀

This repository contains a **research-inspired, end-to-end NLP system** for estimating **burnout risk from writing style**, rather than keywords or self-reported symptoms.

The project demonstrates how **stylometric NLP, probabilistic risk scoring, and temporal modeling** can be combined into a deployable system with a production-style backend and an interactive dashboard.

---

## 🧠 High-Level Idea

Mental strain and burnout often appear gradually through **changes in writing behavior**, not isolated keywords.

This project demonstrates a complete, interpretable pipeline that:
1. Analyzes **writing style patterns (stylometry)**  
2. Produces a **probabilistic burnout risk score**  
3. Converts probabilities into **clear risk ranges**  
4. Tracks **risk trends over time** instead of reacting to single messages  

The focus is **early risk awareness**, not diagnosis.

---

## 🔄 What This Project Demonstrates

| Aspect | Simple NLP Approaches | This Project |
|------|----------------------|-------------|
| Text Analysis | Keyword-based rules | **Stylometric feature extraction** |
| Output | Binary label | **Continuous probability score (0–1)** |
| Risk Interpretation | Implicit | **Explicit low / moderate / high ranges** |
| Time Awareness | Single message | **EMA + rolling trend modeling** |
| Interface | Script-based | **Interactive Streamlit dashboard** |
| Sharing | Local execution | **Temporary public demo via ngrok** |

---

## 🧩 How the System Works (End-to-End)

### 1️⃣ Stylometric Feature Extraction (Writing Style)

Instead of searching for emotional keywords, the system extracts **structural and linguistic writing features**, including:
- Sentence count and words per sentence
- Lexical diversity (type–token ratio)
- Character and punctuation repetition
- Readability proxy (Flesch-style score)
- First-person and function-word usage
- Punctuation intensity (ellipsis, exclamation, questions)

These features capture **how a person writes**, not **what they explicitly say**.

---

### 2️⃣ Risk Scoring Model (Machine Learning)

A supervised ML pipeline is trained using:
- Stylometric numeric features  
- Optional TF-IDF text representation  
- Logistic Regression with class balancing  

The model outputs a **risk probability between 0 and 1**, representing linguistic similarity to high-distress writing patterns.

---

### 3️⃣ Risk Range Definition (Interpretability Layer)

To make probabilities interpretable, the system defines **fixed risk ranges**:

- **Low Risk:** `0.00 – 0.35`
- **Moderate Risk:** `0.36 – 0.45`
- **High Risk:** `0.46 – 1.00`

These ranges are **explicitly encoded**, ensuring transparent and consistent interpretation.

---

### 4️⃣ Temporal Modeling (Trend-Based Monitoring)

Burnout risk is evaluated **over time**, not per message.

The system applies:
- **Exponential Moving Average (EMA)** to smooth short-term noise
- **Rolling mean trends** to detect sustained elevation
- Simple alert logic triggered by consistent high-risk patterns

This prevents false alarms caused by isolated texts.

---

### 5️⃣ FastAPI Backend (Inference Service)

A production-style FastAPI backend provides:
- `GET /health` — model availability check  
- `POST /score` — risk score and category  

The API cleanly separates **inference logic** from the user interface.

---

## 🖥️ Interactive Streamlit Dashboard

An interactive **Streamlit dashboard** allows users to:
- Submit text samples for analysis
- View **color-coded risk labels** (green / yellow / red)
- Track **risk score timelines**
- Visualize **EMA and rolling mean trends**
- Inspect a **probability histogram**
- Monitor an **alert status indicator**

Streamlit was chosen for **interpretability, rapid iteration, and real-time visualization**.

---

## 🔄 How Streamlit & FastAPI Work Together

Unlike pure Streamlit applications, this project **uses a REST API** for clean separation of concerns.


---

### Application Flow

User Browser
→ ngrok Public URL
→ Streamlit (localhost:8501)
→ FastAPI (localhost:8000)
→ ML Model

---


- **Streamlit** handles UI and visualization  
- **FastAPI** handles feature extraction and inference  
- **ngrok** exposes **only Streamlit**, keeping the API local and stable  

---

## 🌐 Public Demo (Temporary)

The Streamlit app runs locally on port `8501`.  
**ngrok** is used to expose it via a secure, temporary public URL.

🔗 **Live Demo (temporary):**  
👉 https://<your-ngrok-url>.ngrok-free.dev

⚠️ The URL is session-based and will expire when the runtime stops.

---

## 📊 Dataset Used

**Dataset:** Suicide Detection Dataset (`Suicide_Detection.csv`)  
**Source:** Commonly mirrored on Kaggle

### Columns Used
- `text` — user-generated text
- `class` — `suicide` / `non-suicide`

⚠️ **Important Note:**  
This dataset is **not a burnout dataset**.  
It is used to learn **linguistic similarity to high-distress writing**, which serves as a **risk proxy**, not a diagnosis.

---

## 🛠️ Tech Stack

- Python
- Pandas, NumPy
- Scikit-learn
- FastAPI + Uvicorn
- Streamlit
- Matplotlib
- ngrok

---

## 🎯 Who This Project Is For

- NLP / ML engineers building applied systems
- Researchers exploring stylometry and behavioral signals
- Recruiters evaluating end-to-end ML + deployment skills
- Learners interested in ethical mental-health–adjacent ML

---

## ⚠️ Ethical Disclaimer

This system:
- ❌ Does NOT diagnose mental health conditions
- ❌ Does NOT replace professional assessment
- ✅ Provides **early linguistic risk indicators only**

It is designed for **monitoring and awareness**, not clinical decision-making.

---

## 📌 Key Takeaway

> Writing style carries behavioral signals.  
> **Risk becomes meaningful only when it is probabilistic, interpretable, and trend-aware.**

This project demonstrates how stylometric NLP can be responsibly deployed in a real system.
---

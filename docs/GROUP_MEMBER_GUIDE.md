# 🏁 PitWall AI — Group Members' Project & Presentation Guide
## Course: SDT 2143 Artificial Intelligence in Modern Computing
### Mini AI Hackathon | German-Malaysian Institute (GMI) | July 2026

> **Hey team!** 👋 This guide was created so everyone in our group understands exactly how **PitWall AI** works, how it fulfills every requirement in the assignment rubric (100/100 marks), and how to explain it smoothly during our presentation and video demo.

---

## 📌 1. What is PitWall AI in Simple Words?
Imagine you are sitting on the Formula 1 pit wall alongside the team principal. Before the race starts, you need to know:
1. **Who is going to win and who will finish on the podium?** (Solved by our **Machine Learning Model**).
2. **What should our race strategy be?** (e.g. When should we pit? Should we undercut our rivals?) (Solved by our **Google Gemini Generative AI**).
3. **How does the race play out in real-time?** (Visualized by our **Standalone 2D Replay Arena** inspired by `f1-race-replay`).

PitWall AI combines all three into a single, interactive web application built in Python and Streamlit.

---

## 💻 2. How to Install and Run Locally (For Group Mates)

Follow these 4 simple steps to run the project on your laptop:

### Step 1: Open Terminal / PowerShell
Clone or download this repository, then open PowerShell in the project folder:
```powershell
cd pitwall-ai
```

### Step 2: Create and Activate Virtual Environment (Recommended)
```powershell
python -m venv venv
.\venv\Scripts\Activate.ps1
```
*(On macOS/Linux: `source venv/bin/activate`)*

### Step 3: Install Required Libraries
```powershell
pip install -r requirements.txt
```

### Step 4: Run the Streamlit Application
```powershell
streamlit run app.py
```
Your web browser will automatically open at **`http://localhost:8501`**!

---

## 🎯 3. How We Answer Every Assignment Requirement (Rubric Breakdown)

Here is how our project answers every rubric category for the lecturer's evaluation:

### 1. Problem Statement & Theme ("AI for Problem Solving" — 10 Marks)
- **The Problem:** Formula 1 generates hundreds of millions of data points every race weekend. Human analysts cannot easily calculate the complex, non-linear interactions between qualifying grid positions, tire thermal degradation, aerodynamic downforce, and weather volatility.
- **Our Solution:** An end-to-end AI platform combining predictive ML (ranking finish positions) with generative AI (tactical plain-English strategy debriefs).

### 2. Dual-AI Architecture & Integration (15 Marks)
Our project uses **two different branches of Artificial Intelligence** working together:
1. **Tabular Machine Learning (`src/model_engine.py`):**
   - **Algorithms:** Random Forest Classifier (predicts Podium & Win probability) + Gradient Boosting Regressor (predicts continuous finishing position 1–22).
   - **Trained on:** 2,322 genuine Grand Prix race entries from the 2022–2026 seasons (`1,838` train rows `2022–2025` / `484` unseen 2026 test rows across Rounds 1–22).
   - **Features:** Grid starting position, driver rolling form (mean finish of last 5 races), constructor points momentum (last 3 races), circuit downforce index, tyre degradation factor, and rain flag.
2. **Generative AI (`src/ai_strategist.py` + `src/f1_knowledge.py`):**
   - **Tool:** Google Gemini 2.5 Flash (`google-genai`) + Custom F1 RAG Engine.
   - **Role:** Virtual "Chief Race Engineer" grounded in real 2022–2026 CSV/JSON results and technical rules (including 2026 Active Aero & Lusail 27-lap stint caps) with interactive **Team Radio Q&A** and automatic local F1 Specialist fallback.

### 3. Creativity & Standalone 2D Replay (10 Marks)
Instead of showing static tables alone, we built an authentic standalone **2D Track Replay Arena** (`src/telemetry_visualizer.py`):
- **Race Day Simulation:** Simulates all 22 cars across **25 official FIA circuit layouts** smoothed with `SciPy gaussian_filter1d` (`sigma=3.5`), slipstreaming, overtaking maneuvers, shift lights, and a live FIA Timing Tower.
- **Qualifying & Practice Simulation:** Features a flying-lap stopwatch, interactive `Q1/Q2/Q3` or `FP1/FP2/FP3` selector, plus live `Speed`, `Gear`, `RPM`, `Throttle`, `Brake`, and `DRS` indicators backed by real **OpenF1 FP1–FP3** cache data (`22` 2026 rounds, `17` 2025 rounds).

### 4. Justification, Accuracy & Explainability (15 Marks)
In **Tab 4 ("📈 Machine Learning Justification & Validation Metrics")**:
- **Holdout 2026 Test Metrics:** **89.26% Top-3 Podium Accuracy**, **61.29% Podium Precision**, and **±3.51 pos Position MAE** (`±2.09 pos` on Round 22 Qatar GP with **ANT predicted P1 at 68.6%**).
- **2026 Season Real-World Benchmark (22 Rounds):** **50.0% Exact Winner Accuracy (`11/22`)**, **59.1% Podium Spot Hits (`39/66`)**, and **±3.59 pos Mean Season MAE**.
- **Feature Importance:**
  - Starting Grid Position: **50.30%**
  - Driver Rolling Form (Last 5 Races): **26.74%**
  - Constructor Momentum (Last 3 Races): **16.75%**
  - Circuit Downforce Index: **3.12%** | Tyre Degradation Factor: **3.08%**

---

## 🗣️ 4. Cheat-Sheet: Likely Lecturer / Viva Questions & Exact Answers

| Likely Lecturer Question | What You Should Answer |
| :--- | :--- |
| **"What machine learning algorithms did you use?"** | *"We used a dual-head Scikit-Learn ensemble: a balanced Random Forest Classifier (140 trees) for podium/win probabilities and a Gradient Boosting Regressor (120 trees) for continuous finishing order."* |
| **"Why not just use Deep Learning (Neural Networks)?"** | *"Motorsport race results are structured tabular data (`2,322` entries) with threshold interactions. Tree-based ensembles generalize better on medium tabular data without overfitting and output direct feature weights."* |
| **"How did you train the model and prevent data leakage?"** | *"We split chronologically: `1,838` rows from 2022–2025 for training and `484` unseen 2026 rows for testing. Rolling features strictly use `shift(1)` historical lookbacks so the model never peeks at the target race."* |
| **"What role does Generative AI play and how do you avoid hallucinations?"** | *"ML generates numerical probabilities (`68.6%` ANT win chance in Qatar). Google Gemini 2.5 Flash backed by our `src/f1_knowledge.py` RAG packet retrieves verified 2022–2026 CSV/JSON facts to explain strategy cleanly—even offline."* |
| **"How are the 2D circuit coordinates and speeds computed?"** | *"Official GPS transponder polygons across 25 circuits (`data/real_track_coordinates.json`) are normalized to `1000x1000`, smoothed via `SciPy gaussian_filter1d (sigma=3.5)` for realistic corner speeds, and integrated along arc distance on a 60-FPS HTML5 Canvas."* |

---

## 🎬 5. Presentation & Demo Video Walkthrough Script (3–5 Minutes)

When recording our video or presenting the 5 slides:

1. **Minute 0:00 – 0:45 (Slides 1 & 2): Introduction & Problem**
   - Introduce the team (`Muhammad Faiz Adham Bin Mahazamil` & `Nik Muhammad Firas Amzar Bin Narmiazrul`), course (`SDT 2143`), theme (`AI for Problem Solving`), and PitWall AI.
   - Explain why F1 outcomes depend non-linearly on grid position, aerodynamics, tyre degradation, rolling form, and weather.
2. **Minute 0:45 – 1:30 (Slide 3): Architecture**
   - Present `fig_system_architecture.png`: `Jolpi/Ergast` + `OpenF1` + `25 GPS Tracks` -> `Pandas/NumPy/SciPy` -> `RandomForest + GradientBoosting` & `f1_knowledge.py + Gemini 2.5 Flash` -> `Streamlit` UI.
3. **Minute 1:30 – 3:30 (Slide 4 & Live Demo): Working Prototype (`http://localhost:8501`)**
   - **Tab 1 (Race Day & Free Practice):** Select **Round 22: Qatar GP** to show the `100% HIT` winner prediction (**ANT 68.6%**), `±2.09 pos` MAE, and switch to **Free Practice (FP)** to prove real OpenF1 `FP1–FP3` classifications.
   - **Tab 2 (2D Replay Arena):** Launch Lusail 2D Replay showing live 22 cars, Timing Tower, Gear/Speed/RPM/Throttle/Brake gauges, and DRS status.
   - **Tab 3 (Pit-Wall AI Strategist):** Show tactical contingency brief and click `"Mercedes strategy used?"` in Team Radio Q&A.
4. **Minute 3:30 – 4:30 (Slide 5): Empirical Validation & Wrap-up**
   - Switch to **Tab 4**: highlight **89.26% Top-3 Classification Accuracy**, **±3.51 Model Test MAE**, Feature Weights (`50.3%` Grid, `26.7%` Driver Form, `16.8%` Constructor), and the Rounds 1–22 benchmark (**50.0% exact winner accuracy**).
   - Share takeaways (`is_rain` interface fix, RAG grounding, anti-leakage validation) and demo video / GitHub links.

# PitWall AI: 5-Slide Presentation Deck
**Course:** SDT 2143 — Artificial Intelligence in Modern Computing  
**Assessment Task:** Mini AI Hackathon (Presentation & Demo — 15 Marks | CLO 3, PO 4 | Max 5 Slides)  
**Theme:** AI for Problem Solving  
**Academic Period:** July 2026 | **Institution:** German-Malaysian Institute (GMI)  
**Examiner:** AININ SOFIYA HISHAM | **Program / Group:** SWE / 7  

---

### Slide 1: Title & Project Identity
- **Project Title:** PitWall AI — Formula 1 Outcome Predictor, FP1–FP3 Analyzer & 2D Strategy Replay
- **Course & Code:** SDT 2143 Artificial Intelligence in Modern Computing (`Mini AI Hackathon`)
- **Theme:** AI for Problem Solving (`July 2026 | German-Malaysian Institute`)
- **Team Members:**
  1. **MUHAMMAD FAIZ ADHAM BIN MAHAZAMIL**
  2. **NIK MUHAMMAD FIRAS AMZAR BIN NARMIAZRUL**
- **Repository & Video Demo:**
  - GitHub: `https://github.com/faizzadham/pitwall-ai` (`streamlit run app.py` -> `http://localhost:8501`)
  - Demo Video: `https://jumpshare.com/folder/vrZY1pJ2UIaLIsNxoSag`

---

### Slide 2: Problem Statement & Dual-AI Value Proposition
- **Real-World Computing Challenge:** Predicting Formula 1 outcomes before race start involves non-linear coupling across qualifying grid order, circuit aerodynamic downforce (`Monza` low drag vs `Lusail Qatar` `0.80` downforce), tyre thermal cliffs (e.g., Qatar 27-lap max stint rule), mid-season constructor upgrades, and track weather.
- **The Analytical Gap:** Conventional commentary relies on subjective guesswork while raw API timing feeds (`OpenF1` / `Ergast` / `FastF1`) cannot easily be synthesized by analysts into calibrated win probabilities and tactical strategy.
- **Our Value Proposition (Dual-AI Integration):**
  1. **Supervised Tabular ML (`Scikit-Learn`):** Predicts Top-3 Podium probabilities (**89.26% holdout accuracy**) and continuous finishing order across `2,322` race entries (`2022–2026`).
  2. **Retrieval-Augmented Generative AI (`Gemini 2.5 Flash` + `f1_knowledge.py`):** Translates quantitative outputs into Chief Race Engineer tactical briefings and grounded Team Radio Q&A.

---

### Slide 3: System Architecture & AI Justification
![PitWall AI Dual-AI Architecture](screenshots/fig_system_architecture.png)
- **Data Pipeline & Anti-Leakage:** `2,322` Grand Prix records (`2022–2026` through Round 22 Qatar GP), genuine **OpenF1 FP1–FP3** telemetry (`22` 2026 rounds, `17` 2025 rounds), and `25` official GPS circuits; time-series rolling form uses `shift(1)` lookbacks to prevent future leakage.
- **Dual-Head ML Justification:** `RandomForestClassifier` (140 balanced trees) + `GradientBoostingRegressor` (120 trees) resist race-incident outliers better than Deep Neural Networks at `~2,300` rows while yielding transparent feature weights.
- **Curvature Physics & RAG Grounding:** `SciPy gaussian_filter1d` (`sigma=3.5`) smooths track GPS splines for 60-FPS motion, while `src/f1_knowledge.py` injects live CSV/JSON race truth into Gemini 2.5 Flash prompts (with offline specialist fallback).

---

### Slide 4: Live Prototype Showcase (`http://localhost:8501`)
- **Tab 1 — Multi-Session Outcome & OpenF1 FP1–FP3 Benchmark:**
  - Real `FP1 -> FP2 -> FP3` classifications, long-run race stint pace, and speed traps (`data/real_practice_cache.json`).
  - Live Qatar Round 22 proof (`01_qatar_race_prediction.png`): Predicted Winner **ANT (68.6%) — 100% HIT**, `2/3` Podium Overlap, `±2.09 pos` Race MAE.
- **Tab 2 — Standalone 60-FPS 2D Replay Arena:**
  - Full 22-car Race Day battles (`Gear`, `Speed`, `RPM`, shift LEDs, `Throttle/Brake`, `DRS`, FIA Timing Tower) plus Q1–Q3 / FP1–FP3 flying-lap replay across all 25 circuits.
- **Tab 3 — PitWall F1 AI Strategist & Chatbot:**
  - Instant Safety Car/VSC contingency protocols plus interactive Team Radio Q&A grounded in verified race history.

---

### Slide 5: Empirical Validation, Challenges & Learning Outcomes
![PitWall AI 2026 Validation & Feature Weights](screenshots/fig_ml_validation_2026.png)
- **Quantitative Benchmark (`1,838` Train `2022–25` / `484` Unseen `2026` Test):**
  - **Top-3 Classification Accuracy:** **89.26%** (`61.29%` Podium Precision) | **Model Test MAE:** **±3.51 positions**
  - **2026 Season Empirical Performance (22 Rounds):** **50.0% Exact Winner Accuracy (`11/22`)**, **59.1% Podium Spot Hits (`39/66`)**, **±3.59 pos Mean MAE** (`±2.09` at Qatar R22)
  - **Feature Weights:** Starting Grid (**50.30%**), Driver Form (**26.74%**), Constructor Momentum (**16.75%**), Downforce (**3.12%**), Tyre Deg (**3.08%**)
- **Key Engineering Lessons Learned:** Resolved `predict_practice(is_rain=...)` API signature drift, cached OpenF1 sessions for sub-second startup, verified JS Canvas strings via Node.js, and prevented LLM hallucinations with deterministic RAG retrieval.

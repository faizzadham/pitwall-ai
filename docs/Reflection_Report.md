# Reflection Report: PitWall AI
**Course:** SDT 2143 — Artificial Intelligence in Modern Computing  
**Assessment Task:** Mini AI Hackathon (Assignment Component A: Reflection Report — 10 Marks | CLO 2, PO 3)  
**Selected Theme:** AI for Problem Solving  
**Academic Period:** July 2026 | **Institution:** German-Malaysian Institute (GMI)  
**Examiner:** AININ SOFIYA HISHAM | **Program / Group:** SWE / 7  

**Project Team Members:**
1. **MUHAMMAD FAIZ ADHAM BIN MAHAZAMIL**
2. **NIK MUHAMMAD FIRAS AMZAR BIN NARMIAZRUL**

---

## 1. Introduction (Chosen Theme & Prototype Name)

Artificial Intelligence (AI) plays a transformative role in modern computing by uncovering non-linear patterns inside high-volume data that exceed static, rule-based computation. Under the selected hackathon theme **"AI for Problem Solving"**, our team designed and built **PitWall AI**—an intelligent Formula 1 Race Outcome Predictor, Multi-Session Free Practice Analyzer, 60-FPS 2D Telemetry Replay Engine, and Retrieval-Augmented Chief Race Strategist.

Formula 1 represents one of the most data-intensive sporting environments in modern computing, spanning aerodynamic downforce settings, Pirelli thermal tire degradation, fuel-corrected Free Practice (FP1–FP3) stints, Qualifying knockouts (Q1/Q2/Q3), and changing track weather. PitWall AI unifies quantitative supervised machine learning (`Scikit-Learn`), physics-smoothed circuit visualization (`SciPy` + `HTML5 Canvas`), and domain-grounded generative reasoning (`Google Gemini 2.5 Flash` + custom F1 RAG) inside an accessible interactive web dashboard (`http://localhost:8501`).

---

## 2. Problem Statement

Forecasting Formula 1 Grand Prix outcomes accurately before race start requires resolving four interdependent, non-linear factors simultaneously:

1. **Qualifying & Track-Position Sensitivity:** Starting grid position dictates exposure to aerodynamic dirty air, cornering turbulence, and opening-lap congestion.
2. **Circuit Aerodynamic & Degradation Profiles:** Each venue balances downforce drag (`circuit_downforce` ranging from low-drag speedways to high-downforce circuits like Lusail Qatar at `0.80`) against surface abrasion (`tire_deg_factor`).
3. **Rolling Driver & Constructor Trajectory:** Mid-season aerodynamic upgrades and driver confidence shift performance across consecutive 3-to-5-race windows far faster than full-season cumulative points reveal.
4. **Practice Run-Plans & Weather Contingencies:** Raw FP1–FP3 lap charts hide fuel loads and tire stint purpose, while sudden rainfall disrupts dry baseline predictions.

Traditional motorsport punditry lacks quantitative rigor, whereas raw API tables (`Ergast`, `OpenF1`, `FastF1`) are difficult for non-engineers to interpret. PitWall AI solves this gap by combining probabilistic machine learning rankings with interactive physics visualizations and plain-English AI tactical explanations.

---

## 3. Objectives

The concrete engineering objectives accomplished in PitWall AI are:

1. **Real-World Historical & Multi-Session Ingestion:** Curate **2,322 verified Grand Prix entries (2022–2026, through Round 22 Qatar GP on November 29, 2026)** paired with genuine **OpenF1 Free Practice (FP1–FP3)** telemetry (`22` 2026 rounds and `17` 2025 rounds) and **25 official FIA GPS track layouts**.
2. **Leak-Free Predictive Accuracy:** Train a dual-head supervised ML model using chronological train/test evaluation (`1,838` training rows from 2022–2025 tested strictly against `484` unseen 2026 rows), exceeding **85% Top-3 classification accuracy**.
3. **Grounded Generative AI Strategy & Chatbot:** Embed Google Gemini 2.5 Flash backed by a custom retrieval engine (`src/f1_knowledge.py`) to synthesize tactical debriefs and answer natural-language questions across GP, Qualifying, and Free Practice without factual hallucinations.
4. **Standalone 60-FPS 2D Replay Arena:** Engineer an interactive HTML5 Canvas visualizer simulating all 22 cars during Race Day as well as dedicated Qualifying/Practice flying-lap telemetry traces (speed, gear, RPM, throttle, brake, DRS).

---

## 4. AI Tools Used & Technical Justification

Rather than relying on a single off-the-shelf tool, we deliberately integrated specialized AI and computational libraries aligned with the strengths of each data modality:

| AI Tool / Framework | Functional Role | Why Chosen Over Alternatives (Justification) |
| :--- | :--- | :--- |
| **`Scikit-Learn` (`RandomForestClassifier`)** | Predicts calibrated **Top-3 Podium** and **Race Winner** probabilities (`140 trees`, `max_depth=6`, `class_weight='balanced'`). | Tabular motorsport features contain sharp threshold interactions (e.g., Front Row start on a high-downforce track). Bagged decision trees outperform deep neural networks at `<5,000` sample sizes, prevent overfitting, and yield exact feature importances. |
| **`Scikit-Learn` (`GradientBoostingRegressor`)** | Predicts continuous finishing rank order (`120 trees`, `learning_rate=0.07`, `max_depth=4`). | Sequentially fits residual position errors to differentiate midfield cars (P4–P22) cleanly without requiring heavy external C++ dependencies like standalone XGBoost. |
| **`Google Gemini 2.5 Flash` (`google-genai`)** | Acts as **PitWall F1 AI** (Chief Race Strategist & Team Radio Q&A). | High-speed LLM inference converts multi-dimensional model probabilities and weather constraints into structured race-engineering strategy briefings. |
| **Custom F1 RAG Engine (`src/f1_knowledge.py`)** | Intercepts user queries, resolves driver/team/circuit/season entities, queries live CSV/JSON race archives, and enriches Gemini prompts (plus offline deterministic mode). | Pure LLMs hallucinate up-to-date 2026 results (such as Round 22 Qatar GP won by Kimi Antonelli). Grounding prompts with exact retrieved lap times and stint rules ensures factual precision and 100% availability even without an active API key. |
| **`SciPy` (`gaussian_filter1d`) & `NumPy`** | Smooths raw transponder GPS coordinates (`sigma=3.5`) for track curvature speed profiling and normalizes circuits onto a `1000x1000` coordinate plane. | Raw GPS transponder points exhibit jitter that breaks velocity differentiation. Gaussian curvature smoothing guarantees physically plausible braking/acceleration zones during 2D telemetry replay. |
| **`Pandas`, `Plotly`, `Streamlit`, `HTML5 Canvas`** | Chronological feature engineering (`shift(1)` rolling windows), interactive Plotly validation charts, reactive dashboard routing, and 60-FPS client-side racing physics. | Enables instant scenario toggling (Wet Track contingency, Historical vs 2026 Forecast, FP1–FP3 session comparison) with zero game-engine bloat. |

---

## 5. Step-by-Step AI Integration & Empirical Proof

### Step 1: Data Harvesting, Clean Time-Series Feature Engineering & OpenF1 FP1–FP3 Integration

In `src/harvest_f1_data.py`, `src/data_engine.py`, and `src/fp_engine.py`, we ingested race classifications from the `Jolpi/Ergast` API, official multi-session Free Practice data from `OpenF1`, and circuit GPS polygons across 25 venues (`data/real_track_coordinates.json`). Crucially, to guarantee zero temporal leakage during model training, rolling driver form (last 5 races) and constructor momentum (last 3 races) are computed strictly using shifted historical lookbacks (`shift(1)`) inside `data_engine.py`.

We structured the six numeric input features defined in `src/model_engine.py` (`FEATURES`):
`['grid_position', 'driver_rolling_avg_pos', 'team_rolling_pts', 'circuit_downforce', 'tire_deg_factor', 'rain_prob']`.

**Empirical Proof — Live Official OpenF1 Free Practice (FP1–FP3) Integration:**  
Figure 1 shows Round 22 (Qatar Grand Prix at Lusail) displaying real OpenF1 `FP1`, `FP2`, and `FP3` classifications, flying laps, long-run race stint pace (`1:26.250`), speed traps (`338.0 km/h` max for ANT; `349.0 km/h` PIA), and total weekend laps logged—solving the limitation where earlier prototypes approximated practice runs synthetically.

![Official OpenF1 FP1-FP3 Benchmark](screenshots/05_openf1_free_practice.png)

*Figure 1: Official OpenF1 Free Practice Multi-Session Classification (`FP1 -> FP2 -> FP3` and Overall Benchmark) inside PitWall AI (`Round 22: Qatar Grand Prix`).*

---

### Step 2: Dual-Head Machine Learning Training, Feature Attribution & 2026 Validation Proof

In `src/model_engine.py`, `F1Predictor.train()` performs a **chronological train/test split** rather than a random shuffle, reflecting genuine real-world deployment:
- **Training Set (2022–2025 Seasons):** **1,838 driver-race samples**
- **Unseen Future Holdout Test Set (2026 Season, Rounds 1–22):** **484 driver-race samples**

Quantitative results extracted directly from running `F1Predictor` and `evaluate_season_2026_accuracy()` in our live system demonstrate strong calibration alongside transparent error analysis:

- **Top-3 Podium Classification Accuracy (Holdout 2026):** **89.26%** (exceeding the >85% target)
- **Podium Class Precision:** **61.29%**
- **Continuous Position MAE (Model Test Set):** **±3.51 positions**
- **2026 Season Race-by-Race Simulation Benchmark (22 Completed Rounds):**
  - **Exact Race Winner Prediction Accuracy:** **50.0%** (**11 / 22 Grand Prix winners predicted correctly** before race start)
  - **Podium Spot Overlap Precision:** **59.1%** (**39 / 66 podium spots correctly identified**)
  - **Season Average Race Position MAE:** **±3.59 positions** (and **±2.09 positions** on Round 22 Qatar GP, where the model predicted winner **Kimi Antonelli [ANT, Mercedes] at 68.6% win probability** and captured `2/3` podium finishers)

**Extracted Ensemble Feature Weights (`F1Predictor.feature_importance`):**
1. **Starting Grid Position (`grid_position`):** **50.30%**
2. **Driver Recent Form (`driver_rolling_avg_pos`):** **26.74%**
3. **Constructor Momentum (`team_rolling_pts`):** **16.75%**
4. **Circuit Downforce Index (`circuit_downforce`):** **3.12%**
5. **Tyre Degradation Sensitivity (`tire_deg_factor`):** **3.08%**
6. **Rain Contingency Flag (`rain_prob`):** **0.00%** in static dry/wet historical rows, dynamically triggered via wet-contingency weighting at inference time when the user enables *Wet Track / Rain Contingency*.

**Empirical Proof — Tab 1 Qatar Prediction & Tab 4 Validation Dashboard:**

![Round 22 Qatar GP Race Prediction & Real-World Accuracy](screenshots/01_qatar_race_prediction.png)

*Figure 2: Tab 1 (`Race Day Analysis & Outcome`) for Round 22 Qatar GP (November 29, 2026), proving a `100% HIT` winner prediction (`ANT — 68.6%`), `2/3 (67%)` podium overlap, and `±2.09 pos` Race MAE.*

![Tab 4 Machine Learning Justification & Validation Metrics](screenshots/04_ml_validation_metrics.png)

*Figure 3: Tab 4 (`Machine Learning Justification & Validation Metrics`) displaying live holdout validation (`89.26%` accuracy, `61.29%` precision, `±3.51 pos` model MAE, `2,322` dataset rows), feature weights, and Rounds 1–22 empirical accuracy.*

![Ensemble Feature Weights and 2026 Round-by-Round Benchmark](screenshots/fig_ml_validation_2026.png)

*Figure 4: Quantitative Feature Weights (Panel A) and Round-by-Round 2026 MAE Comparison across Rounds 1–22 (Panel B), highlighting predicted winners in teal and Round 22 Qatar GP (`MAE ±2.09 pos`).*

---

### Step 3: Retrieval-Augmented Generative AI Chief Strategist (`Gemini 2.5 Flash` + `f1_knowledge.py`)

In `src/ai_strategist.py` and `src/f1_knowledge.py`, every user query or briefing request passes through our domain RAG pipeline before reaching `gemini-2.5-flash`:
1. Entity detection (`detect_driver`, `detect_team`, `detect_circuits`, `detect_seasons`) identifies the target subject from synonyms (e.g., `"Antonelli"` -> `ANT`, `"Lusail"` -> Qatar GP).
2. Structured evidence packets (`build_rag_packet_for_llm`) retrieve actual 2022–2026 CSV finishes, multi-session Qatar/Las Vegas JSON stints (`data/qatar_2026_sessions.json`), and technical rules (such as the 2026 Active Aero modes and Qatar's mandatory 27-lap maximum stint cap).
3. If no live Gemini API key is configured, an integrated local specialist fallback automatically synthesizes the retrieved evidence cleanly without failing.

**Empirical Proof — PitWall F1 AI Chatbot Responding to Mercedes Strategy Query:**

![PitWall AI Chief Strategist & RAG Chatbot](screenshots/03_ai_strategist_chatbot.png)

*Figure 5: Tab 3 (`Pit-Wall AI Strategist`) combining automated Safety Car & VSC contingency briefings (top) with PitWall F1 AI answering `"What strategies did Mercedes use?"` using grounded Round 22 Qatar 1-2 finish data (starting Medium C2 -> Lap 11 VSC double Hard C1 stops -> +31.476s victory).*

---

### Step 4: Standalone 60-FPS 2D Replay Arena & Physics Telemetry Integration

In `src/telemetry_visualizer.py` and `src/circuits.py`, transponder GPS track polygons (`data/real_track_coordinates.json`) are normalized onto a `1000x1000` coordinate grid and smoothed with `scipy.ndimage.gaussian_filter1d` (`sigma=3.5`) to derive realistic cornering velocity limits. Inside the embedded HTML5 Canvas arena, vehicle displacement integrates velocity along normalized arc length ($s(t) = \int v \, dt$), driving synchronized telemetry readouts (`Speed`, `Gear`, `RPM`, shift LEDs, `Throttle`, `Brake`, `DRS`), slipstream lateral overtaking, and live FIA timing towers.

**Empirical Proof — Live Lusail 2D Replay Arena:**

![2D Track Map & Telemetry Replay Arena](screenshots/02_2d_replay_arena.png)

*Figure 6: Tab 2 (`2D Track Map & Telemetry Replay`) running Lusail International Circuit at `Lap 4/57` with 22 tracked drivers, live weather panel (`34.5°C` track temperature, dry night desert), FIA Timing Tower, and live `ANT` cockpit gauges (`Gear 7`, `336 km/h`, `12,518 RPM`, `100% Throttle`, `DRS OPEN`).*

---

## 6. Challenges Faced & Lessons Learned

During iterative development and testing of PitWall AI through Round 22 of the 2026 season, we encountered real software engineering and AI challenges:

1. **Function Signature Drift Between UI and ML Inference (`is_rain` Regression):**  
   - *Challenge:* Extending weather simulation (`Wet Track / Rain Contingency`) to the Free Practice predictor triggered a runtime `TypeError: F1Predictor.predict_practice() got an unexpected keyword argument 'is_rain'` at `app.py:766`.  
   - *Resolution & Lesson Learned:* We updated `F1Predictor.predict_practice()` in `src/model_engine.py` to accept `is_rain: bool = False`, applying realistic wet-weather lap-time penalties and ranking volatility cleanly across all session modes (`Race`, `Qualifying`, and `Practice`). Maintaining strict API contracts across modules is essential in multi-file AI apps.

2. **Cold-Start API Latency, Missing Practice Benchmarks & Outlier Filtering:**  
   - *Challenge:* Querying live OpenF1/FastF1 APIs on demand caused 15–30 second Streamlit UI freezes, while raw Free Practice sessions included distorted out-laps/in-laps (10+ seconds slower than flying pace).  
   - *Resolution & Lesson Learned:* We engineered pre-curated local caches (`data/real_practice_cache.json` covering 22 rounds of 2026 & 17 rounds of 2025, `data/f1_historical_processed.csv`) paired with outlier lap-time thresholds inside our data pipeline so every round loads instantaneously with authentic representative stints.

3. **Eliminating LLM Hallucinations on Recent 2026 Races & Technical Rules:**  
   - *Challenge:* Out-of-the-box LLMs lack verified knowledge of late-2026 Grand Prix outcomes (such as Qatar Round 22 or Las Vegas Round 21) and fabricated plausible-sounding pit strategies when prompted generically.  
   - *Resolution & Lesson Learned:* Implementing a deterministic RAG retrieval layer (`src/f1_knowledge.py`) that extracts entity names and injects verified CSV/JSON ground truth directly into system prompts eliminated fabrication and ensured reliable offline fallback behavior.

4. **HTML5 Canvas JavaScript Escaping & 2D Physics Synchronization:**  
   - *Challenge:* Injecting dynamic Python JSON payloads into multi-line Python f-strings for HTML5 Canvas telemetry caused silent JavaScript syntax breaks, while raw GPS points produced jittery speed calculations.  
   - *Resolution & Lesson Learned:* We verified embedded JavaScript blocks using `node --check` syntax validation and applied `SciPy gaussian_filter1d` curvature smoothing before integrating arc distance $s(t) = \int v \, dt$, guaranteeing fluid 60-FPS cornering animation.

5. **Distinguishing Classification Accuracy from Position MAE:**  
   - *Challenge:* While binary Top-3 Podium Accuracy reached **89.26%**, exact continuous grid Mean Absolute Error measured **±3.51 positions** on the 2026 test set (with higher errors in chaotic wet/safety-car races such as Round 6 or Round 15, versus **±2.09 positions** at Qatar Round 22).  
   - *Lesson Learned:* Single headline accuracy numbers never tell the whole story in sports analytics. Reporting **both** binary classification metrics (`89.26%` accuracy, `61.29%` precision) and continuous regression/per-race error (`±3.51` model MAE, `±3.59` 2026 benchmark MAE, `50.0%` exact winner rate) builds scientific credibility.

---

## 7. Learning Outcomes

Completing PitWall AI fulfilled the technical and cognitive objectives of **SDT 2143 (CLO 2 / PO 3 & CLO 3 / PO 4)**:

- **Practical Dual-AI Architecture Design:** Learned when to deploy classical supervised ensembles (`RandomForest` + `GradientBoosting`) for quantitative probability calibration versus Generative AI (`Gemini 2.5 Flash`) for narrative synthesis, rather than forcing one paradigm to solve every sub-problem.
- **Temporal Validation Discipline:** Mastered preventing time-series data leakage using `shift(1)` feature transformations and strict chronological train/test splits (`2022–2025` training vs `2026` out-of-sample evaluation).
- **Retrieval-Augmented Generation (RAG) & Grounding:** Acquired hands-on experience designing entity extraction, domain encyclopaedias, and deterministic data injection to turn a general-purpose LLM into an auditable domain specialist.
- **Full-Stack AI Integration & Debugging:** Strengthened skills in caching real motorsport APIs, computing differential geometry (`SciPy`), verifying reactive `Streamlit` dashboards end-to-end in a live browser, and translating technical metrics into transparent visual evidence.

---

## 8. Prototype Video Demonstration

- **Prototype Demonstration Video Link:** [https://jumpshare.com/folder/vrZY1pJ2UIaLIsNxoSag](https://jumpshare.com/folder/vrZY1pJ2UIaLIsNxoSag)

---

## 9. Project Access Links & Local Execution Guide

1. **GitHub Repository:** [https://github.com/faizzadham/pitwall-ai](https://github.com/faizzadham/pitwall-ai)
2. **Local Application URL:** `http://localhost:8501`
3. **Execution Command:**
   ```bash
   pip install -r requirements.txt
   streamlit run app.py
   ```

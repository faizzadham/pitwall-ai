# FINAL ASSIGNMENT REPORT: PITWALL AI
**Institution:** German-Malaysian Institute (GMI) — Diploma Programme  
**Academic Period:** July 2026  
**Course Code & Name:** SDT 2143 — Artificial Intelligence in Modern Computing  
**Assignment Title:** Mini AI Hackathon | **Theme:** AI for Problem Solving  
**Examiner:** AININ SOFIYA HISHAM | **Program / Group:** SWE / 7  

**Team Members:**
1. **MUHAMMAD FAIZ ADHAM BIN MAHAZAMIL**
2. **NIK MUHAMMAD FIRAS AMZAR BIN NARMIAZRUL**

---

## PART A: PROJECT PROPOSAL (10 Marks | CLO 2, PO 3)

### 1. Introduction & Prototype Summary
**Theme Chosen:** AI for Problem Solving  
**Prototype Name:** **PitWall AI** — *Formula 1 Race Outcome Predictor, Multi-Session Practice Analyzer, Generative Chief Strategist & 2D Telemetry Replay Platform*

Artificial Intelligence (AI) solves complex, high-dimensional forecasting challenges where conventional static rules break down. Formula 1 motorsport is among the most data-rich engineering environments in modern computing, spanning aerodynamic downforce packages, thermal tire degradation, fuel-corrected Free Practice (`FP1–FP3`) runs, Qualifying eliminations (`Q1–Q3`), and dynamic track weather. **PitWall AI** transforms **2,322 historical Grand Prix race records (2022–2026)**, genuine **OpenF1 practice timing telemetry**, and **25 official FIA circuit GPS maps** into calibrated podium forecasts, explainable strategy briefings, and 60-FPS interactive telemetry visualizations.

### 2. Problem Statement & Strong Justification
Predicting Formula 1 race classifications before lights out requires resolving four non-linear, interacting variables simultaneously:

| Factor | Technical & Domain Complexity | Why Traditional Methods Fall Short |
| :--- | :--- | :--- |
| **1. Qualifying Performance & Dirty Air** | Starting grid position (`grid_position`) determines exposure to overtaking wake turbulence and lap-1 incident variance. | Static averages fail when competitive cars take grid penalties or start out of sequence. |
| **2. Circuit Aerodynamic & Tyre Profile** | Tracks span extreme aerodynamic trims—from low-drag Monza to high-downforce Lusail (`0.80` index) with a mandatory 27-lap maximum Pirelli tyre stint limit. | Generic driver power rankings ignore circuit-specific downforce efficiency and compound degradation (`tire_deg_factor`). |
| **3. Constructor Development Trajectory** | Mid-season aerodynamic upgrades shift car competitiveness rapidly over 3-to-5-race windows. | Cumulative season points react too slowly to mid-year breakthroughs (e.g., Mercedes & McLaren momentum swings across 2026). |
| **4. Multi-Session Pace & Weather Risk** | Free Practice (`FP1–FP3`) fuel loads disguise true pace, while wet track transitions (`rain_prob`) invalidate dry setups. | Manual punditry lacks calibrated probabilities, and raw timing feeds cannot be synthesized in real time by casual analysts. |

**Why Dual-AI Solves This Problem:**  
Instead of deploying a single opaque neural network or generic chatbot, PitWall AI pairs **interpretable tabular ensemble ML** (`Scikit-Learn RandomForestClassifier + GradientBoostingRegressor`)—ideal for ~2,300 structured motorsport rows—with a **Retrieval-Augmented Generative Strategist** (`Google Gemini 2.5 Flash` grounded by `src/f1_knowledge.py`) to turn numerical probabilities into actionable pit-wall strategy.

### 3. Project Objectives
1. **Data Pipeline & Multi-Session Ground Truth:** Harvest `2,322` official 2022–2026 Grand Prix entries through Round 22 Qatar GP (`2026-11-29`), genuine OpenF1 `FP1–FP3` classifications (`22` 2026 rounds, `17` 2025 rounds), and `25` transponder GPS circuits.
2. **Leak-Free Predictive Accuracy:** Achieve **>=85% Top-3 Podium Classification Accuracy** on unseen future race data using chronological splitting and `shift(1)` historical feature lookbacks (`1,838` train rows vs `484` unseen 2026 test rows).
3. **Grounded Generative Strategy & Conversational RAG:** Deliver automated race-engineer tactical debriefs and interactive Team Radio Q&A with verified factual citations and offline specialist fallback.
4. **60-FPS 2D Telemetry Replay Arena:** Render synchronized 22-car Race Day battles and Qualifying/Practice flying-lap telemetry traces inside an HTML5 Canvas interface.

### 4. Proposed System Architecture & Scope
- **Target Users:** Motorsport strategy analysts, software/data engineering students evaluating sports ML pipelines, and Formula 1 enthusiasts exploring FP1–FP3/Quali/Race predictions.
- **Two-Week Hackathon Execution Schedule:** Phase 1 (Days 1–3: API harvesting & GPS normalization) -> Phase 2 (Days 4–6: Feature engineering & Dual-Head ML) -> Phase 3 (Days 7–9: RAG encyclopaedia & Gemini integration) -> Phase 4 (Days 10–12: 60-FPS Canvas arena & OpenF1 FP1–FP3 engine) -> Phase 5 (Days 13–14: Qatar Rd 22 update, regression testing, visual verification & documentation).

![PitWall AI System Architecture](screenshots/fig_system_architecture.png)

*Figure 1: End-to-End Dual-AI Architecture linking Jolpi/Ergast, OpenF1 & FastF1 data ingestion, `SciPy`/`Pandas` processing, `Scikit-Learn` ensembles, `f1_knowledge.py` + `Gemini 2.5 Flash` RAG, and the 4-tab Streamlit UI.*

---

## PART B: REFLECTION REPORT & EMPIRICAL PROOF (10 Marks | CLO 2, PO 3)

### 5. AI Tools Used & Technical Justification

| Tool / Library | Specific System Module | Justification & Domain Rationale |
| :--- | :--- | :--- |
| **`Scikit-Learn RandomForestClassifier`** | `src/model_engine.py` | 140 balanced decision trees (`max_depth=6`) resist noisy DNFs/safety cars and output well-calibrated Top-3 podium and win probabilities. |
| **`Scikit-Learn GradientBoostingRegressor`** | `src/model_engine.py` | 120 boosted trees (`lr=0.07`, `max_depth=4`) model continuous residual rank differences across P1–P22 natively in Python without external `xgboost` C++ binary overhead. |
| **`Google Gemini 2.5 Flash` (`google-genai`)** | `src/ai_strategist.py` | Translates multi-feature probability tables, downforce indices, and tyre rules into fluent Chief Race Engineer strategy briefings. |
| **Custom F1 RAG Engine** | `src/f1_knowledge.py` (823 lines) | Detects driver/team/circuit/season entities and injects live CSV/JSON race classifications + 2026 Active Aero rules into LLM prompts (plus offline specialist fallback). |
| **`SciPy` (`gaussian_filter1d`) & `NumPy`** | `src/circuits.py`, `src/telemetry_visualizer.py` | Smooths 25 GPS track polygons (`sigma=3.5`) for physical cornering speed derivation and arc-length integration $s(t) = \int v \, dt$ on the 60-FPS 2D canvas. |
| **`Pandas`, `Jolpi/Ergast`, `OpenF1`, `FastF1`** | `src/harvest_f1_data.py`, `src/data_engine.py`, `src/fp_engine.py` | Manages `2,322` historical entries, `shift(1)` leak-free rolling windows, and `39` cached weekend `FP1–FP3` classifications (`22` in 2026, `17` in 2025). |
| **`Streamlit`, `Plotly`, `HTML5 Canvas`** | `app.py`, `src/telemetry_visualizer.py` | Delivers reactive dark pit-wall controls, interactive Plotly metrics, and 60-FPS browser physics simulation. |

### 6. Step-by-Step AI Integration & Visual Proof

#### Step 1: Historical Ingestion, Leak-Free Feature Engineering & Official OpenF1 Practice Integration
All historical results (`2022–2026`) are processed in `src/data_engine.py` using `shift(1)` grouped rolling averages (`driver_rolling_avg_pos` over the prior 5 races; `team_rolling_pts` over the prior 3 races), ensuring zero future target leakage during training. Meanwhile, `src/fp_engine.py` serves genuine OpenF1 `FP1`, `FP2`, and `FP3` classifications cleanly across Tab 1.

![Official OpenF1 Free Practice Multi-Session Classification](screenshots/05_openf1_free_practice.png)

*Figure 2 (Proof — Step 1): Live OpenF1 Official Free Practice tabs (`Overall FP1–FP3 Benchmark`, `FP1`, `FP2`, `FP3`) for Round 22 Qatar GP showing Kimi Antonelli (`1:22.400` FP3, `1:26.250` long-run trim, `338.0 km/h`, `76` laps).*

#### Step 2: Dual-Head ML Training, Chronological Validation & Qatar Round 22 Proof
`F1Predictor.train()` trains on **1,838 samples (2022–2025)** and evaluates strictly on **484 unseen future samples (2026 Rounds 1–22)**:
- **Podium Classification Accuracy (Top-3):** **89.26%** (`>=85%` objective achieved)
- **Podium Precision:** **61.29%**
- **Model Continuous Position MAE (2026 Test Set):** **±3.51 positions**
- **Empirical Round-by-Round 2026 Benchmark (`evaluate_season_2026_accuracy`):**
  - **Exact Winner Hits:** **11 / 22 races (50.0%)**
  - **Podium Spot Hits:** **39 / 66 podium spots (59.1%)**
  - **2026 Mean Race MAE:** **±3.59 positions** (and **±2.09 positions** at **Round 22 Qatar GP**, where PitWall AI predicted winner **ANT [Mercedes] at 68.6%** win probability and hit `2/3` podium finishers)
- **Extracted Ensemble Feature Importances:** Starting Grid Position (**50.30%**), Driver Rolling Form (**26.74%**), Constructor Momentum (**16.75%**), Circuit Downforce Index (**3.12%**), Tyre Degradation Factor (**3.08%**), and Wet Flag (`0.00%` baseline weight; active during UI wet contingency overrides).

![Tab 1 Qatar GP Outcome Prediction and Accuracy Verification](screenshots/01_qatar_race_prediction.png)

*Figure 3 (Proof — Step 2A): Tab 1 (`Race Day Analysis & Outcome`) for Round 22 Qatar GP (`2026-11-29`) verifying a **100% HIT** winner forecast (`ANT - P1`, `68.6%`), `2/3 (67%)` podium overlap, and **±2.09 pos** Race MAE.*

![Tab 4 Machine Learning Justification and 2026 Benchmark](screenshots/04_ml_validation_metrics.png)

*Figure 4 (Proof — Step 2B): Tab 4 (`Machine Learning Justification & Validation Metrics`) showing `89.26%` classification accuracy, `61.29%` precision, `±3.51 pos` model MAE, `2,322` validation rows, feature weights, and Rounds 1–22 metrics.*

![Empirical Validation Chart](screenshots/fig_ml_validation_2026.png)

*Figure 5 (Proof — Step 2C): Quantitative Feature Weights (Panel A) and Round-by-Round 2026 MAE Comparison across Rounds 1–22 (Panel B).*

#### Step 3: Generative AI Strategist & RAG Chatbot Integration
When users query the PitWall F1 AI Chatbot (`src/ai_strategist.py`), `src/f1_knowledge.py` retrieves authentic race results and strategy facts—preventing LLM hallucinations and enabling seamless operation both with and without an external Gemini API key.

![Tab 3 PitWall AI Chief Strategist Chatbot](screenshots/03_ai_strategist_chatbot.png)

*Figure 6 (Proof — Step 3): Tab 3 (`Pit-Wall AI Strategist`) rendering automated VSC/Safety Car contingencies alongside a RAG-grounded Q&A answer detailing Mercedes' Round 22 Qatar GP 1-2 mandatory 2-stop strategy.*

#### Step 4: Standalone 60-FPS 2D Track Map & Telemetry Replay Integration
Transponder GPS outlines across 25 FIA tracks are normalized and smoothed in `src/circuits.py` before driving the 60-FPS interactive HTML5 Canvas physics simulator inside Tab 2 (`src/telemetry_visualizer.py`).

![Tab 2 Lusail 2D Replay Arena](screenshots/02_2d_replay_arena.png)

*Figure 7 (Proof — Step 4): Tab 2 (`2D Track Map & Telemetry Replay`) simulating Lusail International Circuit at `Lap 4/57` (`ANT` at `336 km/h`, `Gear 7`, `12,518 RPM`, `DRS OPEN`) alongside the live 22-car FIA timing tower.*

### 7. Challenges Faced & Lessons Learned
1. **Method Signature Synchronization (`is_rain` Bug):** Calling `predictor.predict_practice(..., is_rain=is_wet)` at `app.py:766` initially raised a `TypeError` because the practice method lacked the wet-weather parameter added to `predict_race()`. Aligning signatures across `src/model_engine.py` reinforced disciplined cross-module interface testing.
2. **API Latency & Outlier Filtering:** Pulling uncached OpenF1/FastF1 sessions stalled the UI for up to 30 seconds and included slow out-laps in FP timing benchmarks. Building cached datasets (`data/real_practice_cache.json`, `data/f1_historical_processed.csv`) plus median long-run trim filtering delivered sub-second load times and realistic FP1–FP3 rankings.
3. **Controlling Generative Hallucinations via RAG:** Generic LLM prompts guessed outdated or fabricated 2026 F1 race results. Designing entity-aware RAG packets (`src/f1_knowledge.py`) grounded every briefing in verified telemetry and historical finishes.
4. **JavaScript Escaping & 2D Canvas Smoothness:** Embedded HTML/JS f-string syntax errors were eliminated via `node --check` validation, while `SciPy gaussian_filter1d` (`sigma=3.5`) smoothed noisy transponder coordinates prior to velocity integration.
5. **Nuanced Metric Interpretation:** Achieving **89.26%** Top-3 classification accuracy alongside **±3.51** continuous test MAE (and **±2.09** MAE at Qatar Rd 22) taught us why reporting complementary classification and regression error metrics matters for honest engineering evaluation.

### 8. Learning Outcomes (CLO 2 / PO 3 & CLO 3 / PO 4)
- **Architectural Problem Solving:** Learned how to decompose complex decision problems into specialized AI layers (tabular ensemble ML for quantitative prediction + RAG LLM for explainable reasoning).
- **Data Integrity & Temporal Validation:** Gained practical mastery in preventing time-series data leakage (`shift(1)` features, strict chronological holdout testing on future 2026 rounds).
- **Reliable AI Engineering:** Built fault-tolerant fallback strategies, local caching pipelines, deterministic RAG grounding, and browser-verified end-to-end UI validation.

### 9. Prototype Video Demonstration
- **Prototype Demonstration Video:** [https://jumpshare.com/folder/vrZY1pJ2UIaLIsNxoSag](https://jumpshare.com/folder/vrZY1pJ2UIaLIsNxoSag)

### 10. Project Access Links & Execution Guide
1. **GitHub Repository:** [https://github.com/faizzadham/pitwall-ai](https://github.com/faizzadham/pitwall-ai)
2. **Local Application URL:** `http://localhost:8501`
3. **Execution Command:**
   ```bash
   pip install -r requirements.txt
   streamlit run app.py
   ```

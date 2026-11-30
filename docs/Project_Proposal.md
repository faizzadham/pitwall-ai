# Project Proposal: PitWall AI
**Course:** SDT 2143 — Artificial Intelligence in Modern Computing  
**Assessment Task:** Mini AI Hackathon (Assignment Component A: Project Proposal — 10 Marks | CLO 2, PO 3)  
**Selected Theme:** AI for Problem Solving  
**Academic Period:** July 2026 | **Institution:** German-Malaysian Institute (GMI)  
**Examiner:** AININ SOFIYA HISHAM | **Program / Group:** SWE / 7  

**Project Team Members:**
1. **MUHAMMAD FAIZ ADHAM BIN MAHAZAMIL**
2. **NIK MUHAMMAD FIRAS AMZAR BIN NARMIAZRUL**

---

## 1. Executive & Innovative Idea Summary

**PitWall AI** is an end-to-end **Dual-AI Motorsport Decision Support & Telemetry Simulation Platform** engineered for Formula 1 race strategy prediction, official multi-session Free Practice (FP1–FP3) analysis, Qualifying modeling, and interactive 2D telemetry replay.

Unlike conventional sports dashboards that present static post-race tables or subjective pundit commentary, PitWall AI unifies **two complementary branches of Artificial Intelligence** inside a single reactive web workspace:

1. **Quantitative Tabular Machine Learning (`Scikit-Learn` Ensemble):** A dual-head predictive pipeline combining a balanced `RandomForestClassifier` (for Top-3 podium & winner probabilities) and a `GradientBoostingRegressor` (for continuous finishing rank estimation across grids of up to 22 cars), trained chronologically on **2,322 Grand Prix entries (2022–2026)** without temporal data leakage.
2. **Retrieval-Augmented Generative Reasoning (`Google Gemini 2.5 Flash` + Domain RAG):** A custom Formula 1 Knowledge & Data Retrieval Engine (`src/f1_knowledge.py`) that feeds real-time ML probability vectors, circuit aerodynamics, Pirelli tire stint limits, and verified 2022–2026 race records directly into Gemini 2.5 Flash (with an automatic deterministic local F1 Specialist engine when operating offline).

To bridge the gap between raw predictions and engineering comprehension, PitWall AI also embeds a **standalone 60-FPS HTML5 Canvas 2D Replay Arena** driven by official transponder GPS coordinates across **25 FIA circuits**, smoothed with `SciPy` Gaussian curvature filtering (`gaussian_filter1d`).

---

## 2. Problem Statement & Strong Justification

### 2.1 Why Formula 1 Outcome Prediction Is a Hard Real-World Computing Problem

Every Formula 1 Grand Prix weekend generates massive streams of aerodynamic, meteorological, timing, and mechanical telemetry data across Free Practice (FP1–FP3), Qualifying (Q1/Q2/Q3), Sprint sessions, and Race Day. Determining final race outcomes before lights out is exceptionally difficult because finishing positions depend on non-linear, interacting variables rather than isolated averages:

| Core Variable Factor | Technical & Operational Complexity | Limitation of Static / Manual Rules |
| :--- | :--- | :--- |
| **1. Qualifying & Dirty-Air Track Position** | Modern ground-effect and active-aero aerodynamics make overtaking sensitive to dirty-air turbulence and DRS zones. A P1–P3 start drastically shifts win probability depending on track layout. | Naive grid sorting fails whenever faster cars start out of position (penalties/crashes) or struggle on high-degradation tracks. |
| **2. Circuit Downforce & Thermal Degradation** | Circuits span extreme aerodynamic regimes—from ultra-low downforce (`Monza`, ~20% downforce) to maximum downforce (`Monaco`, ~95%) and aggressive lateral stress (`Lusail Qatar`, 80% downforce, 27-lap stint cap). | Generic power rankings ignore car-to-circuit aerodynamic efficiency and Pirelli C-Spec compound cliffs. |
| **3. Constructor Package Trajectory** | In-season technical upgrades alter team competitiveness sharply within a 3-race rolling window (e.g., Mercedes and McLaren mid-2026 development swings). | Season-to-date totals react too slowly to recent aerodynamic breakthroughs or reliability collapses. |
| **4. Practice Run-Plans & Weather Contingencies** | True FP1–FP3 pace is obscured by varying fuel loads, engine modes, and rubber track evolution, while sudden rain invalidates dry-weather setups. | Casual viewers and static tables cannot unify FP1–FP3 long-run trim pace, ML podium probabilities, and strategy trade-offs simultaneously. |

### 2.2 Technical Justification for AI Over Traditional Approaches

Traditional heuristic or pundit-based forecasting lacks statistical calibration, while standalone raw timing sheets overwhelm users with unstructured numbers. Conversely, Deep Neural Networks typically overfit medium-sized structured tabular datasets (~2,300 rows) and act as opaque "black boxes." 

An ensemble of **decision-tree models (Random Forest + Gradient Boosting)** provides ideal bias-variance trade-offs on structured tabular features alongside exact **interpretable feature weights**, while coupling those outputs to a **RAG-grounded Large Language Model** translates complex probabilistic vectors into clear, auditable tactical briefings (undercut/overcut windows, Virtual Safety Car cheap pit stops, and wet-weather pivots).

---

## 3. Specific AI Tools, Libraries & Technical Roles

Every tool in PitWall AI serves a strictly defined architectural responsibility verified in `requirements.txt` and `src/`:

| Layer | Technology / Library | Specific Usage in PitWall AI | Technical Justification |
| :--- | :--- | :--- | :--- |
| **Supervised ML Classifier** | `Scikit-Learn` (`RandomForestClassifier`) | Predicts calibrated **Top-3 Podium** and **Race Winner** probabilities (`140 trees`, `max_depth=6`, `class_weight='balanced'`). | Bagged decision trees resist outlier chaos (safety cars/DNFs) and handle imbalanced podium classes (`3/22` drivers per race) cleanly. |
| **Supervised ML Regressor** | `Scikit-Learn` (`GradientBoostingRegressor`) | Predicts continuous finishing ranks (`120 trees`, `learning_rate=0.07`, `max_depth=4`, residual boosting). | Captures fine-grained non-linear interactions between grid spot and recent team momentum to resolve tie-breaks across P1–P22. |
| **Generative AI Strategist** | `Google Gemini API` (`google-genai`, `gemini-2.5-flash`) | Virtual **Chief Race Engineer** generating multi-section tactical briefings and answering interactive Team Radio Q&A. | Synthesizes structured probabilities, weather flags, and track risk into fluent motorsport strategy explanations. |
| **Domain RAG Grounding** | Custom Python RAG Engine (`src/f1_knowledge.py`) | Parses user intent via entity recognition (drivers, teams, circuits, seasons) and injects live CSV/JSON facts into LLM prompts + powers local fallback. | Prevents generative hallucination on exact 2022–2026 race winners, Lusail 2026 27-lap stint caps, and 2026 Active Aero regulations. |
| **Physics & Signal Processing** | `SciPy` (`gaussian_filter1d`), `NumPy`, `Pandas` | Curvature smoothing (`sigma=3.5`) across 25 GPS circuits, speed-to-distance physics integration, and strict `shift(1)` rolling windows. | Eliminates GPS coordinate jitter for smooth 60 FPS cornering physics and prevents temporal data leakage during feature generation. |
| **Official Data Ingestion** | `Jolpi/Ergast API`, `OpenF1 API`, `FastF1` | Curates **2,322 historical race rows (2022–2026 Rd 22 Qatar)**, genuine **FP1–FP3 OpenF1 telemetry (22 rounds of 2026 & 17 rounds of 2025)**, and **25 track coordinate maps**. | Guarantees authentic ground-truth benchmarks rather than synthetic mock tables. |
| **Interactive Visualization** | `Streamlit`, `Plotly`, `HTML5 Canvas / JS` | 4-tab dark pit-wall dashboard (`app.py`) + standalone 60-FPS 2D Replay Arena (`src/telemetry_visualizer.py`). | Delivers responsive telemetry charts and smooth multi-car racing animation directly in the browser without external game engines. |

> **Stack Transparency Note:** While `xgboost` is commonly associated with tabular gradient boosting, PitWall AI implements boosted residual regression directly via `Scikit-Learn`'s `GradientBoostingRegressor`, avoiding extra native binary dependencies (`requirements.txt`) while maintaining deterministic cross-platform execution.

---

## 4. Proposed Objectives & Measurable Targets

1. **Ground-Truth Data Curation:** Ingest and clean at least 2,200+ official Grand Prix entries spanning the 2022–2026 seasons alongside genuine OpenF1 Free Practice (FP1–FP3) classifications and official GPS track coordinates across the full 2026 calendar. *(Surpassed: **2,322 race entries** through Round 22 Qatar GP, **25 official GPS track polygons**, **22/22 rounds** of 2026 FP1–FP3 telemetry.)*
2. **Leak-Free Predictive ML Engine:** Engineer time-aware features (`shift(1)` historical lookbacks) and achieve **≥85% Top-3 Podium Classification Accuracy** on unseen holdout 2026 race data with explainable feature importance. *(Achieved: **89.26% Top-3 Accuracy** across 484 unseen 2026 driver-race test samples.)*
3. **Grounded Generative Chief Strategist:** Integrate Google Gemini 2.5 Flash backed by custom F1 RAG retrieval to provide both automated session debriefs and conversational Q&A covering GP, Qualifying, and Free Practice with offline fault tolerance.
4. **Authentic 60-FPS 2D Telemetry Replay:** Deliver an interactive browser-based 2D replay canvas synchronizing lap progression, driver gaps, tyre compounds, DRS state, RPM shift lights, gear, speed (`km/h`), throttle, and braking traces across Race Day, Qualifying (`Q1–Q3`), and Practice (`FP1–FP3`).

---

## 5. System Architecture Diagram

![PitWall AI System Architecture](screenshots/fig_system_architecture.png)

*Figure 1: End-to-End Dual-AI System Architecture illustrating API ingestion (`Jolpi/Ergast`, `OpenF1`, `FastF1`), leak-free `Pandas`/`NumPy`/`SciPy` preprocessing, the `RandomForest` + `GradientBoosting` ensemble, the `f1_knowledge.py` + `Gemini 2.5 Flash` RAG strategist, and the 4-tab `Streamlit` + `HTML5 Canvas` interface.*

---

## 6. Target Users, Scope & Two-Week Hackathon Schedule

### 6.1 Scope & Target Users
- **Motorsports Analysts & Engineering Students:** Quantitative pre-race sensitivity testing (rain risk toggle, qualifying pace vs race-pace feature weight auditing, rolling constructor momentum tracking).
- **Interactive Strategy Enthusiasts & Fans:** Visual exploration of real 2026 FP1–FP3 lap benchmarks, Q1–Q3 cutoff predictions, 2D flying-lap & Grand Prix replays, and conversational Q&A with PitWall F1 AI.

### 6.2 Two-Week Mini AI Hackathon Implementation Plan

| Phase | Timeline | Key Deliverables & Milestones | Status |
| :--- | :--- | :--- | :--- |
| **Phase 1: Data & Track Pipeline** | Days 1–3 | Harvest 2022–2026 historical results (`harvest_f1_data.py`), normalize 25 FIA GPS polygons (`circuits.py`), build persistent CSV/JSON caches. | Completed |
| **Phase 2: Feature Engineering & ML** | Days 4–6 | Implement `shift(1)` rolling averages in `data_engine.py`; train & validate `RandomForestClassifier` + `GradientBoostingRegressor` in `model_engine.py`. | Completed |
| **Phase 3: Dual-AI & RAG Chatbot** | Days 7–9 | Build `f1_knowledge.py` encyclopaedic RAG index + integrate `gemini-2.5-flash` & offline specialist engine in `ai_strategist.py`. | Completed |
| **Phase 4: 2D Arena & OpenF1 FP1–FP3** | Days 10–12 | Engineer 60-FPS HTML5 Canvas Race & Flying-Lap Replay (`telemetry_visualizer.py`), real OpenF1 FP1–FP3 tabs (`fp_engine.py`), and `season_simulator.py`. | Completed |
| **Phase 5: Verification & Documentation** | Days 13–14 | Verify Round 22 Qatar GP (`2026-11-29`) integration, resolve `is_rain` regression bug, capture empirical screenshots, and finalize report & 5-slide deck. | Completed |

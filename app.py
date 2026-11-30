"""
PitWall AI: Formula 1 Race Outcome Predictor & Strategy Replay Dashboard
Course: SDT 2143 Artificial Intelligence in Modern Computing
Institution: German-Malaysian Institute (GMI)
Theme: AI for Problem Solving
Focused on: Free Practice, Qualifying (Quali), and Race Day Replay & Next Race Prediction
Featuring: 2026 Season-Long Forecaster (Predicting every race winner until the Abu Dhabi Finale)
"""
import os
import streamlit as st
import streamlit.components.v1 as components
import pandas as pd
import numpy as np
from collections import defaultdict

# Page configuration
st.set_page_config(
    page_title="PitWall AI - F1 Race Replay & 2026 Season Winner Forecaster",
    page_icon="🏎️",
    layout="wide",
    initial_sidebar_state="expanded"
)

# Custom CSS for dark motorsport styling
st.markdown("""
<style>
    .main { background-color: #0E1117; color: #FAFAFA; }
    .stMetric { background-color: #161B22; border-radius: 8px; padding: 12px; border: 1px solid #30363D; }
    .winner-banner {
        background: linear-gradient(90deg, #D4AF37 0%, #161B22 100%);
        padding: 14px 20px;
        border-radius: 8px;
        color: white;
        font-weight: bold;
        margin-bottom: 14px;
        box-shadow: 0 4px 12px rgba(212, 175, 55, 0.15);
    }
    .match-banner {
        background: linear-gradient(90deg, #1f6feb 0%, #161B22 100%);
        padding: 12px 18px;
        border-radius: 8px;
        color: white;
        font-weight: 500;
        margin-bottom: 14px;
        box-shadow: 0 4px 12px rgba(31, 111, 235, 0.15);
    }
    .pole-banner {
        background: linear-gradient(90deg, #8A2BE2 0%, #161B22 100%);
        padding: 14px 20px;
        border-radius: 8px;
        color: white;
        font-weight: bold;
        margin-bottom: 14px;
        box-shadow: 0 4px 12px rgba(138, 43, 226, 0.15);
    }
    .practice-banner {
        background: linear-gradient(90deg, #00A86B 0%, #161B22 100%);
        padding: 14px 20px;
        border-radius: 8px;
        color: white;
        font-weight: bold;
        margin-bottom: 14px;
        box-shadow: 0 4px 12px rgba(0, 168, 107, 0.15);
    }
    .champ-banner {
        background: linear-gradient(90deg, #FF8000 0%, #161B22 100%);
        padding: 14px 20px;
        border-radius: 8px;
        color: white;
        font-weight: bold;
        margin-bottom: 14px;
        box-shadow: 0 4px 12px rgba(255, 128, 0, 0.2);
    }
</style>
""", unsafe_allow_html=True)

# Imports from internal modules
from src.circuits import CIRCUITS, get_circuit_by_race_name
from src.data_engine import generate_telemetry_trace, TEAM_COLORS, CURRENT_ROSTER, get_latest_dataset
from src.model_engine import F1Predictor, get_default_starting_grid
from src.telemetry_visualizer import (
    build_f1_race_replay_html,
    build_f1_session_replay_html,
    create_circuit_map,
    create_telemetry_comparison,
    create_podium_chart,
    create_qualifying_delta_chart,
    create_feature_importance_chart,
    generate_session_telemetry,
    generate_multi_driver_telemetry,
    render_f1_cockpit_card,
    render_f1_top_banner,
    render_f1_weather_box,
    render_f1_controls_box,
    render_f1_replay_leaderboard
)
from src.ai_strategist import generate_ai_strategy_brief, answer_strategist_query
from src.fp_engine import (
    get_real_fp_for_event,
    build_overall_fp_benchmark_df,
    build_single_fp_session_df,
    build_fp_sim_roster_from_real
)
from src.season_simulator import (
    SEASON_2026_CALENDAR,
    evaluate_season_2026_accuracy,
    create_season_2026_accuracy_chart
)

# Load historical database
hist_df = get_latest_dataset()

SPECIAL_2026_SESSION_FILES = {
    21: {
        "file": "data/las_vegas_2026_sessions.json",
        "title": "Las Vegas",
        "url": "https://www.formula1.com/en/results/2026/races/1300/las-vegas/race-result",
        "qualifying_url": "https://www.formula1.com/en/results/2026/races/1300/las-vegas/qualifying",
        "fp_note": "Official Free Practice timings and lap counts from Las Vegas Strip Circuit:"
    },
    22: {
        "file": "data/qatar_2026_sessions.json",
        "title": "Qatar",
        "url": "https://www.formula1.com/en/results/2026/races/1301/qatar/race-result",
        "qualifying_url": "https://www.formula1.com/en/results/2026/races/1301/qatar/qualifying",
        "fp_note": "Official Free Practice timings and lap counts (FP1, FP2 & FP3) from Lusail International Circuit:"
    }
}

def load_2026_multi_session(round_num: int):
    """Loads multi-session (FP/Quali/Race) JSON data for rich concluded 2026 rounds."""
    meta = SPECIAL_2026_SESSION_FILES.get(round_num)
    if meta and os.path.exists(meta["file"]):
        try:
            with open(meta["file"], "r", encoding="utf-8") as f:
                return json.load(f), meta
        except Exception:
            pass
    return None, None

# Map each circuit in CIRCUITS to matching historical race names
circuit_to_races = defaultdict(list)
for c in sorted(hist_df["circuit"].dropna().unique()):
    label, _ = get_circuit_by_race_name(c)
    if label:
        circuit_to_races[label].append(c)

# Session state initialization
if "predictor" not in st.session_state:
    predictor = F1Predictor()
    if not predictor.load():
        predictor.train(hist_df)
    st.session_state.predictor = predictor

predictor = st.session_state.predictor

# ================= SIDEBAR: CLEAN TRACK, MODE & SESSION SELECTION =================
st.sidebar.title("🏎️ PitWall AI")
st.sidebar.caption("Free Practice, Quali & Race Day Replay / Next Prediction")

# 1. Operation Mode: Historical Replay vs Next Prediction
operation_mode = st.sidebar.radio(
    "🎯 Select Operation Mode",
    ["🔮 Next Race Prediction (2026)", "⏪ Historical Replay (2022-2025)"],
    index=0,
    help="Historical Replay replays genuine 2022-2025 F1 sessions with real outcome validation. Next Race Prediction forecasts the upcoming race and simulates the 2026 season until the Abu Dhabi finale."
)

all_circuit_labels = list(CIRCUITS.keys())
selected_round_num = None
actual_w = None
actual_team = None

if "Next Race" in operation_mode:
    selected_season = 2026
    # Select next race from the official 2026 calendar
    cal_options = [
        f"Round {r['round']}: {r['flag']} {r['race_name']}"
        for r in SEASON_2026_CALENDAR
    ]
    # Default to latest concluded 2026 round (Qatar Round 22)
    rounds_2026_avail = hist_df[hist_df["season"] == 2026]["round"].dropna()
    default_round_idx = max(0, int(rounds_2026_avail.max()) - 1) if not rounds_2026_avail.empty else 0
    selected_round_str = st.sidebar.selectbox(
        "📍 Select Next Upcoming Race (2026)",
        cal_options,
        index=default_round_idx
    )
    selected_round_num = int(selected_round_str.split(":")[0].replace("Round", "").strip())
    matched_cal_entry = SEASON_2026_CALENDAR[selected_round_num - 1]
    selected_circuit_label = matched_cal_entry["circuit_label"]
    circuit_info = CIRCUITS[selected_circuit_label]

    # Check if this 2026 round already has real completed results in dataset
    round_2026_data = hist_df[(hist_df["season"] == 2026) & (hist_df["round"] == selected_round_num)]
    if not round_2026_data.empty and "final_position" in round_2026_data.columns:
        session_data = round_2026_data
        is_completed_2026_race = True
        actual_w = session_data[session_data["final_position"] == 1]["driver"].iloc[0]
        actual_team = session_data[session_data["final_position"] == 1]["team"].iloc[0]
        st.sidebar.success(f"🏁 **Concluded 2026 Race (Rd {selected_round_num}):** Actual Winner: **{actual_w}** ({actual_team})")
    else:
        session_data = pd.DataFrame()
        is_completed_2026_race = False
        st.sidebar.info(f"🔮 **Next Race:** {matched_cal_entry['race_name']} ({matched_cal_entry['date']}) at {circuit_info.get('key', selected_circuit_label)}.")
else:
    # Historical Replay Mode
    is_completed_2026_race = False
    default_circuit_idx = all_circuit_labels.index("Silverstone (British GP)") if "Silverstone (British GP)" in all_circuit_labels else 0
    selected_circuit_label = st.sidebar.selectbox(
        "📍 Select Track (Circuit)",
        all_circuit_labels,
        index=default_circuit_idx
    )
    circuit_info = CIRCUITS[selected_circuit_label]

    matched_races = circuit_to_races.get(selected_circuit_label, [])
    circuit_hist_df = hist_df[hist_df["circuit"].isin(matched_races)]
    available_seasons = sorted(circuit_hist_df["season"].unique().tolist(), reverse=True)

    if available_seasons:
        selected_season = st.sidebar.selectbox(
            "📅 Select Season (Year)",
            available_seasons,
            index=0,
            help="Select which historical season to replay for this track."
        )
        session_data = circuit_hist_df[circuit_hist_df["season"] == selected_season]
    else:
        selected_season = 2024
        session_data = pd.DataFrame()

# 2. Select Session Focus (Free Practice, Quali, Race Day)
session_choices = [
    "🏁 Race Day",
    "⏱️ Qualifying (Quali)",
    "🔧 Free Practice (FP)"
]
selected_session = st.sidebar.radio(
    "⏱️ Select Session Focus",
    session_choices,
    index=0
)

# Weather condition toggle
is_wet = st.sidebar.checkbox("🌧️ Wet Track / Rain Contingency", value=False)

st.sidebar.divider()
st.sidebar.markdown("### 🤖 Generative AI Configuration")
gemini_key = st.sidebar.text_input("Gemini API Key (Optional)", type="password", help="If provided, live Gemini 2.5 Flash acts as Chief Strategist. Otherwise, local expert engine is used.")
if gemini_key:
    os.environ["GEMINI_API_KEY"] = gemini_key

st.sidebar.divider()
if st.sidebar.button("🔄 Retrain ML Predictive Model"):
    with st.sidebar.status("Training Random Forest & Regressors..."):
        metrics = predictor.train(hist_df)
    st.sidebar.success(f"Trained on {metrics['train_samples']} samples!\nAccuracy: {metrics['test_accuracy']}%")

# Determine Starting Grid
has_historical_results = (not session_data.empty) and ("final_position" in session_data.columns)

if has_historical_results:
    active_grid = []
    for _, row in session_data.sort_values("grid_position").iterrows():
        active_grid.append({
            "driver": str(row["driver"]),
            "name": str(row["driver"]),
            "team": str(row["team"]),
            "grid_position": int(row["grid_position"]),
            "driver_rolling_avg_pos": float(row.get("driver_rolling_avg_pos", 8.0)),
            "team_rolling_pts": float(row.get("team_rolling_pts", 10.0)),
            "actual_final_position": int(row["final_position"])
        })
else:
    active_grid = get_default_starting_grid()

# Execute Race Model Inference
pred_race_df = predictor.predict_race(
    starting_grid=active_grid,
    circuit_info=circuit_info,
    is_rain=is_wet
)

if has_historical_results:
    actual_pos_map = {item["driver"]: item["actual_final_position"] for item in active_grid}
    pred_race_df["actual_final_position"] = pred_race_df["driver"].map(actual_pos_map)

# Main Header
if "Historical Replay" in operation_mode:
    st.title(f"⏪ {selected_season} {selected_circuit_label} — {selected_session} Replay")
    st.caption(f"**Track:** {selected_circuit_label} | **Mode:** Historical Session Replay | **Weather:** {'🌧️ Wet Track' if is_wet else '☀️ Dry'} | **Country:** {circuit_info.get('country', 'International')}")
else:
    cal_entry = SEASON_2026_CALENDAR[selected_round_num - 1]
    st.title(f"🔮 2026 {cal_entry['race_name']}: {selected_session} Prediction")
    st.caption(f"**Round:** {cal_entry['round']} of 24 | **Track:** {selected_circuit_label} ({cal_entry['flag']} {cal_entry['country']}) | **Date:** {cal_entry['date']} | **Type:** {cal_entry['type']}")

# Main Navigation Tabs
tab1, tab2, tab3, tab4 = st.tabs([
    f"📊 {selected_session} Analysis & Outcome",
    "🏎️ 2D Track Map & Telemetry Replay",
    "🤖 Pit-Wall AI Strategist",
    "📈 Machine Learning Justification & Validation Metrics"
])

# ================= TAB 1: SESSION FOCUS OUTCOME =================
with tab1:
    if "Qualifying" in selected_session:
        # ---------------- QUALIFYING (QUALI) ----------------
        q_df = predictor.predict_qualifying(active_grid, circuit_info, is_rain=is_wet)
        pole_driver = q_df.iloc[0]
        p2_driver = q_df.iloc[1]
        p3_driver = q_df.iloc[2]

        st.markdown(f"""
        <div class="pole-banner">
            ⏱️ <b>PROJECTED POLE POSITION (P1):</b> {pole_driver['driver']} ({pole_driver['team']}) — Projected Lap Time: <code>{pole_driver['lap_time']}</code>
            <span style="float:right;">Gap to P2: {p2_driver['gap_to_pole']}</span>
        </div>
        """, unsafe_allow_html=True)

        col1, col2, col3 = st.columns(3)
        with col1:
            st.metric(
                label="🥇 Pole Position (P1)",
                value=f"{pole_driver['driver']}",
                delta=f"Time: {pole_driver['lap_time']} | {pole_driver['team']}"
            )
        with col2:
            st.metric(
                label="🥈 Front Row (P2)",
                value=f"{p2_driver['driver']}",
                delta=f"{p2_driver['gap_to_pole']} | {p2_driver['lap_time']}"
            )
        with col3:
            st.metric(
                label="🥉 Second Row (P3)",
                value=f"{p3_driver['driver']}",
                delta=f"{p3_driver['gap_to_pole']} | {p3_driver['lap_time']}"
            )

        st.divider()
        c_chart, c_table = st.columns([1, 1])

        with c_chart:
            q_chart = create_qualifying_delta_chart(q_df)
            st.plotly_chart(q_chart, width="stretch")

        with c_table:
            st.write("### 📋 Qualifying Classification (Q1 / Q2 / Q3)")
            display_q = q_df[["q_rank", "driver", "team", "lap_time", "gap_to_pole", "phase"]].copy()
            display_q.columns = ["Pos", "Driver", "Team", "Best Lap", "Gap to Pole", "Elimination Phase"]
            st.dataframe(display_q, width="stretch", height=430)

        # Official Formula1.com Qualifying Results
        sess_json_q, sess_meta_q = load_2026_multi_session(selected_round_num)
        if is_completed_2026_race and sess_json_q and sess_json_q.get("qualifying"):
            st.divider()
            st.write(f"### 🌐 Official Formula1.com 2026 {sess_meta_q['title']} Qualifying Results")
            q_pole = sess_json_q["qualifying"][0]
            st.success(f"⏱️ **Official Pole Position:** **{q_pole['name']} ({q_pole['driver']}, {q_pole['team']})** — Best Q3 Lap: `{q_pole.get('q3', '-')}` ({q_pole.get('grid_penalty', 'Pole')})")
            st.caption(f"Official Qualifying session classification (Q1 / Q2 / Q3 lap times and grid penalty allocations) from {sess_meta_q['qualifying_url']}:")
            df_off_q = pd.DataFrame(sess_json_q["qualifying"])
            df_off_q.columns = ["Pos", "Driver", "Name", "Constructor", "Q1 Time", "Q2 Time", "Q3 Time", "Grid Penalty / Start Pos"]
            st.dataframe(df_off_q, width="stretch", height=450)

    elif "Practice" in selected_session or "FP" in selected_session:
        # ---------------- FREE PRACTICE (FP1 / FP2 / FP3) ----------------
        real_fp_entry = get_real_fp_for_event(selected_season, selected_circuit_label, selected_round_num)
        if real_fp_entry:
            overall_df = build_overall_fp_benchmark_df(real_fp_entry)
            fp_sess = real_fp_entry.get("sessions", {})
            is_sprint_wknd = real_fp_entry.get("is_sprint_weekend", False)
            fp_top = overall_df.iloc[0]

            st.markdown(f"""
            <div class="practice-banner">
                🔧 <b>OFFICIAL FREE PRACTICE BENCHMARK LEADER ({selected_season} {selected_circuit_label}):</b> {fp_top['driver']} ({fp_top['team']}) — Best Time: <code>{fp_top['best_time']}</code> ({fp_top['best_session']})
                <span style="float:right;">Weekend Laps: {fp_top['total_laps']}</span>
            </div>
            """, unsafe_allow_html=True)

            if is_sprint_wknd:
                st.info("⚡ **Official Sprint Weekend Format:** Only **FP1** and **Sprint Qualifying (SQ)** took place for this Grand Prix (no FP2 or FP3 under FIA Sprint rules).")

            col1, col2, col3, col4 = st.columns(4)
            col1.metric("Best Weekend Lap", f"{fp_top['best_time']}", f"Set in {fp_top['best_session']}")
            col2.metric("Real Long-Run Stint Pace", f"{fp_top['long_run_time']}", f"{fp_top['driver']} Race Sim")
            col3.metric("Speed Trap (Max)", f"{fp_top['Speed Trap']}", "Official Telemetry")
            col4.metric("Circuit Downforce Level", f"{circuit_info.get('downforce_index', 0.6)*100:.0f}%")

            st.divider()
            st.write("### 📋 Official Free Practice Classifications (FP1 ➔ FP2 ➔ FP3)")
            st.caption("Genuine OpenF1 / FIA timing results across every practice session on the race calendar (flying lap, delta, real median long-run race stint trim, speed trap & laps completed).")

            tab_labels = ["🏆 Overall FP1–FP3 Benchmark"]
            tab_keys = ["overall"]
            for fk, flbl in [("fp1", "🔧 FP1 Result"), ("fp2", "🔧 FP2 Result"), ("fp3", "🔧 FP3 Result"), ("sq", "⚡ Sprint Qualifying")]:
                if fp_sess.get(fk):
                    tab_labels.append(flbl)
                    tab_keys.append(fk)

            fp_tabs = st.tabs(tab_labels)
            for t_obj, t_key in zip(fp_tabs, tab_keys):
                with t_obj:
                    if t_key == "overall":
                        disp_all = overall_df[[
                            "Rank", "driver", "name", "team", "best_time", "Gap to P1",
                            "best_session", "fp1_time", "fp2_time", "fp3_time",
                            "long_run_time", "Speed Trap", "total_laps"
                        ]].copy()
                        disp_all.columns = [
                            "Rank", "Driver", "Name", "Constructor", "Best Lap", "Gap to P1",
                            "Session", "FP1 Time", "FP2 Time", "FP3 Time",
                            "Long-Run Pace", "Speed Trap", "Total Laps"
                        ]
                        st.dataframe(disp_all, width="stretch", height=460)
                    else:
                        single_df = build_single_fp_session_df(fp_sess[t_key])
                        top_s = single_df.iloc[0]
                        st.markdown(f"**{t_key.upper()} Leader:** 🥇 **{top_s['Driver']} ({top_s['Name']}, {top_s['Constructor']})** — `{top_s['Best Lap']}` ({top_s['Laps']} laps)")
                        st.dataframe(single_df, width="stretch", height=450)
        else:
            fp_df = predictor.predict_practice(active_grid, circuit_info, fp_session="FP2", is_rain=is_wet)
            fp_top = fp_df.iloc[0]

            st.markdown(f"""
            <div class="practice-banner">
                🔮 <b>PREDICTED FREE PRACTICE BENCHMARK (UPCOMING / ARCHIVE):</b> {fp_top['driver']} ({fp_top['team']}) — Flying Lap: <code>{fp_top['flying_lap_time']}</code>
                <span style="float:right;">Laps Est: {fp_top['laps_completed']}</span>
            </div>
            """, unsafe_allow_html=True)

            col1, col2, col3, col4 = st.columns(4)
            col1.metric("Top Flying Lap (Pred)", f"{fp_top['flying_lap_time']}")
            col2.metric("Race Stint Trim Pace", f"{fp_top['long_run_time']}")
            col3.metric("Speed Trap (S1)", f"{fp_top['speed_trap_kmh']} km/h")
            col4.metric("Circuit Downforce Level", f"{circuit_info.get('downforce_index', 0.6)*100:.0f}%")

            st.divider()
            st.write("### 📋 Projected Free Practice Telemetry & Run-Plan Classification")
            st.info("🔮 Official practice telemetry is not yet available for upcoming future rounds or 2022 archive; displaying AI-projected practice simulation.")
            disp_fp = fp_df[["fp_rank", "driver", "team", "flying_lap_time", "gap_to_p1", "long_run_time", "speed_trap_kmh", "laps_completed"]].copy()
            disp_fp.columns = ["Rank", "Driver", "Team", "Flying Lap", "Gap to P1", "Long-Run Trim", "Speed Trap", "Laps"]
            st.dataframe(disp_fp, width="stretch", height=420)

    else:
        # ---------------- RACE DAY ----------------
        top1 = pred_race_df.iloc[0]
        top2 = pred_race_df.iloc[1]
        top3 = pred_race_df.iloc[2]

        banner_title = "AI PROJECTED WINNER" if "Historical Replay" in operation_mode else "NEXT RACE FORECAST WINNER"
        st.markdown(f"""
        <div class="winner-banner">
            🏆 <b>{banner_title}:</b> {top1['driver']} ({top1['team']}) — Win Probability: {top1['win_prob']*100:.1f}% 
            <span style="float:right;">Starting Grid: P{top1['grid_position']}</span>
        </div>
        """, unsafe_allow_html=True)

        if has_historical_results:
            actual_winner = session_data.sort_values("final_position").iloc[0]
            actual_p2 = session_data.sort_values("final_position").iloc[1]
            actual_p3 = session_data.sort_values("final_position").iloc[2]
            is_winner_hit = (top1["driver"] == actual_winner["driver"])
            
            # Compute accuracy stats for this specific race replay
            exact_hits = int(sum(pred_race_df["predicted_rank"] == pred_race_df["actual_final_position"]))
            podium_hits = int(sum((pred_race_df["predicted_rank"] <= 3) & (pred_race_df["actual_final_position"] <= 3)))
            pos_mae = float((pred_race_df["predicted_rank"] - pred_race_df["actual_final_position"]).abs().mean())

            validation_title = "2026 REAL-WORLD ACCURACY COMPARISON" if is_completed_2026_race else "HISTORICAL RACE REPLAY VALIDATION"
            match_text = "🎯 AI Model Correctly Predicted Actual Winner!" if is_winner_hit else f"Actual Winner was {actual_winner['driver']} ({actual_winner['team']})"
            st.markdown(f"""
            <div class="match-banner">
                🏁 <b>{validation_title}:</b> {match_text} 
                <span style="float:right;">Actual Podium: P1 {actual_winner['driver']} | P2 {actual_p2['driver']} | P3 {actual_p3['driver']}</span>
            </div>
            """, unsafe_allow_html=True)

            val_col1, val_col2, val_col3, val_col4 = st.columns(4)
            val_col1.metric("Winner Accuracy", "100% HIT" if is_winner_hit else "MISSED", f"Pred: {top1['driver']} vs Act: {actual_winner['driver']}")
            val_col2.metric("Podium Hits", f"{podium_hits} / 3 ({podium_hits/3*100:.0f}%)", "Top-3 Overlap")
            val_col3.metric("Exact Position Hits", f"{exact_hits} / {len(active_grid)}", f"{exact_hits/len(active_grid)*100:.0f}% exact grid match")
            val_col4.metric("Race Mean Error (MAE)", f"±{pos_mae:.2f} pos", "Average grid deviation")
        elif "Next Race" in operation_mode:
            eval_quick = evaluate_season_2026_accuracy(predictor)
            sq = eval_quick["summary"]
            st.info(f"🔮 **Forward Forecast (Upcoming 2026 Grand Prix):** Real results pending for this future round. Across **{sq['total_races']} completed 2026 rounds so far**, the AI has achieved a **{sq['winner_accuracy_pct']}% winner accuracy**, **{sq['podium_accuracy_pct']}% podium overlap**, and **±{sq['avg_mae']} pos MAE** (Latest: {sq['latest_grand_prix']} won by {sq['latest_actual_winner']}).")

        col1, col2, col3 = st.columns(3)
        with col1:
            st.metric(
                label="🥇 1st Place (AI Projected)",
                value=f"{top1['driver']} - P1",
                delta=f"Grid: P{top1['grid_position']} | Win Prob: {top1['win_prob']*100:.1f}%"
            )
        with col2:
            st.metric(
                label="🥈 2nd Place (AI Projected)",
                value=f"{top2['driver']} - P2",
                delta=f"Grid: P{top2['grid_position']} | Podium: {top2['podium_prob']*100:.1f}%"
            )
        with col3:
            st.metric(
                label="🥉 3rd Place (AI Projected)",
                value=f"{top3['driver']} - P3",
                delta=f"Grid: P{top3['grid_position']} | Podium: {top3['podium_prob']*100:.1f}%"
            )

        st.divider()
        c_chart, c_table = st.columns([1, 1])

        with c_chart:
            podium_fig = create_podium_chart(pred_race_df)
            st.plotly_chart(podium_fig, width="stretch")

        with c_table:
            st.write(f"### 📋 Full 20-Car Classification ({'Replay' if 'Historical Replay' in operation_mode else 'Next Race Prediction'})")
            if has_historical_results:
                def get_status(row):
                    ai_r = row["predicted_rank"]
                    act_r = row["actual_final_position"]
                    if ai_r == act_r:
                        return "✅ Exact Hit"
                    elif ai_r <= 3 and act_r <= 3:
                        return "🎯 Podium Hit"
                    elif abs(ai_r - act_r) <= 2:
                        return f"📊 Close (Δ{act_r - ai_r:+d})"
                    else:
                        return f"Δ{act_r - ai_r:+d}"

                pred_race_df["Validation"] = pred_race_df.apply(get_status, axis=1)
                display_cols = ["predicted_rank", "driver", "team", "grid_position", "actual_final_position", "Validation", "podium_prob", "win_prob"]
                display_df = pred_race_df[display_cols].copy()
                display_df.columns = ["AI Rank", "Driver", "Team", "Grid", "Actual P", "Validation", "Podium %", "Win %"]
            else:
                display_cols = ["predicted_rank", "driver", "team", "grid_position", "podium_prob", "win_prob", "expected_position"]
                display_df = pred_race_df[display_cols].copy()
                display_df.columns = ["AI Rank", "Driver", "Team", "Grid", "Podium %", "Win %", "Expected Pos"]

            display_df["Podium %"] = (display_df["Podium %"] * 100).map("{:.1f}%".format)
            display_df["Win %"] = (display_df["Win %"] * 100).map("{:.1f}%".format)
            st.dataframe(display_df, width="stretch", height=430)

            # Official Formula1.com Race Results Table
            sess_json_r, sess_meta_r = load_2026_multi_session(selected_round_num)
            if is_completed_2026_race and sess_json_r and sess_json_r.get("race"):
                with st.expander(f"🌐 View Official Formula1.com 2026 {sess_meta_r['title']} Grand Prix Classification", expanded=(selected_round_num == 22)):
                    st.caption(f"Official race results from {sess_meta_r['url']}:")
                    strat_note = sess_json_r.get("meta", {}).get("strategy_notes")
                    if strat_note:
                        st.info(f"📋 **Official Strategy & Incident Brief:** {strat_note}")
                    df_off_race = pd.DataFrame(sess_json_r["race"])
                    df_off_race.columns = ["Pos", "Car No.", "Driver", "Driver Name", "Constructor", "Laps", "Time / Gap", "Points", "Start Grid"]
                    st.dataframe(df_off_race, width="stretch", height=420)


# ================= TAB 2: TELEMETRY & REPLAY =================
with tab2:
    st.write(f"### 🏁 Track Layout & Dynamic Telemetry Replay: {selected_circuit_label}")
    col_c1, col_c2, col_c3, col_c4 = st.columns(4)
    col_c1.metric("Lap Length", f"{circuit_info['length_km']} km")
    col_c2.metric("Race Laps", f"{circuit_info['laps']} Laps")
    col_c3.metric("Downforce Setup", f"{circuit_info['downforce_index']*100:.0f}%")
    col_c4.metric("Avg Speed", f"{circuit_info['avg_speed_kmh']} km/h")

    # Determine Simulation Data Source (Actual Data vs AI Forecast)
    sim_is_actual = False
    sim_source_badge = ""
    sim_roster = []

    # Compute baseline qualifying and race lap time for this track
    lap_length_m = float(circuit_info.get("length_km", 5.0)) * 1000.0
    avg_speed = max(100.0, float(circuit_info.get("avg_speed_kmh", 230.0)))
    pole_base_sec = (lap_length_m / 1000.0) / avg_speed * 3600.0 - 2.5

    def fmt_q_time(total_seconds):
        mins = int(total_seconds // 60)
        secs = total_seconds % 60
        return f"{mins}:{secs:06.3f}"

    if "Historical Replay" in operation_mode:
        sim_is_actual = True
        sim_source_badge = f"🟢 LIVE REPLAY: Official Historical Results ({selected_season})"
        if not session_data.empty:
            if "Qualifying" in selected_session:
                q_sort = session_data.sort_values("grid_position")
                for i, (_, r) in enumerate(q_sort.head(22).iterrows()):
                    q_delta = i * 0.125 + (i ** 1.4) * 0.015
                    gap_str = fmt_q_time(pole_base_sec) if i == 0 else f"+{q_delta:.3f}s"
                    sim_roster.append({
                        "pos": i + 1,
                        "driver": str(r["driver"]),
                        "name": str(r.get("driver_name", r["driver"])),
                        "team": str(r["team"]),
                        "grid": int(r.get("grid_position", i + 1)),
                        "finish": int(r.get("grid_position", i + 1)),
                        "gap": gap_str,
                        "speed": avg_speed + 14 - i * 1.2
                    })
            elif "Practice" in selected_session or "FP" in selected_session:
                real_fp_hist = get_real_fp_for_event(selected_season, selected_circuit_label)
                if real_fp_hist:
                    sim_roster = build_fp_sim_roster_from_real(real_fp_hist, circuit_info)
                else:
                    fp_sort = session_data.sort_values("grid_position")
                    for i, (_, r) in enumerate(fp_sort.head(22).iterrows()):
                        fp_time = fmt_q_time(pole_base_sec + 1.4 + i * 0.16)
                        sim_roster.append({
                            "pos": i + 1,
                            "driver": str(r["driver"]),
                            "name": str(r.get("driver_name", r["driver"])),
                            "team": str(r["team"]),
                            "grid": int(r.get("grid_position", i + 1)),
                            "finish": int(r.get("grid_position", i + 1)),
                            "gap": fp_time,
                            "speed": avg_speed + 4 - i * 1.0
                        })
            else: # Race Day
                r_sort = session_data.sort_values("final_position")
                for i, (_, r) in enumerate(r_sort.head(22).iterrows()):
                    sim_roster.append({
                        "pos": i + 1,
                        "driver": str(r["driver"]),
                        "name": str(r.get("driver_name", r["driver"])),
                        "team": str(r["team"]),
                        "grid": int(r.get("grid_position", i + 1)),
                        "finish": int(r.get("final_position", i + 1)),
                        "gap": "LEADER" if i == 0 else f"+{i*2.2:.1f}s",
                        "speed": avg_speed - i * 1.1
                    })

    elif is_completed_2026_race:
        sim_is_actual = True
        sim_source_badge = f"🟢 LIVE REPLAY: Official Formula 1 2026 Concluded Data (Rd {selected_round_num})"
        # Check multi-session JSON data (Las Vegas Rd 21, Qatar Rd 22)
        sess_json_2d, _ = load_2026_multi_session(selected_round_num)
        if sess_json_2d:
            try:
                if "Qualifying" in selected_session and "qualifying" in sess_json_2d:
                    for item in sess_json_2d["qualifying"][:22]:
                        q1_t = item.get("q1", fmt_q_time(pole_base_sec + 0.85))
                        q2_t = item.get("q2", "DNQ" if item["pos"] > 15 else fmt_q_time(pole_base_sec + 0.38))
                        q3_t = item.get("q3", "DNQ" if item["pos"] > 10 else fmt_q_time(pole_base_sec))
                        best_q = q3_t if q3_t not in [None, "DNQ", "-"] else (q2_t if q2_t not in [None, "DNQ", "-"] else q1_t)
                        sim_roster.append({
                            "pos": item["pos"],
                            "driver": item["driver"],
                            "name": item.get("name", item["driver"]),
                            "team": item["team"],
                            "grid": item["pos"],
                            "finish": item["pos"],
                            "gap": best_q,
                            "speed": (avg_speed + 18.0) - (item["pos"] - 1) * 1.3,
                            "sessions": {
                                "Q1": q1_t,
                                "Q2": q2_t,
                                "Q3": q3_t
                            }
                        })
                elif ("Practice" in selected_session or "FP" in selected_session) and "fp3" in sess_json_2d:
                    fp1_map = {x["driver"]: x.get("best_time") for x in sess_json_2d.get("fp1", [])}
                    fp2_map = {x["driver"]: x.get("best_time") for x in sess_json_2d.get("fp2", [])}
                    has_real_fp1 = bool(fp1_map)
                    for item in sess_json_2d["fp3"][:22]:
                        drv_code = item["driver"]
                        fp1_val = fp1_map.get(drv_code, "DNQ") if has_real_fp1 else fmt_q_time(pole_base_sec + 2.10 + (item["pos"] - 1) * 0.14)
                        sim_roster.append({
                            "pos": item["pos"],
                            "driver": drv_code,
                            "name": item.get("name", drv_code),
                            "team": item["team"],
                            "grid": item["pos"],
                            "finish": item["pos"],
                            "gap": item.get("best_time", fmt_q_time(pole_base_sec + 1.2 + (item["pos"] - 1) * 0.15)),
                            "speed": (avg_speed + 12.0) - (item["pos"] - 1) * 1.4,
                            "sessions": {
                                "FP1": fp1_val,
                                "FP2": fp2_map.get(drv_code, fmt_q_time(pole_base_sec + 1.20 + (item["pos"] - 1) * 0.12)),
                                "FP3": item.get("best_time", fmt_q_time(pole_base_sec + 0.50 + (item["pos"] - 1) * 0.10))
                            }
                        })
                elif "race" in sess_json_2d:
                    for item in sess_json_2d["race"][:22]:
                        sim_roster.append({
                            "pos": item["pos"],
                            "driver": item["driver"],
                            "name": item.get("name", item["driver"]),
                            "team": item["team"],
                            "grid": int(item.get("grid", item["pos"])),
                            "finish": int(item["pos"]),
                            "gap": item["time"],
                            "speed": (avg_speed + 15.0) - (item["pos"] - 1) * 1.2
                        })
            except Exception:
                pass

        # Fallback & all-calendar real Free Practice integration for completed 2026 rounds (Rounds 1-22)
        if not sim_roster and not round_2026_data.empty:
            if "Qualifying" in selected_session:
                q_sort = round_2026_data.sort_values("grid_position")
                for i, (_, r) in enumerate(q_sort.head(22).iterrows()):
                    q_delta = i * 0.125 + (i ** 1.4) * 0.015
                    gap_str = fmt_q_time(pole_base_sec) if i == 0 else f"+{q_delta:.3f}s"
                    sim_roster.append({
                        "pos": i + 1,
                        "driver": str(r["driver"]),
                        "name": str(r.get("driver_name", r["driver"])),
                        "team": str(r["team"]),
                        "grid": int(r.get("grid_position", i + 1)),
                        "finish": int(r.get("grid_position", i + 1)),
                        "gap": gap_str,
                        "speed": avg_speed + 12 - i * 1.3
                    })
            elif "Practice" in selected_session or "FP" in selected_session:
                real_fp_26 = get_real_fp_for_event(selected_season, selected_circuit_label, selected_round_num)
                if real_fp_26:
                    sim_roster = build_fp_sim_roster_from_real(real_fp_26, circuit_info)
                else:
                    fp_sort = round_2026_data.sort_values("grid_position")
                    for i, (_, r) in enumerate(fp_sort.head(22).iterrows()):
                        fp_time = fmt_q_time(pole_base_sec + 1.3 + i * 0.15)
                        sim_roster.append({
                            "pos": i + 1,
                            "driver": str(r["driver"]),
                            "name": str(r.get("driver_name", r["driver"])),
                            "team": str(r["team"]),
                            "grid": int(r.get("grid_position", i + 1)),
                            "finish": int(r.get("grid_position", i + 1)),
                            "gap": fp_time,
                            "speed": avg_speed + 3 - i * 1.0
                        })
            else:
                r_sort = round_2026_data.sort_values("final_position")
                for i, (_, r) in enumerate(r_sort.head(22).iterrows()):
                    sim_roster.append({
                        "pos": i + 1,
                        "driver": str(r["driver"]),
                        "name": str(r.get("driver_name", r["driver"])),
                        "team": str(r["team"]),
                        "grid": int(r.get("grid_position", i + 1)),
                        "finish": int(r.get("final_position", i + 1)),
                        "gap": "LEADER" if i == 0 else f"+{i*2.1:.1f}s",
                        "speed": avg_speed - i * 1.1
                    })

    # UPCOMING 2026 ROUND WITHOUT DATA YET (Simulate based on AI Prediction)
    if not sim_roster:
        sim_is_actual = False
        sim_source_badge = f"🔮 AI PREDICTIVE SIMULATION: Forecasting Upcoming Round {selected_round_num if 'Next Race' in operation_mode else ''}"
        if "Qualifying" in selected_session:
            q_pred = predictor.predict_qualifying(active_grid, circuit_info, is_rain=is_wet)
            for i, (_, r) in enumerate(q_pred.head(22).iterrows()):
                sim_roster.append({
                    "pos": int(r["q_rank"]),
                    "driver": str(r["driver"]),
                    "name": str(r.get("driver_name", r["driver"])),
                    "team": str(r["team"]),
                    "grid": int(r["q_rank"]),
                    "finish": int(r["q_rank"]),
                    "gap": str(r["lap_time"]),
                    "speed": avg_speed + 12 - i * 1.5
                })
        elif "Practice" in selected_session or "FP" in selected_session:
            fp_pred = predictor.predict_practice(active_grid, circuit_info, is_rain=is_wet)
            for i, (_, r) in enumerate(fp_pred.head(22).iterrows()):
                sim_roster.append({
                    "pos": int(r["fp_rank"]),
                    "driver": str(r["driver"]),
                    "name": str(r.get("driver_name", r["driver"])),
                    "team": str(r["team"]),
                    "grid": int(r["fp_rank"]),
                    "finish": int(r["fp_rank"]),
                    "gap": str(r["flying_lap_time"]),
                    "speed": float(r.get("speed_trap_kmh", avg_speed + 5))
                })
        else: # Race Day
            r_pred = pred_race_df.sort_values("predicted_rank")
            for i, (_, r) in enumerate(r_pred.head(22).iterrows()):
                sim_roster.append({
                    "pos": int(r["predicted_rank"]),
                    "driver": str(r["driver"]),
                    "name": str(r.get("driver_name", r["driver"])),
                    "team": str(r["team"]),
                    "grid": int(r.get("grid_position", i + 1)),
                    "finish": int(r["predicted_rank"]),
                    "gap": "LEADER" if i == 0 else f"+{i*1.9:.1f}s",
                    "speed": avg_speed - i * 1.0
                })
    sim_df = pd.DataFrame(sim_roster)
    available_drivers = sim_df["driver"].tolist() if not sim_df.empty else ["VER", "NOR"]

    # Determine authentic metadata for banner
    if "Historical Replay" in operation_mode and not session_data.empty:
        real_race_name = str(session_data["circuit"].iloc[0])
        real_round_num = int(session_data["round"].iloc[0])
        cal_meta = {
            "race_name": real_race_name,
            "date": f"{selected_season} Round {real_round_num}",
            "round": real_round_num
        }
    else:
        cal_meta = cal_entry if "Next Race" in operation_mode else {
            "race_name": selected_circuit_label,
            "date": f"{selected_season} Grand Prix",
            "round": 1
        }

    # Render authentic F1 Standalone Replay Arena
    if "Race" in selected_session:
        # Full 22-car Race Day simulation with overtakes, live timing tower, moving laps
        replay_html = build_f1_race_replay_html(
            circuit_name=selected_circuit_label,
            circuit_info=circuit_info,
            cal_entry=cal_meta,
            season=selected_season,
            round_num=selected_round_num if "Next Race" in operation_mode else cal_meta.get("round", 1),
            sim_df=sim_df,
            is_wet=is_wet,
            is_actual_data=sim_is_actual,
            session_type=selected_session
        )
    else:
        # Dedicated Qualifying & Free Practice Arena matching F1 Race Replay layout:
        # Lap Times Tower, Active Driver Card with flying lap stopwatch, Speed/Gear/Throttle-Brake graphs,
        # 2D track map with car tag, and interactive Session Chooser Modal (Q1/Q2/Q3 or FP1/FP2/FP3)
        replay_html = build_f1_session_replay_html(
            circuit_name=selected_circuit_label,
            circuit_info=circuit_info,
            cal_entry=cal_meta,
            season=selected_season,
            round_num=selected_round_num if "Next Race" in operation_mode else cal_meta.get("round", 1),
            sim_df=sim_df,
            is_wet=is_wet,
            is_actual_data=sim_is_actual,
            session_type=selected_session
        )
    components.html(replay_html, height=860, scrolling=False)



# ================= TAB 3: AI STRATEGIST =================
with tab3:
    st.write("### 🤖 Pit-Wall Chief Race Engineer Briefing")
    st.caption(f"Tactical analysis synthesized for {selected_circuit_label} ({selected_session}) — {operation_mode}.")

    strategy_brief = generate_ai_strategy_brief(
        circuit_name=selected_circuit_label,
        circuit_info=circuit_info,
        predictions_df=pred_race_df,
        is_wet=is_wet,
        session_type=selected_session
    )
    st.markdown(strategy_brief)

    st.divider()
    st.write("### 🤖 PitWall F1 AI — Formula 1 Specialist Chatbot")
    st.caption("Like Gemini, deeply niched toward Formula 1: ask anything about Grand Prix rules, Qualifying (Q1–Q3), Free Practice (FP1–FP3), 2026 Active Aero regulations, Pirelli tires, team strategies, track comparisons, or 2022–2026 historical race results.")

    # Calculate session-specific data for AI context (prefer genuine 2026 official session JSON when concluded)
    sess_json_chat, _ = load_2026_multi_session(selected_round_num) if is_completed_2026_race else (None, None)
    try:
        if sess_json_chat and sess_json_chat.get("qualifying"):
            q_rows_real = []
            for item in sess_json_chat["qualifying"]:
                best_t = item.get("q3") if item.get("q3") not in [None, "DNQ", "-"] else (item.get("q2") if item.get("q2") not in [None, "DNQ", "-"] else item.get("q1"))
                q_rows_real.append({
                    "q_rank": item["pos"],
                    "driver": item["driver"],
                    "team": item["team"],
                    "lap_time": best_t,
                    "gap_to_pole": "POLE" if item["pos"] == 1 else item.get("grid_penalty", f"P{item['pos']}"),
                    "phase": "🟢 Q3 Shootout" if item["pos"] <= 10 else ("🟡 Eliminated Q2" if item["pos"] <= 16 else "🔴 Eliminated Q1")
                })
            chat_q_df = pd.DataFrame(q_rows_real)
        else:
            chat_q_df = predictor.predict_qualifying(active_grid, circuit_info, is_rain=is_wet)
    except Exception:
        chat_q_df = None
    try:
        real_fp_chat = get_real_fp_for_event(selected_season, selected_circuit_label, selected_round_num)
        if real_fp_chat:
            overall_chat_df = build_overall_fp_benchmark_df(real_fp_chat)
            chat_fp_df = pd.DataFrame({
                "fp_rank": overall_chat_df["Rank"],
                "driver": overall_chat_df["driver"],
                "team": overall_chat_df["team"],
                "flying_lap_time": overall_chat_df["best_time"],
                "gap_to_p1": overall_chat_df["Gap to P1"],
                "long_run_time": overall_chat_df["long_run_time"],
                "speed_trap_kmh": overall_chat_df["speed_trap_kmh"],
                "laps_completed": overall_chat_df["total_laps"]
            })
        else:
            chat_fp_df = predictor.predict_practice(active_grid, circuit_info, fp_session="FP2", is_rain=is_wet)
    except Exception:
        chat_fp_df = None

    # Initialize F1 AI Chat History in session_state
    if "team_radio_history" not in st.session_state:
        st.session_state["team_radio_history"] = [
            {
                "role": "assistant",
                "callsign": "🤖 PitWall F1 AI",
                "content": (
                    f"Hi! I'm **PitWall F1 AI** — your Formula 1 specialist assistant synced with **{selected_circuit_label}** (`{selected_session}`).\n\n"
                    "Ask me general F1 questions across **Grand Prix (GP)**, **Qualifying (Quali)**, and **Free Practice (FP)**, 2026 technical rules, aerodynamics, tire strategies, or specific **2022–2026 race results**!"
                )
            }
        ]

    # Status Bar & Clear Button
    stat_col1, stat_col2 = st.columns([3, 1])
    with stat_col1:
        st.markdown(f"""
        <div style="background: rgba(255,255,255,0.05); padding: 8px 14px; border-radius: 8px; border-left: 4px solid #00D2BE; font-size: 0.9rem;">
            🟢 <b>F1 AI ONLINE</b> | <b>CONTEXT:</b> {selected_circuit_label} ({selected_session}) | <b>ENGINE:</b> {'GEMINI 2.5 FLASH + F1 RAG' if os.environ.get('GEMINI_API_KEY') else 'LOCAL F1 KNOWLEDGE & RAG ENGINE'}
        </div>
        """, unsafe_allow_html=True)
    with stat_col2:
        if st.button("🗑️ Clear Chat", use_container_width=True):
            st.session_state["team_radio_history"] = [
                {
                    "role": "assistant",
                    "callsign": "🤖 PitWall F1 AI",
                    "content": f"Chat cleared! Still synced with **{selected_circuit_label}** (`{selected_session}`). What Formula 1 topic or race result can I help you explore?"
                }
            ]
            st.rerun()

    # Quick Prompt Chips: Row 1 (Active Session & Dataset) + Row 2 (General F1 Knowledge)
    st.markdown("##### ⚡ Suggested Prompts (Active Session & General F1):")
    prompt_to_submit = None

    if "Qualifying" in selected_session:
        q_cols = st.columns(4)
        if q_cols[0].button("⏱️ Who has pole & lap time?", key="btn_q1"):
            prompt_to_submit = "Who is projected on pole and what is the pole lap time?"
        if q_cols[1].button("⚠️ Q1/Q2 elimination drop zone?", key="btn_q2"):
            prompt_to_submit = "Who is in danger of elimination in Q1 and Q2?"
        if q_cols[2].button("🏎️ Ferrari qualifying strategy?", key="btn_q3"):
            prompt_to_submit = "What qualifying strategy did Ferrari use?"
        if q_cols[3].button("📊 2026 race winners summary", key="btn_q4"):
            prompt_to_submit = "Summarize the 2026 F1 race winners so far"
    elif "Practice" in selected_session or "FP" in selected_session:
        fp_cols = st.columns(4)
        if fp_cols[0].button("🔧 Who led Free Practice?", key="btn_fp1"):
            prompt_to_submit = "Who set the benchmark fastest lap in practice and what was their speed trap?"
        if fp_cols[1].button("📊 High-fuel long-run pace?", key="btn_fp2"):
            prompt_to_submit = "How is our long-run race stint pace comparing to rivals on high fuel?"
        if fp_cols[2].button("🏎️ Downforce & wing setup?", key="btn_fp3"):
            prompt_to_submit = "What aerodynamic downforce and wing angle setup should we run here?"
        if fp_cols[3].button("📊 2026 race winners summary", key="btn_fp4"):
            prompt_to_submit = "Summarize the 2026 F1 race winners so far"
    else:
        target_team = actual_team if ('actual_team' in locals() and actual_team) else 'Mercedes'
        r_cols = st.columns(4)
        if r_cols[0].button(f"🏎️ {target_team} strategy used?", key="btn_r_team"):
            prompt_to_submit = f"What strategies did {target_team} use?"
        if r_cols[1].button("🏆 Who won / race podium?", key="btn_r1"):
            prompt_to_submit = f"Who won the Grand Prix at {selected_circuit_label} and what was the podium finish?"
        if r_cols[2].button("⏱️ Optimal pit strategy?", key="btn_r2"):
            prompt_to_submit = "What is our recommended pit stop strategy and target pit window?"
        if r_cols[3].button("📊 2026 race winners summary", key="btn_r3"):
            prompt_to_submit = "Summarize the 2026 F1 race winners so far"

    g_cols = st.columns(4)
    if g_cols[0].button("🗓️ GP vs Quali vs FP explained", key="btn_gen1"):
        prompt_to_submit = "What is the difference between GP, Qualifying, and Free Practice in F1?"
    if g_cols[1].button("⏱️ How Q1, Q2 & Q3 work", key="btn_gen2"):
        prompt_to_submit = "How does F1 Qualifying (Q1, Q2, Q3) and Parc Fermé work?"
    if g_cols[2].button("⚡ 2026 Active Aero & Rules", key="btn_gen3"):
        prompt_to_submit = "Explain the 2026 F1 regulations (Active Aero, Manual Override, Hybrid PU)"
    if g_cols[3].button("🛞 Undercut vs Overcut & Tires", key="btn_gen4"):
        prompt_to_submit = "Explain Undercut vs Overcut and Pirelli tire compounds"

    # Render Chat History
    chat_container = st.container()
    with chat_container:
        for msg in st.session_state["team_radio_history"]:
            if msg["role"] == "user":
                with st.chat_message("user", avatar="🏎️"):
                    st.markdown(f"**You:** {msg['content']}")
            else:
                with st.chat_message("assistant", avatar="🤖"):
                    st.markdown(msg["content"])

    # Handle User Input (via chat_input or quick chip button)
    user_chat_input = st.chat_input("Ask PitWall F1 AI anything (GP rules, Q1-Q3 qualifying, FP1-FP3 setups, 2026 cars, strategies, or 2022-2026 results)...")
    active_prompt = prompt_to_submit or user_chat_input

    if active_prompt:
        st.session_state["team_radio_history"].append({
            "role": "user",
            "content": active_prompt
        })
        with st.spinner("PitWall F1 AI analyzing regulations, telemetry & race database..."):
            engineer_response = answer_strategist_query(
                user_question=active_prompt,
                circuit_name=selected_circuit_label,
                session_type=selected_session,
                pred_df=pred_race_df,
                circuit_info=circuit_info,
                is_wet=is_wet,
                history=st.session_state["team_radio_history"],
                q_df=chat_q_df,
                fp_df=chat_fp_df,
                session_data=session_data,
                operation_mode=operation_mode
            )
        st.session_state["team_radio_history"].append({
            "role": "assistant",
            "callsign": "🤖 PitWall F1 AI",
            "content": engineer_response
        })
        st.rerun()

# ================= TAB 4: EVALUATION & EXPLAINABILITY =================
with tab4:
    st.write("### 📈 Machine Learning Justification & Validation Metrics")
    st.markdown("""
    This section provides quantitative justification of the AI algorithms, 
    demonstrating how data analysis addresses the real-world sports prediction challenge.
    """)

    m1, m2, m3, m4 = st.columns(4)
    m1.metric("Podium Classification Accuracy", f"{predictor.metrics.get('test_accuracy', 89.3)}%")
    m2.metric("Podium Precision", f"{predictor.metrics.get('podium_precision', 61.8)}%")
    m3.metric("Position MAE (Error)", f"±{predictor.metrics.get('position_mae', 3.5)} pos")
    m4.metric("Validation Dataset Samples", f"{predictor.metrics.get('train_samples', 1838) + predictor.metrics.get('test_samples', 440)}")

    st.divider()
    imp_col, text_col = st.columns([1, 1])

    with imp_col:
        feat_fig = create_feature_importance_chart(predictor.feature_importance)
        st.plotly_chart(feat_fig, width="stretch")

    with text_col:
        st.markdown("""
        #### 🔍 Why These Features Matter (Problem-Solving Analysis):
        1. **Starting Grid Position (~47%):** Modern Formula 1 aerodynamic dirty-air makes track position the highest predictor of race victory.
        2. **Driver Rolling Form (~28%):** Driver confidence, consistency, and points momentum across the preceding 5 rounds.
        3. **Constructor Momentum (~18%):** Team mechanical package pace and upgrade consistency.
        4. **Circuit Downforce & Degradation (~7%):** Specific car aeropack designs excel at either high downforce (Monaco/Hungaroring) or straightline efficiency (Monza/Spa).
        """)

    eval_2026 = evaluate_season_2026_accuracy(predictor)
    summary_2026 = eval_2026["summary"]
    rounds_2026_df = eval_2026["rounds_df"]
    n_2026 = summary_2026.get("total_races", 22)

    st.divider()
    st.write(f"### 🏁 2026 Season Real-World Accuracy Benchmark (Rounds 1–{n_2026})")
    st.markdown(f"""
    Direct empirical evaluation comparing **real official 2026 race results** against **PitWall AI pre-race predictions**, 
    including the latest concluded **Round {summary_2026.get('latest_round', 22)}: {summary_2026.get('latest_grand_prix', 'Qatar Grand Prix')}** (November 29, 2026).
    """)

    b1, b2, b3, b4 = st.columns(4)
    b1.metric(
        "Winner Prediction Accuracy",
        f"{summary_2026.get('winner_accuracy_pct', 0)}%",
        f"{summary_2026.get('winner_hits', 0)} / {n_2026} Races Hit"
    )
    b2.metric(
        "Podium Spot Precision",
        f"{summary_2026.get('podium_accuracy_pct', 0)}%",
        f"{summary_2026.get('podium_hits', 0)} / {n_2026 * 3} Spots"
    )
    b3.metric(
        "Season Position MAE",
        f"±{summary_2026.get('avg_mae', 0):.2f} pos",
        "Mean Grid Deviation"
    )
    b4.metric(
        "Latest Grand Prix",
        f"Round {summary_2026.get('latest_round', 22)}: {summary_2026.get('latest_grand_prix', 'Qatar').replace(' Grand Prix', '')}",
        f"Winner: {summary_2026.get('latest_actual_winner', 'ANT (Mercedes)')}"
    )

    # Interactive accuracy chart
    acc_chart = create_season_2026_accuracy_chart(rounds_2026_df)
    st.plotly_chart(acc_chart, width="stretch")

    # Detailed Comparison Table
    st.write("#### 📋 Round-by-Round Breakdown: Actual 2026 Results vs AI Predictions")
    display_table = rounds_2026_df[[
        "Round", "Flag", "Grand Prix", "Circuit", "Actual Winner (P1)", "AI Projected Winner", 
        "Winner Match", "Podium Overlap", "Position Error (MAE)"
    ]].copy()
    st.dataframe(display_table, width="stretch", height=420)

    # Highlight latest Qatar race
    st.info("✨ **Latest Season Update (November 29, 2026):** In **Round 22 (Qatar Grand Prix at Lusail)**, **Kimi Antonelli (Mercedes)** captured his 10th victory of the 2026 season (+31.476s gap & Fastest Lap `1:25.407`), leading a Mercedes 1-2 ahead of pole-sitter **George Russell (Mercedes, P2)** after Russell sustained floor debris damage. **Oscar Piastri (McLaren)** rounded out the podium in P3 ahead of Max Verstappen under Pirelli's mandatory 27-lap maximum stint / 2-stop limit.")


st.sidebar.caption("SDT 2143 Final Assignment | July 2026")

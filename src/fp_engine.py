"""
Official Free Practice (FP1, FP2, FP3 & Sprint Qualifying) Data Engine.
Serves genuine OpenF1 telemetry classifications across all 2023-2026 calendar events.
"""
import os
import json
import pandas as pd

DATA_DIR = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "data"))
CACHE_FILE = os.path.join(DATA_DIR, "real_practice_cache.json")

_CACHED_DATA = None
_CACHED_MTIME = 0


def load_real_practice_cache() -> dict:
    """Loads and mtime-caches data/real_practice_cache.json."""
    global _CACHED_DATA, _CACHED_MTIME
    if not os.path.exists(CACHE_FILE):
        return {"by_round": {}, "by_circuit_year": {}}
    try:
        mtime = os.path.getmtime(CACHE_FILE)
        if _CACHED_DATA is None or mtime != _CACHED_MTIME:
            with open(CACHE_FILE, "r", encoding="utf-8") as f:
                _CACHED_DATA = json.load(f)
            _CACHED_MTIME = mtime
        return _CACHED_DATA
    except Exception:
        return {"by_round": {}, "by_circuit_year": {}}


def get_real_fp_for_event(season: int, circuit_label: str, round_num: int = None) -> dict:
    """
    Retrieves real FP1/FP2/FP3/SQ classifications for the given season, circuit, and round.
    Returns dict with keys 'sessions', 'is_sprint_weekend', 'location', or None if unavailable.
    """
    cache = load_real_practice_cache()
    by_round = cache.get("by_round", {})
    by_cy = cache.get("by_circuit_year", {})

    if round_num is not None and int(season) == 2026:
        r_key = f"2026_{int(round_num)}"
        if r_key in by_round and by_round[r_key].get("sessions"):
            return by_round[r_key]

    cy_key = f"{int(season)}|{circuit_label}"
    if cy_key in by_cy and by_cy[cy_key].get("sessions"):
        return by_cy[cy_key]

    return None


def _fmt_sec(dur: float) -> str:
    mins = int(dur // 60)
    secs = dur % 60
    return f"{mins}:{secs:06.3f}"


def build_overall_fp_benchmark_df(fp_entry: dict) -> pd.DataFrame:
    """
    Combines FP1, FP2, and FP3 into an accurate Overall Weekend Practice Benchmark DataFrame.
    Tracks each driver's best time across all sessions, exact FP1/FP2/FP3 times,
    best median long-run pace, top speed trap, and total laps logged.
    """
    sessions = fp_entry.get("sessions", {})
    fp_keys = [k for k in ["fp1", "fp2", "fp3"] if sessions.get(k)]
    if not fp_keys:
        return pd.DataFrame()

    drivers_agg = {}
    for sk in fp_keys:
        s_label = sk.upper()
        for row in sessions[sk]:
            drv = row["driver"]
            sec = float(row.get("best_sec", 999.0))
            if drv not in drivers_agg:
                drivers_agg[drv] = {
                    "driver": drv,
                    "name": row.get("name", drv),
                    "team": row.get("team", "F1 Team"),
                    "best_sec": sec,
                    "best_time": row["best_time"],
                    "best_session": s_label,
                    "fp1_time": "—",
                    "fp2_time": "—",
                    "fp3_time": "—",
                    "long_run_sec": 999.0,
                    "long_run_time": row.get("long_run_time", "—"),
                    "speed_trap_kmh": 0.0,
                    "total_laps": 0,
                }
            rec = drivers_agg[drv]
            rec[f"{sk}_time"] = row["best_time"]
            rec["total_laps"] += int(row.get("laps", 0))

            if sec < rec["best_sec"]:
                rec["best_sec"] = sec
                rec["best_time"] = row["best_time"]
                rec["best_session"] = s_label

            # Parse long_run_time if shorter and valid
            lr_str = str(row.get("long_run_time", "—"))
            if ":" in lr_str:
                try:
                    p = lr_str.split(":")
                    lr_val = float(p[0]) * 60.0 + float(p[1])
                    if lr_val < rec["long_run_sec"]:
                        rec["long_run_sec"] = lr_val
                        rec["long_run_time"] = lr_str
                except Exception:
                    pass

            spd = row.get("speed_trap_kmh", 0)
            try:
                spd_f = float(spd)
                if spd_f > rec["speed_trap_kmh"]:
                    rec["speed_trap_kmh"] = spd_f
            except Exception:
                pass

    rows = sorted(drivers_agg.values(), key=lambda x: x["best_sec"])
    if not rows:
        return pd.DataFrame()

    p1_sec = rows[0]["best_sec"]
    for idx, r in enumerate(rows):
        r["Rank"] = idx + 1
        r["Gap to P1"] = "LEADER" if idx == 0 else f"+{r['best_sec'] - p1_sec:.3f}s"
        r["Speed Trap"] = f"{r['speed_trap_kmh']:.1f} km/h" if r["speed_trap_kmh"] > 0 else "—"

    df = pd.DataFrame(rows)
    return df[[
        "Rank", "driver", "name", "team", "best_time", "Gap to P1",
        "best_session", "fp1_time", "fp2_time", "fp3_time",
        "long_run_time", "Speed Trap", "total_laps", "best_sec", "speed_trap_kmh"
    ]]


def build_single_fp_session_df(session_rows: list) -> pd.DataFrame:
    """Formats a single OpenF1 FP session (FP1, FP2, FP3, or SQ) cleanly for UI display."""
    if not session_rows:
        return pd.DataFrame()
    df = pd.DataFrame(session_rows).copy()
    df["speed_display"] = df["speed_trap_kmh"].apply(lambda x: f"{x} km/h" if str(x) != "-" else "—")
    out = df[["pos", "driver", "name", "team", "best_time", "gap", "long_run_time", "speed_display", "laps"]].copy()
    out.columns = ["Rank", "Driver", "Name", "Constructor", "Best Lap", "Gap to Leader", "Long-Run Pace", "Speed Trap", "Laps"]
    return out


def build_fp_sim_roster_from_real(fp_entry: dict, circuit_info: dict) -> list:
    """
    Constructs the 2D Track Telemetry Replay roster from genuine OpenF1 FP1/FP2/FP3 results.
    Every driver gets genuine FP1, FP2, and FP3 session times ('DNQ' if they sat out or Sprint weekend).
    """
    sessions = fp_entry.get("sessions", {})
    fp1_map = {r["driver"]: r["best_time"] for r in sessions.get("fp1", [])}
    fp2_map = {r["driver"]: r["best_time"] for r in sessions.get("fp2", [])}
    fp3_map = {r["driver"]: r["best_time"] for r in sessions.get("fp3", [])}
    sq_map  = {r["driver"]: r["best_time"] for r in sessions.get("sq", [])}

    overall_df = build_overall_fp_benchmark_df(fp_entry)
    if overall_df.empty:
        return []

    is_sprint = fp_entry.get("is_sprint_weekend", False)
    avg_speed = float(circuit_info.get("avg_speed_kmh", 230.0))

    sim_roster = []
    for _, r in overall_df.head(22).iterrows():
        drv = r["driver"]
        spd = float(r["speed_trap_kmh"]) if float(r["speed_trap_kmh"]) > 0 else (avg_speed + 10.0)
        if is_sprint:
            sess_dict = {
                "FP1": fp1_map.get(drv, "DNQ"),
                "FP2": sq_map.get(drv, "DNQ"), # Sprint Qualifying shown if FP2 skipped, or DNQ
                "FP3": "DNQ"
            }
            # Actually let's keep exact FP1/FP2/FP3 cleanly labeled 'DNQ' when not held so Sprint weekends don't pretend FP2/FP3 existed
            sess_dict = {
                "FP1": fp1_map.get(drv, "DNQ"),
                "FP2": "DNQ",
                "FP3": "DNQ"
            }
        else:
            sess_dict = {
                "FP1": fp1_map.get(drv, "DNQ"),
                "FP2": fp2_map.get(drv, "DNQ"),
                "FP3": fp3_map.get(drv, "DNQ")
            }

        sim_roster.append({
            "pos": int(r["Rank"]),
            "driver": drv,
            "name": str(r["name"]),
            "team": str(r["team"]),
            "grid": int(r["Rank"]),
            "finish": int(r["Rank"]),
            "gap": str(r["best_time"]),
            "speed": spd,
            "sessions": sess_dict
        })
    return sim_roster

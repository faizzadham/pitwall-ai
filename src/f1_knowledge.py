"""
Formula 1 Encyclopedic Knowledge Base & Live Dataset Retrieval Engine (RAG).
Powers both Google Gemini API prompts and the Local F1 Specialist Engine with
authoritative F1 domain expertise across Grand Prix, Qualifying, and Free Practice,
plus dynamic queries across the 2022-2026 F1 dataset and all 24 circuits.
"""
import os
import json
import re
import pandas as pd

from src.circuits import CIRCUITS, RACE_TO_CIRCUIT_MAP

DATA_DIR = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "data"))
HIST_CSV = os.path.join(DATA_DIR, "f1_historical_processed.csv")
LV_JSON = os.path.join(DATA_DIR, "las_vegas_2026_sessions.json")
QATAR_JSON = os.path.join(DATA_DIR, "qatar_2026_sessions.json")

_CACHED_HIST_DF = None
_CACHED_HIST_MTIME = 0
_CACHED_LV_DATA = None
_CACHED_QATAR_DATA = None


def get_hist_df() -> pd.DataFrame:
    """Safely loads and caches the 2022-2026 historical/completed F1 dataset."""
    global _CACHED_HIST_DF, _CACHED_HIST_MTIME
    if not os.path.exists(HIST_CSV):
        return pd.DataFrame()
    try:
        mtime = os.path.getmtime(HIST_CSV)
        if _CACHED_HIST_DF is None or mtime != _CACHED_HIST_MTIME:
            _CACHED_HIST_DF = pd.read_csv(HIST_CSV)
            _CACHED_HIST_MTIME = mtime
        return _CACHED_HIST_DF
    except Exception:
        return pd.DataFrame()


def get_las_vegas_data() -> dict:
    """Loads official Las Vegas 2026 Race, Qualifying, FP3, and FP2 data."""
    global _CACHED_LV_DATA
    if _CACHED_LV_DATA is not None:
        return _CACHED_LV_DATA
    if not os.path.exists(LV_JSON):
        return {}
    try:
        with open(LV_JSON, "r", encoding="utf-8") as f:
            _CACHED_LV_DATA = json.load(f)
        return _CACHED_LV_DATA
    except Exception:
        return {}


def get_qatar_data() -> dict:
    """Loads official Qatar 2026 Race, Qualifying, FP1, FP2, and FP3 data."""
    global _CACHED_QATAR_DATA
    if _CACHED_QATAR_DATA is not None:
        return _CACHED_QATAR_DATA
    if not os.path.exists(QATAR_JSON):
        return {}
    try:
        with open(QATAR_JSON, "r", encoding="utf-8") as f:
            _CACHED_QATAR_DATA = json.load(f)
        return _CACHED_QATAR_DATA
    except Exception:
        return {}


DRIVER_SYNONYMS = {
    "verstappen": "VER", "max": "VER", "ver": "VER",
    "norris": "NOR", "lando": "NOR", "nor": "NOR",
    "leclerc": "LEC", "charles": "LEC", "lec": "LEC",
    "hamilton": "HAM", "lewis": "HAM", "ham": "HAM",
    "russell": "RUS", "george": "RUS", "rus": "RUS",
    "piastri": "PIA", "oscar": "PIA", "pia": "PIA",
    "antonelli": "ANT", "kimi": "ANT", "ant": "ANT",
    "sainz": "SAI", "carlos": "SAI", "sai": "SAI",
    "albon": "ALB", "alex": "ALB", "alexander": "ALB", "alb": "ALB",
    "alonso": "ALO", "fernando": "ALO", "alo": "ALO",
    "stroll": "STR", "lance": "STR", "str": "STR",
    "gasly": "GAS", "pierre": "GAS", "gas": "GAS",
    "ocon": "OCO", "esteban": "OCO", "oco": "OCO",
    "bearman": "BEA", "ollie": "BEA", "oliver": "BEA", "bea": "BEA",
    "hulkenberg": "HUL", "nico": "HUL", "hul": "HUL",
    "bortoleto": "BOR", "gabriel": "BOR", "bor": "BOR",
    "tsunoda": "TSU", "yuki": "TSU", "tsu": "TSU",
    "lawson": "LAW", "liam": "LAW", "law": "LAW",
    "hadjar": "HAD", "isack": "HAD", "had": "HAD",
    "doohan": "DOO", "jack": "DOO", "doo": "DOO",
    "colapinto": "COL", "franco": "COL", "col": "COL",
    "perez": "PER", "checo": "PER", "sergio": "PER", "per": "PER",
    "bottas": "BOT", "valtteri": "BOT", "bot": "BOT",
    "lindblad": "LIN", "arvid": "LIN", "lin": "LIN",
    "ricciardo": "RIC", "daniel": "RIC", "ric": "RIC",
    "camara": "CAM", "rafael": "CAM", "cam": "CAM",
    "crawford": "CRA", "jak": "CRA", "cra": "CRA",
}

DRIVER_FULL_NAMES = {
    "VER": "Max Verstappen", "NOR": "Lando Norris", "LEC": "Charles Leclerc",
    "HAM": "Lewis Hamilton", "RUS": "George Russell", "PIA": "Oscar Piastri",
    "ANT": "Kimi Antonelli", "SAI": "Carlos Sainz", "ALB": "Alex Albon",
    "ALO": "Fernando Alonso", "STR": "Lance Stroll", "GAS": "Pierre Gasly",
    "OCO": "Esteban Ocon", "BEA": "Oliver Bearman", "HUL": "Nico Hulkenberg",
    "BOR": "Gabriel Bortoleto", "TSU": "Yuki Tsunoda", "LAW": "Liam Lawson",
    "HAD": "Isack Hadjar", "DOO": "Jack Doohan", "COL": "Franco Colapinto",
    "PER": "Sergio Perez", "BOT": "Valtteri Bottas", "LIN": "Arvid Lindblad",
    "RIC": "Daniel Ricciardo", "CAM": "Rafael Camara", "CRA": "Jak Crawford",
}

TEAM_SYNONYMS = {
    "mercedes": "Mercedes", "merc": "Mercedes", "amg": "Mercedes", "silver arrows": "Mercedes",
    "ferrari": "Ferrari", "scuderia": "Ferrari", "prancing horse": "Ferrari",
    "mclaren": "McLaren", "papaya": "McLaren",
    "red bull": "Red Bull", "redbull": "Red Bull", "rbr": "Red Bull",
    "aston martin": "Aston Martin", "aston": "Aston Martin",
    "alpine": "Alpine",
    "williams": "Williams",
    "haas": "Haas",
    "audi": "Audi", "sauber": "Sauber", "kick sauber": "Sauber",
    "cadillac": "Cadillac",
    "racing bulls": "RB", "vcarb": "RB", "alphatauri": "RB", "rb": "RB",
}

EXTRA_CIRCUIT_ALIASES = {
    "australia": "Melbourne (Australian GP)",
    "albert park": "Melbourne (Australian GP)",
    "uk": "Silverstone (British GP)",
    "great britain": "Silverstone (British GP)",
    "england": "Silverstone (British GP)",
    "italy": "Monza (Italian GP)",
    "spain": "Catalunya (Spanish GP)",
    "belgium": "Spa-Francorchamps (Belgian GP)",
    "japan": "Suzuka (Japanese GP)",
    "china": "Shanghai (Chinese GP)",
    "canada": "Montreal (Canadian GP)",
    "austria": "Red Bull Ring (Austrian GP)",
    "hungary": "Hungaroring (Hungarian GP)",
    "netherlands": "Zandvoort (Dutch GP)",
    "holland": "Zandvoort (Dutch GP)",
    "brazil": "Interlagos (Sao Paulo GP)",
    "usa": "Austin COTA (United States GP)",
    "texas": "Austin COTA (United States GP)",
    "vegas": "Las Vegas Strip Circuit",
    "saudi arabia": "Jeddah Corniche (Saudi Arabian GP)",
    "marina bay": "Marina Bay (Singapore GP)",
    "madrid": "Madring (Spanish GP)",
}


def detect_driver(query: str):
    """Returns 3-letter driver code if mentioned in query, else None."""
    clean = re.sub(r"[^a-z0-9\s]", " ", query.lower()).split()
    for w in clean:
        if w in DRIVER_SYNONYMS:
            return DRIVER_SYNONYMS[w]
    return None


def detect_team(query: str):
    """Returns canonical constructor name if mentioned in query, else None."""
    q_lower = query.lower()
    clean_words = re.sub(r"[^a-z0-9\s]", " ", q_lower).split()
    for syn, canonical in TEAM_SYNONYMS.items():
        if " " in syn:
            if syn in q_lower:
                return canonical
        elif syn in clean_words:
            return canonical
    return None


def detect_seasons(query: str) -> list:
    """Extracts any F1 seasons (2022-2026) mentioned in the query."""
    years = re.findall(r"\b(202[2-6])\b", query)
    return sorted(list(set(int(y) for y in years)))


def detect_circuits(query: str) -> list:
    """Extracts all matching circuit labels from CIRCUITS mentioned in the query."""
    q_lower = query.lower()
    matched = []
    # Check full circuit labels or keys
    for label, info in CIRCUITS.items():
        key_l = info.get("key", "").lower()
        country_l = info.get("country", "").lower()
        if label.lower() in q_lower or (key_l and re.search(r"\b" + re.escape(key_l) + r"\b", q_lower)):
            if label not in matched:
                matched.append(label)
        elif country_l and re.search(r"\b" + re.escape(country_l) + r"\b", q_lower):
            if label not in matched:
                matched.append(label)

    # Check RACE_TO_CIRCUIT_MAP & EXTRA_CIRCUIT_ALIASES
    combined_map = {**RACE_TO_CIRCUIT_MAP, **EXTRA_CIRCUIT_ALIASES}
    for kw, label in combined_map.items():
        if label in CIRCUITS and re.search(r"\b" + re.escape(kw) + r"\b", q_lower):
            if label not in matched:
                matched.append(label)
    return matched


def _circuit_label_to_hist_names(label: str) -> list:
    """Maps a UI circuit label to possible CSV `circuit` column names."""
    mapping = {
        "Melbourne (Australian GP)": ["Australian Grand Prix"],
        "Shanghai (Chinese GP)": ["Chinese Grand Prix"],
        "Suzuka (Japanese GP)": ["Japanese Grand Prix"],
        "Bahrain (Sakhir GP)": ["Bahrain Grand Prix"],
        "Jeddah Corniche (Saudi Arabian GP)": ["Saudi Arabian Grand Prix"],
        "Miami (Miami GP)": ["Miami Grand Prix"],
        "Imola (Emilia Romagna GP)": ["Emilia Romagna Grand Prix"],
        "Monaco (Monaco GP)": ["Monaco Grand Prix"],
        "Catalunya (Spanish GP)": ["Barcelona Grand Prix", "Spanish Grand Prix"],
        "Madring (Spanish GP)": ["Spanish Grand Prix"],
        "Montreal (Canadian GP)": ["Canadian Grand Prix"],
        "Red Bull Ring (Austrian GP)": ["Austrian Grand Prix"],
        "Silverstone (British GP)": ["British Grand Prix"],
        "Spa-Francorchamps (Belgian GP)": ["Belgian Grand Prix"],
        "Hungaroring (Hungarian GP)": ["Hungarian Grand Prix"],
        "Zandvoort (Dutch GP)": ["Dutch Grand Prix"],
        "Monza (Italian GP)": ["Italian Grand Prix"],
        "Baku City (Azerbaijan GP)": ["Azerbaijan Grand Prix"],
        "Marina Bay (Singapore GP)": ["Singapore Grand Prix"],
        "Austin COTA (United States GP)": ["United States Grand Prix"],
        "Autodromo Hermanos Rodriguez (Mexico GP)": ["Mexico City Grand Prix"],
        "Interlagos (Sao Paulo GP)": ["Brazilian Grand Prix", "São Paulo Grand Prix"],
        "Las Vegas Strip Circuit": ["Las Vegas Grand Prix"],
        "Lusail (Qatar GP)": ["Qatar Grand Prix"],
        "Yas Marina (Abu Dhabi GP)": ["Abu Dhabi Grand Prix"],
        "Sepang (Malaysian GP)": ["Bahrain Grand Prix in Malaysia"],
    }
    if label in mapping:
        return mapping[label]
    # Fallback substring match inside parentheses
    m = re.search(r"\(([^)]+)\)", label)
    if m:
        gp_short = m.group(1).replace("GP", "Grand Prix")
        return [gp_short]
    return [label]


# ==================== ENCYCLOPEDIC F1 KNOWLEDGE BASE ====================
# Each topic contains triggers (weighted keywords/phrases), title, and Gemini-style Markdown answer.
F1_ENCYCLOPEDIA = {
    "f1_weekend_gp_quali_fp": {
        "keywords": [
            "weekend format", "f1 weekend", "race weekend", "sprint weekend",
            "gp", "fp", "sessions", "schedule"
        ],
        "phrases": [
            "gp quali and fp", "gp, quali and fp", "gp, quali, and fp",
            "difference between fp, quali and gp", "free practice qualifying and race",
            "how an f1 weekend works", "f1 race weekend", "difference between race and qualifying"
        ],
        "title": "🗓️ Formula 1 Race Weekend: Free Practice (FP), Qualifying (Quali) & Grand Prix (GP)",
        "content": """### 🗓️ How an F1 Race Weekend Works: FP ➔ Quali ➔ GP

An official Formula 1 weekend progresses through three distinct phases across Friday, Saturday, and Sunday:

| Phase | Sessions | Fuel & Tires | Core Objective |
| :--- | :--- | :--- | :--- |
| **1. Free Practice (FP)** | **FP1, FP2, FP3** (60m each) | Heavy & Light fuel; Soft/Med/Hard tests | Car setup, aero correlation (`flow-vis` / aero rakes), and **110 kg High-Fuel Long-Run tire deg sims** |
| **2. Qualifying (Quali)** | **Q1 (18m) ➔ Q2 (15m) ➔ Q3 (12m)** | Minimum fuel (~1–2 laps); Fresh **Soft (Red)** tires | Single-lap outright pace shootout to determine the **Starting Grid** & **Pole Position (P1)**; **Parc Fermé** locks setups |
| **3. Grand Prix (GP)** | **Sunday Feature Race** (~305 km) | Full 100+ kg fuel tank; Min. **2 different dry compounds** | Head-to-head racing for **Championship Points (25–18–15–12–10–8–6–4–2–1)**, pit-stop strategy, and overtakes |

#### ⚡ Sprint Weekend Variation
* **Friday:** Only **1 Practice session (FP1)** followed immediately by **Sprint Qualifying (SQ1/SQ2/SQ3)**.
* **Saturday:** **100 km Sprint Race** (no mandatory pit stops, Top 8 score 8–1 pts) ➔ **Main Qualifying** for Sunday's GP.
* **Sunday:** Full-distance **Grand Prix**."""
    },

    "qualifying_format": {
        "keywords": [
            "qualifying", "quali", "q1", "q2", "q3", "shootout", "sq1", "sq2", "sq3",
            "knockout", "elimination", "eliminated", "107%", "107 percent", "pole position",
            "how does qualifying work", "quali format", "quali rules"
        ],
        "phrases": ["how does qualifying", "q1 q2 q3", "qualifying format", "sprint qualifying", "elimination rule", "what is pole"],
        "title": "⏱️ How Formula 1 Qualifying Works (Q1, Q2 & Q3)",
        "content": """### ⏱️ Formula 1 Qualifying Format (Q1, Q2, Q3)

Qualifying determines the starting grid for Sunday's Grand Prix using a **3-stage knockout shootout** (cars run minimum fuel & Soft tires for maximum single-lap speed):

1. **Q1 (18 Minutes) — Full Field Knockouts:**
   - All cars hit the track to set their fastest lap.
   - The **slowest drivers at the bottom** (bottom 5 on a 20-car grid / bottom 6 on a 22-car grid) are **eliminated** and lock into their grid positions at the back.
   - **107% Rule:** Any driver failing to lap within 107% of the fastest Q1 time needs steward permission to race.

2. **Q2 (15 Minutes) — Midfield Cut-off:**
   - The remaining **15–16 drivers** reset times and fight for a Top 10 spot.
   - The slowest **5–6 drivers** are eliminated and start P11–P15/P16.

3. **Q3 (12 Minutes) — Top 10 Pole Shootout:**
   - The fastest **10 drivers** battle exclusively for **Pole Position (P1)**—typically executing two timed flying runs on fresh **Soft (Red)** tires.
   - **Tie-breaker:** If two drivers set an *identical* lap time to the thousandth of a second (`0.000s`), the driver who set the time **first** wins the higher grid spot.

* **Sprint Qualifying (SQ1 / SQ2 / SQ3):** Shorter format (**12m / 10m / 8m**) with mandatory **Medium** tires in SQ1 & SQ2 and **Soft** tires in SQ3.
* **Key Tactical Factors:** **Track evolution** (track gets 0.4s–0.7s faster as rubber lays down), **Out-lap tire warmup** (getting Softs to ~105°C), and **Slipstream/Tow** on straights without hitting dirty air in corners."""
    },

    "free_practice_format": {
        "keywords": [
            "free practice", "fp1", "fp2", "fp3", "practice session", "long run",
            "high fuel", "flow vis", "flow-vis", "aero rake", "installation lap",
            "what do teams do in practice", "difference between fp1 fp2 fp3"
        ],
        "phrases": ["free practice", "fp1 fp2 fp3", "difference between fp1", "practice sessions", "why practice"],
        "title": "🔧 How Formula 1 Free Practice Works (FP1, FP2 & FP3)",
        "content": """### 🔧 Formula 1 Free Practice Program (FP1, FP2 & FP3)

Free Practice gives teams **3 hours of on-track testing** to dial in aerodynamics, mechanical suspension, and tire strategy before the cars are locked in **Parc Fermé**:

1. **FP1 (60 Minutes) — Shakedown & Aero Correlation:**
   - Teams run **aero rakes** (sensor grids) and **flow-vis paint** to verify wind tunnel / CFD airflow data against real track performance.
   - Establish baseline ride heights, brake cooling ducts, and steering/engine mappings.
   - FIA mandates teams field a **rookie driver** in select FP1 sessions across the season.

2. **FP2 (60 Minutes) — The Most Important Session:**
   - Usually held at the **same time of day** as Qualifying and the Race, giving realistic track temperatures.
   - **Part A (First 30 mins):** Low-fuel Qualifying simulations on **Soft** tires to test peak grip.
   - **Part B (Final 30 mins):** **High-fuel Long-Run simulations (~100–110 kg fuel)** on **Medium & Hard** tires to measure thermal degradation curves and calculate Sunday's 1-stop vs. 2-stop pit windows.

3. **FP3 (60 Minutes) — Final Qualifying Rehearsal:**
   - Last chance to adjust suspension springs, anti-roll bars, and rear wing downforce before **Qualifying begins** and **Parc Fermé rules** freeze car setups.

* *Note on Sprint Weekends:* Teams get **only one 60-minute practice session (FP1)** on Friday before Sprint Qualifying locks Parc Fermé—making baseline setup accuracy critical!"""
    },

    "gp_race_rules": {
        "keywords": [
            "grand prix rules", "race rules", "race day rules", "mandatory pit stop",
            "two compounds", "2 compounds", "race distance", "305 km", "2 hour limit",
            "formation lap", "standing start", "pit lane speed limit"
        ],
        "phrases": ["grand prix", "race day", "mandatory pit", "race rules", "how long is an f1 race", "how many laps"],
        "title": "🏁 Grand Prix (Race Day) Rules & Regulations",
        "content": """### 🏁 Grand Prix Race Rules & Mechanics

Every Formula 1 Grand Prix is governed by strict sporting and strategic regulations:

* **Race Distance:** Standard race distance is the fewest number of laps exceeding **305 km** (~190 miles), typically lasting 50–70 laps (except **Monaco**, which is **260 km** due to lower average speeds).
* **Race Time Clock:** Active racing cannot exceed **2 hours** (3 hours total including Red Flag suspensions). If the clock expires before full distance, the race finishes at the end of the current lap + 1.
* **Mandatory Two-Compound Tire Rule:** In a dry Grand Prix, every driver **must use at least two different dry slick specifications** (e.g., Medium + Hard, or Soft + Medium). Failure results in **disqualification**. *(This rule is waived if Intermediate or Full Wet tires are used).*
* **Start Procedure:** Cars complete one **Formation Lap** to heat brakes/tires, form up on grid boxes, and launch on a **Standing Start** when the 5 red gantry lights extinguish.
* **Pit Lane Speed Limit:** Normally **80 km/h (50 mph)**, reduced to **60 km/h** on tight street circuits (like Monaco, Melbourne, Zandvoort, Singapore) for crew safety."""
    },

    "points_system": {
        "keywords": [
            "points", "scoring", "championship", "wdc", "wcc", "fastest lap point",
            "sprint points", "how many points", "tie breaker", "countback"
        ],
        "phrases": ["points system", "championship points", "how points work", "sprint points", "fastest lap"],
        "title": "🏆 Formula 1 Championship Points System (WDC & WCC)",
        "content": """### 🏆 F1 Points Scoring System (Drivers & Constructors)

Championship points are awarded across Grand Prix Sundays and Sprint Saturdays:

#### 🏁 Grand Prix Points (Top 10 Finishers)
| Position | P1 | P2 | P3 | P4 | P5 | P6 | P7 | P8 | P9 | P10 |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **Points** | **25** | **18** | **15** | **12** | **10** | **8** | **6** | **4** | **2** | **1** |

* **Fastest Lap Rule:** From **2025/2026 onward**, the +1 bonus point for setting the fastest lap in the Top 10 was **removed** by the FIA to stop backmarker/free-stop fastest lap steals late in races.

#### ⚡ Sprint Race Points (Top 8 Finishers)
* **P1:** 8 pts | **P2:** 7 pts | **P3:** 6 pts | **P4:** 5 pts | **P5:** 4 pts | **P6:** 3 pts | **P7:** 2 pts | **P8:** 1 pt

* **WCC (Constructors' Championship):** Both cars' points from every GP and Sprint combine toward the team total.
* **Tie-Breaker (Countback):** If two drivers finish on equal points, the champion is decided by **most Grand Prix wins**, then most 2nd places, 3rd places, etc."""
    },

    "pit_strategy_undercut_overcut": {
        "keywords": [
            "undercut", "overcut", "pit stop", "pit window", "double stack",
            "1-stop", "2-stop", "one stop", "two stop", "out-lap", "in-lap",
            "pit delta", "box box"
        ],
        "phrases": ["undercut vs overcut", "what is an undercut", "what is an overcut", "pit strategy", "pit stop strategy", "double stack"],
        "title": "⏱️ Race Strategy: Undercut, Overcut & Pit Windows",
        "content": """### ⏱️ F1 Pit-Wall Strategy: Undercut vs. Overcut

Pit stops typically cost **20 to 24 seconds** under green flags (pit entry deceleration + ~2.2s stationary tire change + exit acceleration):

* **⚡ The Undercut (Pit Earlier):**
  * **How it works:** Car B trails Car A, pits **1–2 laps earlier**, bolts on fresh tires, and pushes flat-out on the **out-lap** while Car A struggles on older, worn rubber. When Car A finally pits, Car B emerges ahead.
  * **Where it thrives:** **High-degradation, warm tracks** (Bahrain, Silverstone, Barcelona, Suzuka) where fresh rubber is 1.2s–1.8s/lap faster immediately.

* **🛡️ The Overcut (Stay Out Longer):**
  * **How it works:** When Car B pits into midfield traffic or onto cold, slow-warming Hard tires, Car A stays out in **clean air** with lighter fuel, lapping faster than Car B's out-lap, then pits later and stays ahead.
  * **Where it thrives:** **Low-degradation street tracks** (Monaco, Baku, Las Vegas) or cool track temperatures where tire warmup takes 1–2 laps.

* **👥 Double-Stacking:** Pitting both teammates on the same lap (common during a Safety Car). Requires at least a **4–5 second gap** on track so the second car doesn't queue behind the first in the pit box."""
    },

    "pirelli_tires": {
        "keywords": [
            "tire", "tyre", "pirelli", "soft", "medium", "hard", "intermediate", "full wet",
            "c1", "c2", "c3", "c4", "c5", "c6", "graining", "blistering", "degradation", "cliff"
        ],
        "phrases": ["tire colors", "tyre colours", "tire compounds", "graining vs blistering", "tire degradation", "what do tires mean"],
        "title": "🛞 Pirelli F1 Tire Compounds, Warmup & Degradation",
        "content": """### 🛞 Pirelli F1 Tire Compounds & Thermal Behavior

Pirelli brings 3 slick compounds per weekend (nominated from **C1 Hardest** to **C5/C6 Softest**) plus 2 wet-weather options:

| Color | Compound | Primary Role | Grip & Warmup | Stint Longevity |
| :--- | :--- | :--- | :--- | :--- |
| 🔴 **Red** | **Soft** | Qualifying flying laps & short opening/final sprint stints | Instant warmup, highest peak grip | Fast thermal drop-off (10–18 laps) |
| 🟡 **Yellow** | **Medium** | Versatile race start & mid-stint workhorse | Balanced warmup & stable grip | Medium stint durability (18–30 laps) |
| ⚪ **White** | **Hard** | Primary 1-stop race stint to the flag | Slower warmup (takes 1–2 laps) | High endurance (30–45+ laps) |
| 🟢 **Green** | **Intermediate** | Damp asphalt / light rain / drying racing line | Disperses **~30 L/sec** at 300 km/h | Overheats rapidly on a dry line |
| 🔵 **Blue** | **Full Wet** | Heavy rain & standing water | Disperses **~85 L/sec** at 300 km/h | Prevents aquaplaning |

#### 🌡️ Key Tire Phenomena:
* **Graining:** Caused when a tire slides across cold or green asphalt—tiny rubber ribbons tear off and stick back onto the tread, temporarily losing grip (often clears up after a few laps).
* **Blistering:** Caused by extreme internal overheating—gas pockets expand inside the rubber core and blow physical chunks out of the tire surface (permanent damage).
* **The "Cliff":** The sudden moment a worn tire loses ~1.5s–2.0s per lap simultaneously."""
    },

    "safety_car_vsc_redflag": {
        "keywords": [
            "safety car", "vsc", "virtual safety car", "red flag", "cheap pit stop",
            "unlap", "neutralization", "delta"
        ],
        "phrases": ["safety car", "virtual safety car", "vsc vs safety car", "red flag rule", "free pit stop"],
        "title": "🚨 Safety Car (SC), Virtual Safety Car (VSC) & Red Flags",
        "content": """### 🚨 Race Neutralizations: SC vs. VSC vs. Red Flag

1. **🚨 Physical Safety Car (SC):**
   * **Trigger:** Debris, stranded car requiring heavy crane recovery, or torrential rain.
   * **Effect:** Leads the pack at reduced speed, **eliminating all track gaps** and bunching the field together. Lapped cars are normally allowed to unlap before restarts.
   * **Strategy Goldmine ("Cheap Pit Stop"):** Because cars circulate ~40% slower on track, pit-loss drops from ~21.5s to **~11–13s** (saving **~9–10 seconds**).

2. **🟡 Virtual Safety Car (VSC):**
   * **Trigger:** Localized marshalling recovery where cars don't need bunching.
   * **Effect:** Drivers must follow an **ECU target speed delta** (remaining positive across micro-sectors), **freezing exact time gaps** between all cars.
   * **Strategy:** Pit-loss drops by ~8–9s, making a VSC stop roughly half as costly as a green-flag pit stop!

3. **🚩 Red Flag (Session Suspended):**
   * **Trigger:** Major barrier repair, multi-car shunt, or undriveable weather.
   * **Effect:** All cars return to the pit lane/grid. **Teams are legally permitted to change tires and fix minor wing damage under Red Flag conditions** (which fulfills the mandatory 2-compound race rule!)."""
    },

    "flags_and_penalties": {
        "keywords": [
            "flag", "flags", "blue flag", "yellow flag", "black flag", "meatball",
            "penalty", "penalties", "track limits", "grid penalty", "drive through", "stop and go"
        ],
        "phrases": ["f1 flags", "what does blue flag mean", "f1 penalties", "track limits", "grid penalty"],
        "title": "🚩 FIA Marshalling Flags & Stewards Penalties",
        "content": """### 🚩 F1 Flags & Penalty System

#### 🏁 Essential Flags
* **🟡 Yellow Flag (Single / Double):** Single = slow down, no overtaking. **Double Waved** = be prepared to stop; drivers must visibly lift—in Qualifying, failing to abort costs automatic lap deletion + grid drop.
* **🟢 Green Flag:** Track clear, racing resumes.
* **🔵 Blue Flag:** Shown to backmarkers being lapped; driver must yield safely within **3 light panels** or face a 5-second penalty.
* **⚫🟠 Black & Orange ("Meatball"):** Car has dangerous mechanical damage (loose wing/endplate) — must pit immediately for repair.
* **⬛⬜ Black & White:** Unsportsmanlike driving or **final Track Limits warning** (3 strikes = B&W flag; 4th strike = **5-second penalty**).
* **⬛ Black Flag:** Immediate **Disqualification (DQ)**.

#### ⚖️ Common Steward Penalties
* **5s / 10s Time Penalty:** Served stationary in the pit box before mechanics touch the car, OR added to total race time after the chequered flag.
* **Drive-Through / 10s Stop-and-Go:** Driving through pit lane at speed limit without servicing the car (heavy penalty).
* **Grid Drop:** Applied for exceeding seasonal Power Unit quotas (ICE, Turbo, MGU-K, Energy Store, Control Electronics), unscheduled gearbox changes, or impeding in Qualifying."""
    },

    "drs_and_2026_regs": {
        "keywords": [
            "drs", "2026 rules", "2026 regulations", "active aero", "x mode", "z mode",
            "manual override", "override mode", "mom", "mgu-h", "mgu-k", "sustainable fuel",
            "slipstream", "tow", "dirty air", "drs train"
        ],
        "phrases": ["2026 regulations", "2026 rules", "active aero", "how does drs work", "drs replaced", "manual override"],
        "title": "⚡ Aerodynamics, DRS, Slipstream & 2026 Regulations",
        "content": """### ⚡ DRS, Overtaking Physics & 2026 F1 Regulations

#### 💨 Traditional DRS, Slipstream & Dirty Air (2022–2025)
* **DRS (Drag Reduction System):** When within **1.0 second** of a rival at the detection line, the trailing driver opens the rear wing flap inside DRS zones, cutting drag and boosting straight speed by **10–15 km/h**.
* **Slipstream (Tow):** Punching a vacuum wake down straights reduces aerodynamic resistance for trailing cars (**~0.15s–0.25s gain** in Qualifying/Monza).
* **Dirty Air:** Turbulent wake behind a car ruins front-wing downforce in corners, causing **understeer and front tire overheating**—leading to stalled **DRS Trains** when cars are trapped < 1.0s apart.

#### 🔮 Major 2026 Formula 1 Technical Regulations
* **Active Aerodynamics (Replacing Traditional DRS):** Movable front & rear wing elements switch every lap between **Z-Mode** (high downforce for cornering grip) and **X-Mode** (low drag for maximum straight speed, regardless of gap).
* **Manual Override Mode (MOM):** Instead of DRS for overtaking, trailing cars within 1 second receive extra **350 kW MGU-K electrical deployment** up to **337 km/h** while the lead car's electrical power tapers off above 290 km/h!
* **50/50 Hybrid Power Unit:** ~50% Internal Combustion (100% synthetic sustainable fuel) + ~50% Electric MGU-K (~350 kW, nearly 3x 2025 electric power), with the complex **MGU-H removed**.
* **Nimbler Chassis:** Cars are **~30 kg lighter**, narrower (190 cm), with shorter wheelbases and reduced floor downforce for closer wheel-to-wheel racing."""
    },

    "aerodynamics_and_setup": {
        "keywords": [
            "downforce", "drag", "setup", "wing", "ride height", "porpoising",
            "bouncing", "venturi", "ground effect", "plank", "skid block",
            "suspension", "anti roll", "brake balance", "differential", "curb", "kerb"
        ],
        "phrases": ["downforce vs drag", "car setup", "ground effect", "what is porpoising", "ride height"],
        "title": "🏎️ F1 Car Setup, Aerodynamics & Ground Effect",
        "content": """### 🏎️ F1 Car Setup: Downforce, Ground Effect & Mechanical Balance

Engineers balance conflicting demands between Qualifying speed, Race tire life, and straight-line top speed:

* **Downforce vs. Drag Trade-Off:**
  * **High Downforce (Monaco, Hungary, Singapore):** Big rear wings push tires onto asphalt for maximum corner grip at the cost of drag on straights (~75–90% Downforce Index).
  * **Low Downforce (Monza, Las Vegas, Baku):** Ultra-skinny "barn-door" wing flaps trim drag so cars exceed **340+ km/h** down long straights, sacrificing corner stability.
* **Ground Effect & Ride Height:** Venturi tunnels under the floor generate massive suction without drag—but running the car too low risks **porpoising** (aerodynamic stall bouncing) or excessive **titanium plank wear** (wearing >1 mm of the 10 mm skid block triggers automatic post-race DSQ!).
* **Mechanical Balance Tools:**
  * **Anti-Roll Bars & Heave Springs:** Softer suspension rides aggressive kerbs smoothly (Imola, Montreal); stiffer platforms preserve aero height at high-speed tracks (Silverstone, Suzuka).
  * **Brake Bias & Diff:** Adjusted corner-by-corner on the steering wheel to prevent front lockups or rear wheelspin on exit."""
    },

    "parc_ferme": {
        "keywords": ["parc ferme", "parc fermé", "setup freeze", "pit lane start"],
        "phrases": ["parc ferme", "parc fermé", "setup locked"],
        "title": "🔒 Parc Fermé Regulations",
        "content": """### 🔒 What is Parc Fermé in Formula 1?

**Parc Fermé** (*"Closed Park"*) prevents teams from building special fragile "Qualifying-only" cars and rebuilding them for the Race:

* **When it starts:** The exact moment a car leaves the pit lane during **Q1** (or Sprint Qualifying on Sprint weekends).
* **What locks:** Gear ratios, suspension geometry, weight distribution, ride heights, and rear wing specification cannot be changed until after the Grand Prix.
* **What IS allowed:** Front wing flap angle adjustments (to balance grip for race fuel/weather), tire pressures, brake duct cooling tape, fuel refueling, and fluid top-ups.
* **Breaking Parc Fermé:** Changing setup specs, changing the chassis/wing spec (unless identical replacement after a crash), or fitting out-of-pool engine parts forces the driver to **start from the Pit Lane**."""
    },

    "telemetry_and_driving": {
        "keywords": [
            "telemetry", "trail braking", "lift and coast", "ers", "battery", "harvest",
            "clipping", "track evolution", "speed trap", "apex", "gearbox", "gear shifts"
        ],
        "phrases": ["how telemetry works", "what is lift and coast", "what is track evolution", "ers mode", "trail braking"],
        "title": "📈 F1 Telemetry, ERS Hybrid & Driving Techniques",
        "content": """### 📈 F1 Telemetry & Racecraft Techniques

Modern F1 cars stream over **300 sensor channels** at hundreds of Hz back to the pit wall garage:

* **ERS (Energy Recovery System) & Clipping:** Drivers harvest braking kinetic energy via MGU-K. Selecting **Strat Mode / Hot Lap** dumps full electrical boost (~160 hp in 2022–2025; **350 kW / ~470 hp** in 2026) for qualifying/overtaking. Running out of battery before the end of a straight is called **"clipping"**, making the car vulnerable to passes.
* **Lift and Coast:** Lifting off the throttle 50–100m before the braking zone allows the car to coast smoothly—simultaneously saving **fuel**, dropping **engine/brake temperatures**, and harvesting extra ERS charge without losing huge lap time.
* **Trail Braking:** Carrying calibrated brake pressure past turn-in toward the apex keeps weight pinned on the front tires, improving rotation before smoothly unwinding lock onto throttle.
* **Track Evolution:** Asphalt gets continuously faster across FP1 → Quali → Race Day as cars sweep away dust and lay down fresh **Pirelli rubber grip** (+0.4s to +0.8s lap improvement over a weekend)."""
    },

    "weather_and_crossovers": {
        "keywords": ["wet weather", "rain rules", "crossover", "aquaplaning", "drying line", "spray"],
        "phrases": ["rain rules", "wet race", "when to switch to inters", "crossover point"],
        "title": "🌧️ Wet Weather Racing & Crossover Strategy",
        "content": """### 🌧️ Wet Weather Tactics & Tire Crossover Math

Wet races create the steepest tactical risks on the F1 pit wall:

* **Slick ➔ Intermediate Crossover:** Teams monitor Sector 2 micro-sector deltas closely. When standing dampness causes slick lap times to slow down by **+4.0s to +4.5s**, Green-wall Intermediates instantly become the faster tire.
* **Intermediate ➔ Full Wet Crossover:** If water depth stops Inters from clearing **30 L/sec**, causing hydroplaning down straights (**+10s to +12s off dry pace**), Blue-wall Full Wets (clearing **85 L/sec**) are required.
* **Cooling on a Drying Track:** As a dry racing line emerges, Intermediates overheat rapidly (>120°C). Drivers intentionally drive through **wet puddles down the straight** ("hunting wet patches") to cool the rubber until the track hits the dry Slick crossover."""
    },

    "f1_overview_and_teams": {
        "keywords": [
            "what is f1", "what is formula 1", "explain f1", "teams", "constructors", "2026 grid",
            "2026 drivers", "who drives for", "driver lineup", "roster", "pitwall ai", "what can you do"
        ],
        "phrases": ["what is formula 1", "who drives for", "2026 grid", "2026 lineup", "all f1 teams", "what can you answer"],
        "title": "🏎️ Formula 1 Overview, 2026 Grid & PitWall AI",
        "content": """### 🏎️ Formula 1 & 2026 Championship Grid

**Formula 1 (F1)** is the pinnacle of single-seater open-wheel motorsport sanctioned by the FIA, combining 22 Grand Prix weekends (plus Sprint events) across street circuits and high-speed tracks worldwide.

#### 🏁 2026 Constructors & Key Driver Pairings (In PitWall AI)
* **Mercedes:** George Russell (`RUS`) & Kimi Antonelli (`ANT`)
* **Ferrari:** Charles Leclerc (`LEC`) & Lewis Hamilton (`HAM`)
* **McLaren:** Lando Norris (`NOR`) & Oscar Piastri (`PIA`)
* **Red Bull Racing:** Max Verstappen (`VER`) & Isack Hadjar (`HAD`) / Liam Lawson (`LAW`)
* **Aston Martin:** Fernando Alonso (`ALO`) & Lance Stroll (`STR`)
* **Williams:** Carlos Sainz (`SAI`) & Alex Albon (`ALB`)
* **Alpine:** Pierre Gasly (`GAS`) & Franco Colapinto (`COL`) / Jack Doohan (`DOO`)
* **Haas:** Esteban Ocon (`OCO`) & Oliver Bearman (`BEA`)
* **Audi (Kick Sauber):** Nico Hulkenberg (`HUL`) & Gabriel Bortoleto (`BOR`)
* **Racing Bulls:** Liam Lawson (`LAW`) & Arvid Lindblad (`LIN`) / Yuki Tsunoda (`TSU`)
* **Cadillac:** Sergio Perez (`PER`) & Valtteri Bottas (`BOT`)

💡 *You can ask me anything about GP race rules, Qualifying Q1–Q3 knockouts, FP1–FP3 testing, 2026 Active Aero rules, tire physics, track comparisons, or exact 2022–2026 race results!*"""
    }
}


def query_encyclopedia(user_question: str) -> list:
    """
    Scores user_question against F1_ENCYCLOPEDIA topics.
    Returns matching topics sorted by relevance score.
    """
    q_lower = user_question.lower()
    scored = []

    # Multi-session comparison boost (when user asks about GP + Quali + FP together)
    has_gp = bool(re.search(r"\b(gp|grand prix|race day|race)\b", q_lower))
    has_q = bool(re.search(r"\b(quali|qualifying)\b", q_lower))
    has_fp = bool(re.search(r"\b(fp|fp1|fp2|fp3|practice|free practice)\b", q_lower))
    session_mentions = sum([has_gp, has_q, has_fp])

    for topic_key, data in F1_ENCYCLOPEDIA.items():
        score = 0
        for ph in data.get("phrases", []):
            if ph in q_lower:
                score += 6
        for kw in data.get("keywords", []):
            if re.search(r"\b" + re.escape(kw) + r"\b", q_lower):
                score += 3
            elif kw in q_lower and len(kw) >= 5:
                score += 1
        if topic_key == "f1_weekend_gp_quali_fp" and session_mentions >= 2:
            score += session_mentions * 4
        if score > 0:
            scored.append((score, topic_key, data))

    scored.sort(key=lambda x: x[0], reverse=True)
    return scored


def format_circuit_profile(circuit_label: str, hist_df: pd.DataFrame = None) -> str:
    """Formats full circuit profile and recent historical winners for a track."""
    info = CIRCUITS.get(circuit_label, {})
    if not info:
        return ""
    hist_names = _circuit_label_to_hist_names(circuit_label)
    winners_str = ""
    if hist_df is not None and not hist_df.empty:
        sub = hist_df[(hist_df["circuit"].isin(hist_names)) & (hist_df["final_position"] == 1)].sort_values("season", ascending=False)
        if not sub.empty:
            w_list = [f"**{int(r['season'])}:** {r['driver']} ({r['team']})" for _, r in sub.head(5).iterrows()]
            winners_str = "\n* **Recent Winners (Dataset):** " + " | ".join(w_list)

    return f"""#### 📍 {circuit_label} ({info.get('country', '')})
* **Track Type:** {info.get('type')} | **Length:** {info.get('length_km')} km | **Distance:** {info.get('laps')} laps ({info.get('corners')} corners)
* **Aero & Speed Profile:** Avg Speed **{info.get('avg_speed_kmh')} km/h** | Downforce Index: **{info.get('downforce_index', 0.6)*100:.0f}%** | DRS Zones: **{info.get('drs_zones')}**
* **Strategy Factors:** Tire Degradation: **{info.get('tire_degradation')}** | Overtaking: **{info.get('overtaking_difficulty')}** | Safety Car Prob: **{info.get('safety_car_prob', 0.5)*100:.0f}%**{winners_str}"""


def query_historical_race_data(
    user_question: str,
    circuits_found: list,
    seasons_found: list,
    driver_found: str,
    team_found: str
) -> str:
    """
    Answers dataset-backed questions about specific Grand Prix results,
    2026 season standings/winners, circuit comparisons, or driver/team stats (2022-2026).
    Returns empty string if query is purely conceptual/tactical.
    """
    q_lower = user_question.lower()
    hist_df = get_hist_df()
    lv_data = get_las_vegas_data()
    qatar_data = get_qatar_data()

    # 1. Track vs Track Comparison (e.g. "compare monaco and monza")
    if len(circuits_found) >= 2 and any(k in q_lower for k in ["compare", "vs", "versus", "difference", "between"]):
        blocks = [format_circuit_profile(c, hist_df) for c in circuits_found[:3]]
        c1, c2 = circuits_found[0], circuits_found[1]
        i1, i2 = CIRCUITS[c1], CIRCUITS[c2]
        df_diff = "higher downforce/tighter" if i1.get("downforce_index", 0.5) > i2.get("downforce_index", 0.5) else "lower drag/higher straight speed"
        return f"### 🆚 Circuit Comparison: {c1} vs {c2}\n\n" + "\n\n".join(blocks) + f"\n\n* **Strategic Contrast:** **{c1}** demands a {df_diff} setup than **{c2}**."

    # 2. Specific Circuit Details / Track Record Lookup (e.g. "tell me about Suzuka", "fastest track", "highest safety car")
    if len(circuits_found) == 1 and any(k in q_lower for k in ["tell me about", "circuit", "track profile", "corners", "how many laps", "track details", "describe"]):
        return f"### 🗺️ Circuit Profile & Telemetry Specs\n\n" + format_circuit_profile(circuits_found[0], hist_df)

    if any(k in q_lower for k in ["fastest track", "highest speed", "highest safety car", "most corners", "longest track", "shortest track"]):
        if "safety car" in q_lower:
            top_sc = sorted(CIRCUITS.items(), key=lambda x: x[1].get("safety_car_prob", 0), reverse=True)[:5]
            lines = "\n".join([f"* **{k}:** {v['safety_car_prob']*100:.0f}% Safety Car Probability ({v['type']})" for k, v in top_sc])
            return f"### 🚨 Circuits with Highest Safety Car Probability\n{lines}"
        if "fastest" in q_lower or "speed" in q_lower:
            top_sp = sorted(CIRCUITS.items(), key=lambda x: x[1].get("avg_speed_kmh", 0), reverse=True)[:5]
            lines = "\n".join([f"* **{k}:** {v['avg_speed_kmh']} km/h avg ({v['type']})" for k, v in top_sp])
            return f"### ⚡ Fastest Circuits on the Formula 1 Calendar\n{lines}"
        if "longest" in q_lower:
            top_len = sorted(CIRCUITS.items(), key=lambda x: x[1].get("length_km", 0), reverse=True)[:5]
            lines = "\n".join([f"* **{k}:** {v['length_km']} km ({v['laps']} laps)" for k, v in top_len])
            return f"### 📏 Longest Circuits in Formula 1\n{lines}"

    if hist_df.empty:
        return ""

    # 3. Overall Season Summary / Winners List (e.g. "2026 race winners", "who won most races in 2024/2026")
    if any(k in q_lower for k in ["all winners", "race winners", "wins in", "most wins", "who won the most", "season summary", "2026 standings", "2026 results"]):
        target_yr = seasons_found[0] if seasons_found else 2026
        sub_w = hist_df[(hist_df["season"] == target_yr) & (hist_df["final_position"] == 1)].sort_values("round")
        if not sub_w.empty:
            counts = sub_w["driver"].value_counts()
            top_lines = "\n".join([f"* **{drv} ({DRIVER_FULL_NAMES.get(drv, drv)}):** {cnt} wins" for drv, cnt in counts.head(6).items()])
            recent_lines = "\n".join([f"* Rd {int(r['round'])}: {r['circuit']} — **{r['driver']}** ({r['team']}, Grid P{int(r['grid_position'])})" for _, r in sub_w.tail(8).iterrows()])
            return f"### 📊 {target_yr} F1 Season Winners Summary ({len(sub_w)} Races Logged)\n\n#### 🏆 Top Race Winners ({target_yr})\n{top_lines}\n\n#### 🏁 Latest Concluded Rounds ({target_yr})\n{recent_lines}"

    # 4. Specific Historical / Completed GP Lookup when user explicitly asks about a year/track (e.g. "who won the 2024 British GP?", "Qatar 2026 qualifying")
    if (seasons_found or circuits_found) and any(k in q_lower for k in ["who won", "winner", "results", "result", "podium", "quali", "qualifying", "pole", "fp1", "fp2", "fp3", "practice", "happened in", "grid", "strateg"]):
        # Special rich Qatar 2026 JSON lookup (Round 22)
        if ("Lusail (Qatar GP)" in circuits_found or "qatar" in q_lower or "lusail" in q_lower) and (not seasons_found or 2026 in seasons_found) and qatar_data:
            q_top = qatar_data.get("qualifying", [])[:5]
            r_top = qatar_data.get("race", [])[:5]
            if any(k in q_lower for k in ["quali", "qualifying", "pole"]) and not any(k in q_lower for k in ["race", "who won"]):
                q_lines = "\n".join([f"* **Q3 P{x['pos']}: {x['driver']} ({x['name']}, {x['team']})** — Q3: `{x['q3']}` | Q1: `{x['q1']}`, Q2: `{x['q2']}`" for x in q_top])
                return f"### ⏱️ 2026 Qatar GP (Lusail) — Official Qualifying Results\n{q_lines}\n\n*Note: **George Russell** swept Q1, Q2, and Q3 to take Pole (`1:21.695`) ahead of Kimi Antonelli (`1:21.823`). Rafael Camara (`CAM`, P15) received a 3-place grid penalty for impeding Bortoleto (dropping to P18), while Sergio Perez started P22.*"
            if any(k in q_lower for k in ["fp1", "fp2", "fp3", "practice", "free practice"]):
                sess_k = "fp1" if "fp1" in q_lower else ("fp2" if "fp2" in q_lower else "fp3")
                fp_list = qatar_data.get(sess_k, [])[:5]
                fp_lines = "\n".join([f"* **P{x['pos']}: {x['driver']} ({x['name']}, {x['team']})** — Best: `{x['best_time']}` ({x['gap']}, {x['laps']} laps)" for x in fp_list])
                return f"### 🔧 2026 Qatar GP — Official {sess_k.upper()} Classification\n{fp_lines}\n\n*Highlight: **Kimi Antonelli** swept all three Free Practice sessions (`FP1: 1:23.217`, `FP2: 1:23.077`, `FP3: 1:22.400`), with Jak Crawford (`CRA`) driving Aston Martin in FP1.*"
            if not team_found:
                r_lines = "\n".join([f"* **P{x['pos']}: {x['driver']} ({x['name']}, {x['team']})** — Grid P{x['grid']} | Time/Gap: `{x['time']}`" for x in r_top])
                strat_txt = qatar_data.get("meta", {}).get("strategy_notes", "")
                return f"### 🏁 2026 Qatar GP (Round 22, Lusail) — Official Race Classification\n{r_lines}\n\n* **Race & Strategy Summary:** {strat_txt}"

        # Special rich Las Vegas 2026 JSON lookup (Round 21)
        if ("Las Vegas Strip Circuit" in circuits_found or "las vegas" in q_lower or "vegas" in q_lower) and (not seasons_found or 2026 in seasons_found) and lv_data:
            q_top = lv_data.get("qualifying", [])[:3]
            fp3_top = lv_data.get("fp3", [])[:3]
            r_top = lv_data.get("race", [])[:5]
            if any(k in q_lower for k in ["quali", "qualifying", "pole"]):
                q_lines = "\n".join([f"* **Q3 P{x['pos']}: {x['driver']} ({x['name']}, {x['team']})** — Q3: `{x['q3']}` | {x['grid_penalty']}" for x in q_top])
                return f"### ⏱️ 2026 Las Vegas GP — Official Qualifying Results\n{q_lines}\n\n*Note: Kimi Antonelli set the fastest Q3 lap (`1:33.893`), but a grid penalty elevated **Max Verstappen (`1:34.151`)** to Pole Position for the start.*"
            if any(k in q_lower for k in ["fp3", "fp2", "practice", "free practice"]):
                fp_lines = "\n".join([f"* **P{x['pos']}: {x['driver']} ({x['name']}, {x['team']})** — Best: `{x['best_time']}` ({x['gap']}, {x['laps']} laps)" for x in fp3_top])
                return f"### 🔧 2026 Las Vegas GP — Official Free Practice 3 Results\n{fp_lines}"
            r_lines = "\n".join([f"* **P{x['pos']}: {x['driver']} ({x['name']}, {x['team']})** — Grid P{x['grid']} | Time/Gap: `{x['time']}`" for x in r_top])
            return f"### 🏁 2026 Las Vegas GP — Official Race Classification\n{r_lines}"

        # Real OpenF1 Free Practice lookup for any race calendar (2023-2026)
        if circuits_found and any(k in q_lower for k in ["fp1", "fp2", "fp3", "practice", "free practice"]):
            from src.fp_engine import get_real_fp_for_event
            yr = seasons_found[0] if seasons_found else 2026
            circ_lbl = circuits_found[0]
            real_fp = get_real_fp_for_event(yr, circ_lbl)
            if real_fp and real_fp.get("sessions"):
                sess_dict = real_fp["sessions"]
                target_k = "fp1" if "fp1" in q_lower else ("fp2" if "fp2" in q_lower else ("fp3" if "fp3" in q_lower else ("fp3" if sess_dict.get("fp3") else ("fp2" if sess_dict.get("fp2") else "fp1"))))
                rows = sess_dict.get(target_k) or sess_dict.get("fp1", [])
                if rows:
                    lines = "\n".join([f"* **P{x['pos']}: {x['driver']} ({x['name']}, {x['team']})** — Best: `{x['best_time']}` ({x['gap']}) | Long-Run: `{x['long_run_time']}` | Trap: `{x['speed_trap_kmh']} km/h` ({x['laps']} laps)" for x in rows[:5]])
                    return f"### 🔧 {yr} {circ_lbl} — Official {target_k.upper()} Classification\n{lines}"

        # General CSV lookup for specific season + circuit
        if seasons_found and circuits_found:
            yr = seasons_found[0]
            circ_lbl = circuits_found[0]
            hist_names = _circuit_label_to_hist_names(circ_lbl)
            race_sub = hist_df[(hist_df["season"] == yr) & (hist_df["circuit"].isin(hist_names))].sort_values("final_position")
            if not race_sub.empty:
                podium_lines = []
                for _, r in race_sub.head(5).iterrows():
                    podium_lines.append(f"* **P{int(r['final_position'])}: {r['driver']} ({r['team']})** — Started Grid P{int(r['grid_position'])}")
                return f"### 🏁 {yr} {hist_names[0]} Results ({circ_lbl})\n" + "\n".join(podium_lines)

    # 5. Historical Career / Multi-Season Stats for a Driver or Team (when a season or "career"/"all time"/"stats" is asked)
    if (driver_found or team_found) and (seasons_found or any(k in q_lower for k in ["how many wins", "stats", "record", "2022", "2023", "2024", "2025", "2026", "history", "total"])):
        sub = hist_df.copy()
        scope_lbl = "2022–2026 Dataset"
        if seasons_found:
            sub = sub[sub["season"].isin(seasons_found)]
            scope_lbl = f"{', '.join(str(y) for y in seasons_found)} Season"
        if driver_found:
            d_sub = sub[sub["driver"] == driver_found]
            if not d_sub.empty:
                wins = int((d_sub["final_position"] == 1).sum())
                pods = int((d_sub["final_position"] <= 3).sum())
                poles = int((d_sub["grid_position"] == 1).sum())
                avg_fin = float(d_sub["final_position"].mean())
                full_name = DRIVER_FULL_NAMES.get(driver_found, driver_found)
                latest_team = d_sub.iloc[-1]["team"]
                return f"### 🏎️ {full_name} (`{driver_found}`) — {scope_lbl} Statistics\n* **Latest Team:** {latest_team}\n* **Entries Logged:** {len(d_sub)} Grands Prix\n* **Race Wins (P1):** {wins} | **Podiums:** {pods} | **Pole Starts (Grid P1):** {poles}\n* **Average Finish:** P{avg_fin:.2f}"
        if team_found:
            t_sub = sub[sub["team"].str.contains(team_found, case=False, na=False)]
            if not t_sub.empty:
                wins = int((t_sub["final_position"] == 1).sum())
                pods = int((t_sub["final_position"] <= 3).sum())
                poles = int((t_sub["grid_position"] == 1).sum())
                return f"### 🏢 {team_found} — {scope_lbl} Constructor Statistics\n* **Race Wins (P1):** {wins} | **Podium Finishes:** {pods} | **Pole Starts:** {poles}\n* **Car Entries Logged:** {len(t_sub)}"

    return ""


def build_rag_packet_for_llm(
    user_question: str,
    circuit_name: str,
    session_type: str,
    pred_df: pd.DataFrame,
    q_df: pd.DataFrame,
    fp_df: pd.DataFrame,
    session_data: pd.DataFrame
) -> str:
    """Builds a structured RAG snapshot from dataset + circuits to ground live Gemini answers."""
    circuits_found = detect_circuits(user_question)
    seasons_found = detect_seasons(user_question)
    driver_found = detect_driver(user_question)
    team_found = detect_team(user_question)

    rag_extra = query_historical_race_data(user_question, circuits_found, seasons_found, driver_found, team_found)
    parts = []
    if rag_extra:
        parts.append(f"[Cross-Season / Dataset Retrieval]:\n{rag_extra}")

    # Inject Qatar 2026 summary if Lusail/Qatar is active or referenced
    qatar_data = get_qatar_data()
    if qatar_data and ("qatar" in circuit_name.lower() or "lusail" in circuit_name.lower() or "qatar" in user_question.lower()):
        meta_q = qatar_data.get("meta", {})
        parts.append(f"[Official 2026 Qatar GP Strategy Notes]: {meta_q.get('strategy_notes', '')}")

    if session_data is not None and not session_data.empty and "final_position" in session_data.columns:
        cols = [c for c in ["final_position", "driver", "team", "grid_position"] if c in session_data.columns]
        parts.append("[Active Circuit Actual Classification]:\n" + session_data.sort_values("final_position").head(10)[cols].to_string(index=False))

    if pred_df is not None and not pred_df.empty:
        cols = [c for c in ["predicted_rank", "driver", "team", "grid_position", "win_prob", "podium_prob"] if c in pred_df.columns]
        parts.append("[Active Circuit AI Race Predictions]:\n" + pred_df.head(8)[cols].to_string(index=False))

    if q_df is not None and not q_df.empty:
        cols = [c for c in ["q_rank", "driver", "team", "lap_time", "gap_to_pole", "phase"] if c in q_df.columns]
        parts.append("[Active Qualifying Simulation]:\n" + q_df.head(6)[cols].to_string(index=False))

    if fp_df is not None and not fp_df.empty:
        cols = [c for c in ["fp_rank", "driver", "team", "flying_lap_time", "gap_to_p1", "long_run_time", "speed_trap_kmh"] if c in fp_df.columns]
        parts.append("[Active Free Practice Simulation]:\n" + fp_df.head(6)[cols].to_string(index=False))

    return "\n\n".join(parts)

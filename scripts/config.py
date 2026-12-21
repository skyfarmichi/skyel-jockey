"""Shared configuration, endpoints, and parsing constants for HKJC Quant v2.0."""

from __future__ import annotations

from pathlib import Path
from typing import Dict, List, Tuple

# ---------------------------------------------------------------------------
# Filesystem paths
# ---------------------------------------------------------------------------
ROOT_DIR = Path(__file__).resolve().parent.parent
SCHEMA_PATH = ROOT_DIR / "schema.sql"
DATA_DIR = ROOT_DIR / "data"
RAW_DIR = DATA_DIR / "raw"
PROCESSED_DIR = DATA_DIR / "processed"
LIVE_DIR = DATA_DIR / "live"
MODELS_DIR = ROOT_DIR / "models"
DEFAULT_DB_PATH = PROCESSED_DIR / "hkjc_quant.sqlite"

for _d in (RAW_DIR, PROCESSED_DIR, LIVE_DIR, MODELS_DIR):
    _d.mkdir(parents=True, exist_ok=True)

# ---------------------------------------------------------------------------
# HKJC & HKO public endpoints (no non-existent private/groom fields)
# ---------------------------------------------------------------------------
HKJC_RESULTS_URL = "https://racing.hkjc.com/racing/information/English/Racing/LocalResults.aspx"
HKJC_RACECARD_URL = "https://racing.hkjc.com/racing/information/English/Racing/RaceCard.aspx"
HKJC_ODDS_GRAPHQL_URL = "https://info.cld.hkjc.com/graphql/base/"

# HKO Open Data (data.gov.hk / weather.gov.hk)
HKO_CURRENT_WEATHER_URL = "https://data.weather.gov.hk/weatherAPI/opendata/weather.php"
HKO_DAILY_WEATHER_URL = "https://www.hko.gov.hk/cis/dailyExtract/dailyExtract_{year}{month:02d}.xml"

# Mapping from HKJC racecourse to nearest HKO station
RACECOURSE_TO_HKO_STATION: Dict[str, Dict[str, str]] = {
    "ST": {"code": "ST", "hko_name": "Sha Tin"},
    "HV": {"code": "KP", "hko_name": "King's Park"},
}

# ---------------------------------------------------------------------------
# Polite scraping & retry policy
# ---------------------------------------------------------------------------
HTTP_HEADERS: Dict[str, str] = {
    "User-Agent": (
        "Mozilla/5.0 (compatible; HKJCQuantResearchBot/2.0; "
        "+https://github.com/example/skyel-jockey)"
    ),
    "Accept": "text/html,application/xhtml+xml,application/json;q=0.9,*/*;q=0.8",
    "Accept-Language": "en-US,en;q=0.9",
}

REQUEST_TIMEOUT_SEC = 20
RATE_LIMIT_MIN_SEC = 1.2
RATE_LIMIT_MAX_SEC = 2.6
MAX_RETRIES = 4
BACKOFF_BASE_SEC = 2.0

# ---------------------------------------------------------------------------
# Odds snapshot buckets (mins_to_post target window)
# ---------------------------------------------------------------------------
ODDS_BUCKETS: List[Tuple[str, float, float]] = [
    ("T-180m", 150.0, 240.0),
    ("T-60m", 45.0, 90.0),
    ("T-15m", 10.0, 25.0),
    ("T-5m", 3.0, 8.0),
    ("T-1m", 0.0, 2.5),
]

# ---------------------------------------------------------------------------
# Canonical ordinal maps
# ---------------------------------------------------------------------------
CLASS_RANK_MAP: Dict[str, int] = {
    "G1": 10,
    "G2": 9,
    "G3": 8,
    "4YO": 7,
    "CLASS 1": 6,
    "CLASS 2": 5,
    "CLASS 3": 4,
    "CLASS 4": 3,
    "CLASS 5": 2,
    "GRIFFIN": 1,
}

GOING_CANONICAL_MAP: Dict[str, str] = {
    "GOOD TO FIRM": "GF",
    "GOOD": "G",
    "GOOD TO YIELDING": "GY",
    "YIELDING": "Y",
    "YIELDING TO SOFT": "YS",
    "SOFT": "S",
    "HEAVY": "H",
    "FAST": "FT",
    "WET FAST": "WF",
    "WET SLOW": "WS",
    "SLOW": "SL",
    "GF": "GF",
    "G": "G",
    "GY": "GY",
    "Y": "Y",
    "YS": "YS",
    "S": "S",
    "H": "H",
    "FT": "FT",
    "GD": "GD",
    "WF": "WF",
    "WS": "WS",
}

NON_FINISH_STATUSES = {"SCR", "WV", "PU", "DNF", "UR", "FE", "DISQ", "TNP"}

# Rule-based incident report tags (LLM batch hook can overwrite with tag_source='LLM')
INCIDENT_TAG_PATTERNS: Dict[str, Tuple[str, ...]] = {
    "slow_away": ("slow to begin", "slowly away", "awkwardly away", "missed the start"),
    "checked": ("checked", "steadied", "crowded", "squeezed", "hampered", "blocked", "held up"),
    "wide_trip": ("wide without cover", "raced wide", "three wide", "four wide", "3 wide", "4 wide"),
    "bumped": ("bumped", "contact", "shifted in", "shifted out"),
    "lame": ("lame", "unsound", "abnormality"),
    "bled": ("bled", "blood in trachea", "internal bleeding"),
    "lost_plate": ("lost plate", "lost its left", "lost its right"),
}

# HKJC pari-mutuel takeout assumption (used in Phase 5 backtest)
HKJC_WIN_TAKEOUT = 0.175
HKJC_PLACE_TAKEOUT = 0.175


def assign_odds_bucket(mins_to_post: float | None) -> str:
    """Map minutes-to-post into canonical snapshot bucket labels."""
    if mins_to_post is None:
        return "LIVE"
    for label, lo, hi in ODDS_BUCKETS:
        if lo <= mins_to_post <= hi:
            return label
    return "LIVE"


def hk_season_for_date(iso_date: str) -> str:
    """Return HKJC racing season string (Sept–July), e.g. '2026/27'."""
    year = int(iso_date[:4])
    month = int(iso_date[5:7])
    if month >= 8:
        return f"{year}/{(year + 1) % 100:02d}"
    return f"{year - 1}/{year % 100:02d}"

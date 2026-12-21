"""Hong Kong Observatory (HKO) weather ingestion for ST (Sha Tin) & HV (King's Park).

Supports:
  - Live/current race-day weather via `data.weather.gov.hk` open data JSON API.
  - Pure JSON parsing helpers for unit testing and offline backfills.
"""

from __future__ import annotations

import argparse
import logging
from datetime import date, datetime, timezone
from typing import Any, Dict, List, Optional

import requests

from scripts.config import (
    DEFAULT_DB_PATH,
    HKO_CURRENT_WEATHER_URL,
    HTTP_HEADERS,
    RACECOURSE_TO_HKO_STATION,
    REQUEST_TIMEOUT_SEC,
)
from scripts.db import get_connection, init_db, set_checkpoint, upsert_weather

logger = logging.getLogger("hkjc.weather")


def _match_station_value(records: List[Dict[str, Any]], station_name: str, field: str = "value") -> Optional[float]:
    for item in records:
        place = str(item.get("place", "")).strip().lower()
        if station_name.lower() in place:
            val = item.get(field)
            if val is None or val == "":
                return None
            try:
                return float(val)
            except (TypeError, ValueError):
                return None
    return None


def parse_hko_current_report(payload: Dict[str, Any], race_date: Optional[str] = None) -> List[Dict[str, Any]]:
    """
    Extract ST (Sha Tin) and KP (King's Park for HV) observations from HKO
    `dataType=rhrread&lang=en` JSON payload.
    """
    obs_date = race_date or datetime.now(timezone.utc).strftime("%Y-%m-%d")
    obs_time = payload.get("updateTime") or datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:00:00Z")

    temp_data = (payload.get("temperature") or {}).get("data") or []
    hum_data = (payload.get("humidity") or {}).get("data") or []
    rain_data = (payload.get("rainfall") or {}).get("data") or []

    results: List[Dict[str, Any]] = []
    for _course, st in RACECOURSE_TO_HKO_STATION.items():
        station_name = st["hko_name"]
        station_code = st["code"]
        temp_c = _match_station_value(temp_data, station_name, "value")
        humidity = _match_station_value(hum_data, station_name, "value") or _match_station_value(
            hum_data, "Hong Kong Observatory", "value"
        )
        # HKO rainfall uses 'max' for regional district mm
        rainfall = _match_station_value(rain_data, station_name, "max")
        if rainfall is None and rain_data:
            rainfall = _match_station_value(rain_data, "Yau Tsim Mong" if station_code == "KP" else "Sha Tin", "max")

        results.append(
            {
                "race_date": obs_date,
                "station_code": station_code,
                "obs_time_utc": obs_time,
                "rainfall_mm": rainfall if rainfall is not None else 0.0,
                "avg_temp_c": temp_c,
                "humidity_pct": humidity,
                "wind_speed_kmh": None,
                "wind_dir_deg": None,
                "source": "HKO_RHRREAD",
            }
        )
    return results


def fetch_and_store_live_weather(
    race_date: Optional[str] = None,
    db_path: str = str(DEFAULT_DB_PATH),
) -> List[Dict[str, Any]]:
    """Fetch current HKO weather observations and persist to database."""
    init_db(db_path)
    resp = requests.get(
        HKO_CURRENT_WEATHER_URL,
        params={"dataType": "rhrread", "lang": "en"},
        headers=HTTP_HEADERS,
        timeout=REQUEST_TIMEOUT_SEC,
    )
    resp.raise_for_status()
    observations = parse_hko_current_report(resp.json(), race_date=race_date)
    with get_connection(db_path) as conn:
        for obs in observations:
            upsert_weather(conn, obs)
        set_checkpoint(
            conn,
            "fetch_hko_weather",
            race_date or date.today().isoformat(),
            "OK",
            len(observations),
        )
    logger.info("Stored %d HKO weather observations.", len(observations))
    return observations


def main() -> None:
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(name)s: %(message)s")
    parser = argparse.ArgumentParser(description="Fetch HKO weather for ST & HV.")
    parser.add_argument("--date", default=date.today().isoformat(), help="ISO YYYY-MM-DD")
    parser.add_argument("--db-path", default=str(DEFAULT_DB_PATH))
    args = parser.parse_args()
    fetch_and_store_live_weather(args.date, args.db_path)


if __name__ == "__main__":
    main()

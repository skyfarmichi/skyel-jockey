"""Daily HKJC racecard ingestion & real-time race-day change detector.

Modes:
  - racecard: Fetches upcoming declared runners, draw, weight, gear, going, rail.
              Strictly keeps all post-race columns NULL to prevent leakage.
              Detects and logs late_scratching, jockey_substitution, gear_change,
              going_change, rail_change, weight_change into `race_day_changes`.
  - results:  Delegates to fetch_hkjc_history for post-race result persistence.
"""

from __future__ import annotations

import argparse
import logging
import re
from datetime import date
from typing import Any, Dict, List, Optional, Tuple

import requests
from bs4 import BeautifulSoup

from scripts.config import DEFAULT_DB_PATH, HKJC_RACECARD_URL, hk_season_for_date
from scripts.db import (
    get_connection,
    init_db,
    record_race_day_change,
    set_checkpoint,
    upsert_race,
    upsert_runners,
)
from scripts.fetch_hkjc_history import (
    _extract_query_param,
    _safe_float,
    _safe_int,
    fetch_html_with_backoff,
    ingest_date_range,
    parse_class_rank,
    parse_going,
)

logger = logging.getLogger("hkjc.daily")


# ---------------------------------------------------------------------------
# Change Detection (pure DB diff, unit-testable)
# ---------------------------------------------------------------------------

def detect_and_record_changes(
    conn,
    incoming_race: Dict[str, Any],
    incoming_runners: List[Dict[str, Any]],
) -> List[Dict[str, Any]]:
    """
    Compare incoming racecard state against existing DB records and record
    any real-time changes into `race_day_changes`.
    """
    race_id = incoming_race["race_id"]
    detected: List[Dict[str, Any]] = []

    old_race = conn.execute("SELECT going, rail_config FROM races WHERE race_id = ?", (race_id,)).fetchone()
    if old_race is not None:
        if incoming_race.get("going") and old_race["going"] and incoming_race["going"] != old_race["going"]:
            record_race_day_change(conn, race_id, "going_change", old_race["going"], incoming_race["going"])
            detected.append({"type": "going_change", "old": old_race["going"], "new": incoming_race["going"]})
        if (
            incoming_race.get("rail_config")
            and old_race["rail_config"]
            and incoming_race["rail_config"] != old_race["rail_config"]
        ):
            record_race_day_change(conn, race_id, "rail_change", old_race["rail_config"], incoming_race["rail_config"])
            detected.append({"type": "rail_change", "old": old_race["rail_config"], "new": incoming_race["rail_config"]})

    old_runners = {
        row["horse_id"]: row
        for row in conn.execute(
            """
            SELECT horse_id, jockey_id, jockey_name, gear, scratched_flag, actual_weight
            FROM runners WHERE race_id = ?
            """,
            (race_id,),
        ).fetchall()
    }

    for r in incoming_runners:
        hid = r["horse_id"]
        old = old_runners.get(hid)
        if old is None:
            continue

        if int(r.get("scratched_flag", 0)) == 1 and int(old["scratched_flag"]) == 0:
            record_race_day_change(conn, race_id, "late_scratching", "ACTIVE", "SCRATCHED", horse_id=hid)
            detected.append({"type": "late_scratching", "horse_id": hid})

        old_j = old["jockey_id"] or old["jockey_name"]
        new_j = r.get("jockey_id") or r.get("jockey_name")
        if old_j and new_j and old_j != new_j:
            record_race_day_change(conn, race_id, "jockey_substitution", str(old_j), str(new_j), horse_id=hid)
            detected.append({"type": "jockey_substitution", "horse_id": hid, "old": old_j, "new": new_j})

        old_gear = (old["gear"] or "").strip()
        new_gear = (r.get("gear") or "").strip()
        if old_gear != new_gear and new_gear:
            record_race_day_change(conn, race_id, "gear_change", old_gear or None, new_gear, horse_id=hid)
            detected.append({"type": "gear_change", "horse_id": hid, "old": old_gear, "new": new_gear})

        if (
            old["actual_weight"] is not None
            and r.get("actual_weight") is not None
            and float(old["actual_weight"]) != float(r["actual_weight"])
        ):
            record_race_day_change(
                conn,
                race_id,
                "weight_change",
                str(old["actual_weight"]),
                str(r["actual_weight"]),
                horse_id=hid,
            )
            detected.append({"type": "weight_change", "horse_id": hid})

    return detected


# ---------------------------------------------------------------------------
# Racecard HTML Parser
# ---------------------------------------------------------------------------

def parse_racecard_page(
    html: str,
    race_date: str,
    racecourse: str,
    race_no: int,
) -> Tuple[Optional[Dict[str, Any]], List[Dict[str, Any]], List[str]]:
    """Parse one HKJC RaceCard.aspx page. Post-race fields remain strictly NULL."""
    soup = BeautifulSoup(html, "lxml")
    warnings: List[str] = []

    card_table = (
        soup.select_one("table.starter")
        or soup.select_one("div.starter table")
    )
    if card_table is None:
        for tbl in soup.find_all("table"):
            hdr = tbl.get_text(" ", strip=True).lower()
            if "horse no" in hdr and "jockey" in hdr and "trainer" in hdr and "draw" in hdr:
                card_table = tbl
                break
    if card_table is None:
        return None, [], ["Missing table.starter on racecard page"]

    header_div = soup.select_one("div.margin_top10") or soup
    header_text = header_div.get_text(" ", strip=True)

    dist_m = re.search(r"(\d{3,4})\s*M", header_text, flags=re.IGNORECASE)
    distance = int(dist_m.group(1)) if dist_m else 1200
    surface = "AWT" if "ALL WEATHER" in header_text.upper() else "Turf"
    rail_m = re.search(r'"([ABC](?:\+\d)?)"\s*Course', header_text, flags=re.IGNORECASE)
    rail_config = rail_m.group(1).upper() if (rail_m and surface == "Turf") else None
    class_m = re.search(r"(Class\s+\d|Group\s+\w+|Griffin|4YO)", header_text, flags=re.IGNORECASE)
    race_class = class_m.group(1) if class_m else "Unknown"
    going_m = re.search(r"Going\s*:\s*([A-Z\s]+?)(?:\s+Course|\s+Prize|$)", header_text, flags=re.IGNORECASE)
    going = parse_going(going_m.group(1)) if going_m else None

    race_id = f"{race_date}_{racecourse}_R{race_no:02d}"
    race: Dict[str, Any] = {
        "race_id": race_id,
        "season": hk_season_for_date(race_date),
        "race_date": race_date,
        "race_no": race_no,
        "racecourse": racecourse,
        "distance": distance,
        "surface": surface,
        "rail_config": rail_config,
        "race_class": race_class,
        "class_rank": parse_class_rank(race_class),
        "going": going,
        "status": "SCHEDULED",
    }

    runners: List[Dict[str, Any]] = []
    tbody = card_table.find("tbody") or card_table
    for tr in tbody.find_all("tr"):
        tds = tr.find_all("td")
        if len(tds) < 10:
            continue
        horse_no = _safe_int(tds[0].get_text(strip=True))
        if horse_no is None:
            continue

        row_text_upper = tr.get_text(" ", strip=True).upper()
        scratched_flag = 1 if ("SCRATCHED" in row_text_upper or "WITHDRAWN" in row_text_upper) else 0

        horse_a = tds[3].find("a")
        horse_name = horse_a.get_text(strip=True) if horse_a else tds[3].get_text(strip=True)
        horse_id = _extract_query_param(horse_a["href"], "HorseId") if horse_a and horse_a.has_attr("href") else None
        if not horse_id:
            horse_id = f"UNK_{re.sub(r'[^A-Z0-9]', '', horse_name.upper())}"

        actual_weight = _safe_float(tds[5].get_text(strip=True))
        jockey_a = tds[6].find("a")
        jockey_name = jockey_a.get_text(strip=True) if jockey_a else tds[6].get_text(strip=True)
        jockey_id = _extract_query_param(jockey_a["href"], "JockeyId") if jockey_a and jockey_a.has_attr("href") else None

        draw = _safe_int(tds[8].get_text(strip=True)) if len(tds) > 8 else None
        trainer_a = tds[9].find("a") if len(tds) > 9 else None
        trainer_name = trainer_a.get_text(strip=True) if trainer_a else (tds[9].get_text(strip=True) if len(tds) > 9 else None)
        trainer_id = (
            _extract_query_param(trainer_a["href"], "TrainerId")
            if trainer_a and trainer_a.has_attr("href")
            else None
        )
        rating = _safe_int(tds[11].get_text(strip=True)) if len(tds) > 11 else None
        declared_hw = _safe_float(tds[13].get_text(strip=True)) if len(tds) > 13 else None
        gear = tds[-1].get_text(strip=True) if len(tds) > 14 else None

        runners.append(
            {
                "race_id": race_id,
                "horse_id": horse_id,
                "horse_no": horse_no,
                "horse_name": horse_name,
                "jockey_id": jockey_id,
                "jockey_name": jockey_name,
                "trainer_id": trainer_id,
                "trainer_name": trainer_name,
                "draw": draw,
                "actual_weight": actual_weight,
                "declared_horse_weight": declared_hw,
                "rating": rating,
                "gear": gear if gear and gear != "---" else None,
                "scratched_flag": scratched_flag,
                # Strictly NULL pre-race
                "finish_position": None,
                "finish_status": "SCR" if scratched_flag else None,
                "lbw": None,
                "lbw_raw": None,
                "running_position_json": None,
                "wide_trip_positions_json": None,
                "finish_time_sec": None,
                "win_odds": None,
                "final_place_odds": None,
            }
        )

    race["total_runners"] = sum(1 for r in runners if not r["scratched_flag"])
    return race, runners, warnings


def ingest_daily_racecard(
    race_date: str,
    racecourse: Optional[str] = None,
    db_path: str = str(DEFAULT_DB_PATH),
    max_races: int = 11,
) -> Dict[str, Any]:
    """Fetch upcoming racecard(s) and record detected race-day changes."""
    init_db(db_path)
    session = requests.Session()
    hkjc_date = race_date.replace("-", "/")
    courses = [racecourse] if racecourse else ["ST", "HV"]
    summary = {"races": 0, "changes": 0, "warnings": []}

    for course in courses:
        for race_no in range(1, max_races + 1):
            params = {"RaceDate": hkjc_date, "Racecourse": course, "RaceNo": race_no}
            try:
                html = fetch_html_with_backoff(session, HKJC_RACECARD_URL, params)
            except Exception as exc:
                logger.warning("Failed fetching racecard %s R%d: %s", course, race_no, exc)
                break
            race, runners, warns = parse_racecard_page(html, race_date, course, race_no)
            summary["warnings"].extend(warns)
            if race is None:
                break
            with get_connection(db_path) as conn:
                changes = detect_and_record_changes(conn, race, runners)
                upsert_race(conn, race)
                upsert_runners(conn, runners)
            summary["races"] += 1
            summary["changes"] += len(changes)

        with get_connection(db_path) as conn:
            set_checkpoint(
                conn,
                "fetch_hkjc_daily",
                f"{race_date}_{course}",
                "OK" if summary["races"] > 0 else "EMPTY",
                summary["races"],
            )

    return summary


def main() -> None:
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(name)s: %(message)s")
    parser = argparse.ArgumentParser(description="Daily HKJC racecard & results ingestion.")
    parser.add_argument("--mode", choices=["racecard", "results"], default="racecard")
    parser.add_argument("--date", default=date.today().isoformat(), help="ISO YYYY-MM-DD")
    parser.add_argument("--racecourse", choices=["ST", "HV"], default=None)
    parser.add_argument("--db-path", default=str(DEFAULT_DB_PATH))
    args = parser.parse_args()

    if args.mode == "racecard":
        res = ingest_daily_racecard(args.date, args.racecourse, args.db_path)
        logger.info("Racecard ingestion done: %s", res)
    else:
        n = ingest_date_range(args.date, args.date, args.db_path, resume=False)
        logger.info("Post-race results ingestion done: %d races", n)


if __name__ == "__main__":
    main()

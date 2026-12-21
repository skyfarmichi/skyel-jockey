"""Idempotent HKJC historical results scraper (10 seasons, checkpoint/resume).

Fetches race-level metadata, runner-level results, sectional/wide-trip info
when available, dividends, and racing incident reports from public HKJC pages.
Includes polite rate limiting, exponential backoff, and HTML schema-drift alerts.
"""

from __future__ import annotations

import argparse
import logging
import random
import re
import time
from datetime import date, datetime, timedelta
from typing import Any, Dict, List, Optional, Tuple
from urllib.parse import parse_qs, urlparse

import requests
from bs4 import BeautifulSoup

from scripts.config import (
    BACKOFF_BASE_SEC,
    CLASS_RANK_MAP,
    DEFAULT_DB_PATH,
    GOING_CANONICAL_MAP,
    HKJC_RESULTS_URL,
    HTTP_HEADERS,
    INCIDENT_TAG_PATTERNS,
    MAX_RETRIES,
    NON_FINISH_STATUSES,
    RATE_LIMIT_MAX_SEC,
    RATE_LIMIT_MIN_SEC,
    REQUEST_TIMEOUT_SEC,
    hk_season_for_date,
)
from scripts.db import (
    get_checkpoint,
    get_connection,
    init_db,
    set_checkpoint,
    upsert_dividends,
    upsert_incident_report,
    upsert_race,
    upsert_runners,
)

logger = logging.getLogger("hkjc.history")


# ---------------------------------------------------------------------------
# Pure Parsers (unit-testable, zero network)
# ---------------------------------------------------------------------------

def parse_lbw(raw: Optional[str]) -> Optional[float]:
    """Convert HKJC LBW string (e.g. 'SH', 'NK', '1-1/4', '2', '---') to float lengths."""
    if raw is None:
        return None
    s = raw.strip().upper().replace("\u00a0", " ")
    if not s or s in {"-", "---", "N/A", "ML"}:
        return 0.0 if s == "-" else None
    special = {
        "DH": 0.0,
        "NO": 0.05,
        "SH": 0.10,
        "HD": 0.20,
        "NK": 0.25,
        "SNK": 0.25,
    }
    if s in special:
        return special[s]
    # Handle mixed fractions like '1-1/4' or '2 1/2' or simple '3/4'
    s = s.replace(" ", "-")
    try:
        if "-" in s:
            whole_str, frac_str = s.split("-", 1)
            whole = float(whole_str)
            if "/" in frac_str:
                num, den = frac_str.split("/", 1)
                return round(whole + float(num) / float(den), 4)
            return round(whole, 4)
        if "/" in s:
            num, den = s.split("/", 1)
            return round(float(num) / float(den), 4)
        return round(float(s), 4)
    except ValueError:
        return None


def parse_finish_time(raw: Optional[str]) -> Optional[float]:
    """Convert HKJC time string (e.g. '1:22.45' or '56.12') to seconds."""
    if not raw:
        return None
    s = raw.strip()
    if not s or s in {"---", "-"}:
        return None
    try:
        if ":" in s:
            mins, secs = s.split(":", 1)
            return round(int(mins) * 60.0 + float(secs), 3)
        return round(float(s), 3)
    except ValueError:
        return None


def parse_class_rank(race_class: str) -> Optional[int]:
    """Map race class text to ordinal numeric rank."""
    upper = race_class.upper()
    for key, rank in CLASS_RANK_MAP.items():
        if key in upper:
            return rank
    return None


def parse_going(raw: Optional[str]) -> Optional[str]:
    """Canonicalize HKJC going description."""
    if not raw:
        return None
    cleaned = re.sub(r"\s+", " ", raw.strip().upper())
    for key, code in GOING_CANONICAL_MAP.items():
        if cleaned == key:
            return code
    return cleaned[:4]


def parse_running_position(raw: Optional[str]) -> Tuple[List[int], List[str]]:
    """Extract running positions (integers) and optional wide-trip labels (e.g. '3W')."""
    if not raw:
        return [], []
    tokens = re.findall(r"\d+W|\d+", raw.upper())
    positions: List[int] = []
    wide_labels: List[str] = []
    for tok in tokens:
        if tok.endswith("W"):
            wide_labels.append(tok)
        else:
            positions.append(int(tok))
    return positions, wide_labels


def extract_incident_tags(raw_report: str) -> Dict[str, int]:
    """Rule-based structured tag extraction from racing incident report text."""
    text = raw_report.lower()
    return {
        tag: int(any(pat in text for pat in patterns))
        for tag, patterns in INCIDENT_TAG_PATTERNS.items()
    }


def _extract_query_param(href: str, key: str) -> Optional[str]:
    if not href:
        return None
    qs = parse_qs(urlparse(href).query)
    vals = qs.get(key)
    return vals[0] if vals else None


def _safe_float(text: Optional[str]) -> Optional[float]:
    if not text:
        return None
    cleaned = text.strip().replace(",", "")
    if not cleaned or cleaned in {"---", "-", "N/A"}:
        return None
    try:
        return float(cleaned)
    except ValueError:
        return None


def _safe_int(text: Optional[str]) -> Optional[int]:
    val = _safe_float(text)
    return int(val) if val is not None else None


# ---------------------------------------------------------------------------
# Polite HTTP Client
# ---------------------------------------------------------------------------

def fetch_html_with_backoff(session: requests.Session, url: str, params: Dict[str, Any]) -> str:
    """HTTP GET with polite jitter and exponential backoff retries."""
    last_err: Optional[Exception] = None
    for attempt in range(1, MAX_RETRIES + 1):
        try:
            resp = session.get(url, params=params, headers=HTTP_HEADERS, timeout=REQUEST_TIMEOUT_SEC)
            if resp.status_code == 429 or 500 <= resp.status_code < 600:
                raise requests.HTTPError(f"HTTP {resp.status_code}", response=resp)
            resp.raise_for_status()
            return resp.text
        except Exception as exc:
            last_err = exc
            sleep_s = BACKOFF_BASE_SEC ** attempt + random.uniform(0.2, 0.9)
            logger.warning("Attempt %d/%d failed for %s (%s). Sleeping %.1fs", attempt, MAX_RETRIES, params, exc, sleep_s)
            time.sleep(sleep_s)
    raise RuntimeError(f"Failed to fetch {url} with params {params}: {last_err}")


# ---------------------------------------------------------------------------
# HTML Parser with Schema-Change Detection
# ---------------------------------------------------------------------------

def parse_results_page(
    html: str,
    race_date: str,
    racecourse: str,
    race_no: int,
) -> Tuple[Optional[Dict[str, Any]], List[Dict[str, Any]], List[Dict[str, Any]], List[Dict[str, Any]], List[str]]:
    """
    Parse one HKJC LocalResults.aspx page.
    Returns: (race_dict, runners, dividends, incidents, schema_warnings)
    """
    soup = BeautifulSoup(html, "lxml")
    warnings: List[str] = []

    page_text = soup.get_text(" ", strip=True)
    if "no information" in page_text.lower() or "racing information is not available" in page_text.lower():
        return None, [], [], [], []

    race_table = (
        soup.select_one("div.race_tab table")
        or soup.select_one("table.table_bd")
    )
    perf_table = (
        soup.select_one("div.performance table")
        or soup.select_one("table.performance")
        or soup.select_one("table.draggable")
    )
    if perf_table is None:
        # Fallback: scan tables for standard HKJC results headers
        for tbl in soup.find_all("table"):
            hdr = tbl.get_text(" ", strip=True).lower()
            if "pla." in hdr and "horse" in hdr and "jockey" in hdr and "trainer" in hdr:
                perf_table = tbl
                break

    if race_table is None or perf_table is None:
        found_classes = [
            f"{t.name}.{'.'.join(t.get('class', []))}"
            for t in soup.find_all("table")[:8]
        ]
        warnings.append(
            f"Missing expected table(s): race_tab={race_table is not None}, "
            f"performance={perf_table is not None}; sample_tables={found_classes}"
        )
        return None, [], [], [], warnings

    # Header metadata parsing
    meta_text = race_table.get_text(" ", strip=True)
    dist_m = re.search(r"(\d{3,4})\s*M", meta_text, flags=re.IGNORECASE)
    distance = int(dist_m.group(1)) if dist_m else 1200
    if not dist_m:
        warnings.append("Distance regex did not match race_tab text.")

    surface = "AWT" if "ALL WEATHER" in meta_text.upper() else "Turf"
    rail_m = re.search(r'"([ABC](?:\+\d)?)"\s*Course', meta_text, flags=re.IGNORECASE)
    rail_config = rail_m.group(1).upper() if (rail_m and surface == "Turf") else None

    class_m = re.search(r"(Class\s+\d|Group\s+\w+|Griffin|4YO)", meta_text, flags=re.IGNORECASE)
    race_class = class_m.group(1) if class_m else "Unknown"

    going_m = re.search(r"Going\s*:\s*([A-Z\s]+?)(?:\s+Course|\s+HK\$|$)", meta_text, flags=re.IGNORECASE)
    going = parse_going(going_m.group(1)) if going_m else None

    prize_m = re.search(r"HK\$\s*([\d,]+)", meta_text)
    prize_money = int(prize_m.group(1).replace(",", "")) if prize_m else None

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
        "prize_money_hkd": prize_money,
        "status": "FINAL",
    }

    # Parse runner rows
    runners: List[Dict[str, Any]] = []
    tbody = perf_table.find("tbody") or perf_table
    for tr in tbody.find_all("tr"):
        tds = tr.find_all("td")
        if len(tds) < 10:
            continue
        pla_raw = tds[0].get_text(strip=True).upper()
        finish_pos = _safe_int(pla_raw)
        finish_status = pla_raw if pla_raw in NON_FINISH_STATUSES else ("FIN" if finish_pos is not None else pla_raw)
        scratched_flag = 1 if pla_raw in {"SCR", "WV"} else 0

        horse_no = _safe_int(tds[1].get_text(strip=True))
        if horse_no is None:
            continue

        horse_cell = tds[2]
        horse_a = horse_cell.find("a")
        horse_name = horse_a.get_text(strip=True) if horse_a else horse_cell.get_text(strip=True)
        horse_id = _extract_query_param(horse_a["href"], "HorseId") if horse_a and horse_a.has_attr("href") else None
        if not horse_id:
            horse_id = f"UNK_{re.sub(r'[^A-Z0-9]', '', horse_name.upper())}"

        jockey_cell = tds[3]
        jockey_a = jockey_cell.find("a")
        jockey_name = jockey_a.get_text(strip=True) if jockey_a else jockey_cell.get_text(strip=True)
        jockey_id = _extract_query_param(jockey_a["href"], "JockeyId") if jockey_a and jockey_a.has_attr("href") else None

        trainer_cell = tds[4]
        trainer_a = trainer_cell.find("a")
        trainer_name = trainer_a.get_text(strip=True) if trainer_a else trainer_cell.get_text(strip=True)
        trainer_id = _extract_query_param(trainer_a["href"], "TrainerId") if trainer_a and trainer_a.has_attr("href") else None

        actual_weight = _safe_float(tds[5].get_text(strip=True))
        declared_hw = _safe_float(tds[6].get_text(strip=True))
        draw = _safe_int(tds[7].get_text(strip=True))
        lbw_raw = tds[8].get_text(strip=True) if len(tds) > 8 else None
        lbw = 0.0 if finish_pos == 1 else parse_lbw(lbw_raw)

        run_pos_raw = tds[9].get_text(" ", strip=True) if len(tds) > 9 else ""
        running_positions, wide_labels = parse_running_position(run_pos_raw)

        finish_time_sec = parse_finish_time(tds[10].get_text(strip=True)) if len(tds) > 10 else None
        win_odds = _safe_float(tds[11].get_text(strip=True)) if len(tds) > 11 else None

        if finish_pos == 1 and finish_time_sec is not None:
            race["race_time_sec"] = finish_time_sec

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
                "scratched_flag": scratched_flag,
                "finish_position": finish_pos,
                "finish_status": finish_status,
                "lbw": lbw,
                "lbw_raw": lbw_raw,
                "running_position_json": running_positions,
                "wide_trip_positions_json": wide_labels if wide_labels else None,
                "finish_time_sec": finish_time_sec,
                "win_odds": win_odds,
            }
        )

    race["total_runners"] = sum(1 for r in runners if not r["scratched_flag"])

    # Parse dividends table (best-effort)
    dividends: List[Dict[str, Any]] = []
    div_table = soup.select_one("div.dividend_tab table")
    pool_map = {
        "WIN": "WIN",
        "PLACE": "PLACE",
        "QUINELLA": "QUINELLA",
        "QUINELLA PLACE": "QUINELLA_PLACE",
        "TIERCE": "TIERCE",
        "TRIO": "TRIO",
        "FORECAST": "FORECAST",
        "FIRST 4": "FIRST_4",
        "QUARTET": "QUARTET",
    }
    if div_table:
        current_pool: Optional[str] = None
        for tr in div_table.find_all("tr"):
            cells = [td.get_text(" ", strip=True) for td in tr.find_all("td")]
            if len(cells) >= 3:
                pool_key = cells[0].upper()
                if pool_key in pool_map:
                    current_pool = pool_map[pool_key]
                combo, payout_str = cells[1], cells[2]
            elif len(cells) == 2 and current_pool:
                combo, payout_str = cells[0], cells[1]
            else:
                continue
            payout = _safe_float(payout_str)
            if current_pool and payout is not None:
                dividends.append(
                    {
                        "race_id": race_id,
                        "pool_type": current_pool,
                        "combination": combo.replace(" ", ""),
                        "dividend_hkd": payout,
                    }
                )

    # Parse incident reports (optional table)
    incidents: List[Dict[str, Any]] = []
    inc_table = soup.select_one("table.race_incident_report") or soup.select_one("div.race_incident_report table")
    if inc_table:
        horse_no_to_id = {r["horse_no"]: r["horse_id"] for r in runners}
        for tr in inc_table.find_all("tr")[1:]:
            tds = tr.find_all("td")
            if len(tds) < 4:
                continue
            h_no = _safe_int(tds[1].get_text(strip=True))
            report_text = tds[3].get_text(" ", strip=True)
            if h_no in horse_no_to_id and report_text:
                incidents.append(
                    {
                        "race_id": race_id,
                        "horse_id": horse_no_to_id[h_no],
                        "raw_report": report_text,
                        "tags": extract_incident_tags(report_text),
                    }
                )

    return race, runners, dividends, incidents, warnings


# ---------------------------------------------------------------------------
# Ingestion Runner
# ---------------------------------------------------------------------------

def ingest_date_range(
    start_date: str,
    end_date: str,
    db_path: str = str(DEFAULT_DB_PATH),
    resume: bool = True,
    max_races_per_meeting: int = 11,
    meeting_days_only: bool = False,
) -> int:
    """Iterate dates, fetch ST/HV meetings with checkpoint/resume, and persist."""
    init_db(db_path)
    session = requests.Session()
    cur = datetime.strptime(start_date, "%Y-%m-%d").date()
    end = datetime.strptime(end_date, "%Y-%m-%d").date()
    total_written = 0

    while cur <= end:
        # Optional fast mode: Wed(2), Sat(5), Sun(6) only
        if meeting_days_only and cur.weekday() not in (2, 5, 6):
            cur += timedelta(days=1)
            continue
        iso = cur.isoformat()
        hkjc_date = cur.strftime("%Y/%m/%d")
        for course in ("ST", "HV"):
            ckpt_key = f"{iso}_{course}"
            with get_connection(db_path) as conn:
                if resume:
                    existing = get_checkpoint(conn, "fetch_hkjc_history", ckpt_key)
                    if existing and existing["status"] in ("OK", "EMPTY"):
                        continue

            meeting_races = 0
            schema_warnings: List[str] = []
            for race_no in range(1, max_races_per_meeting + 1):
                params = {
                    "RaceDate": hkjc_date,
                    "Racecourse": course,
                    "RaceNo": race_no,
                }
                html = fetch_html_with_backoff(session, HKJC_RESULTS_URL, params)
                race, runners, dividends, incidents, warns = parse_results_page(html, iso, course, race_no)

                if race is None:
                    # Only flag schema warnings if Race 1 itself fails to parse;
                    # missing Race 9/11 on an 8/10-race card is normal end-of-meeting.
                    if race_no == 1 and warns:
                        schema_warnings.extend(warns)
                    break

                schema_warnings.extend(warns)

                with get_connection(db_path) as conn:
                    upsert_race(conn, race)
                    upsert_runners(conn, runners)
                    upsert_dividends(conn, dividends)
                    for inc in incidents:
                        upsert_incident_report(
                            conn, inc["race_id"], inc["horse_id"], inc["raw_report"], inc["tags"], "RULE"
                        )
                meeting_races += 1
                total_written += 1
                time.sleep(random.uniform(RATE_LIMIT_MIN_SEC, RATE_LIMIT_MAX_SEC))

            status = "SCHEMA_WARN" if schema_warnings else ("OK" if meeting_races > 0 else "EMPTY")
            err_msg = "; ".join(schema_warnings)[:500] if schema_warnings else None
            if schema_warnings:
                logger.warning("Schema warnings for %s: %s", ckpt_key, err_msg)
            with get_connection(db_path) as conn:
                set_checkpoint(conn, "fetch_hkjc_history", ckpt_key, status, meeting_races, err_msg)
            logger.info("Meeting %s -> %s (%d races)", ckpt_key, status, meeting_races)

        cur += timedelta(days=1)

    return total_written


def main() -> None:
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(name)s: %(message)s")
    parser = argparse.ArgumentParser(description="Fetch historical HKJC race results.")
    parser.add_argument("--start-date", required=True, help="ISO YYYY-MM-DD")
    parser.add_argument("--end-date", default=date.today().isoformat(), help="ISO YYYY-MM-DD")
    parser.add_argument("--db-path", default=str(DEFAULT_DB_PATH))
    parser.add_argument("--no-resume", action="store_true", help="Re-fetch checkpointed meetings")
    parser.add_argument(
        "--meeting-days-only",
        action="store_true",
        help="Fast mode: check only Wed/Sat/Sun meetings (~2x fewer requests)",
    )
    args = parser.parse_args()
    written = ingest_date_range(
        args.start_date,
        args.end_date,
        args.db_path,
        resume=not args.no_resume,
        meeting_days_only=args.meeting_days_only,
    )
    logger.info("Completed historical ingestion. Races written: %d", written)


if __name__ == "__main__":
    main()

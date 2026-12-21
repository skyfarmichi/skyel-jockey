"""Continuous live odds snapshot collector & normalized probability builder.

Captures win/place odds snapshots (T-180m, T-60m, T-15m, T-5m, T-1m, LIVE),
normalizes implied probabilities strictly across non-scratched runners,
persists time-series to `odds_snapshots`, and exports `data/live/odds_timeseries.json`.
"""

from __future__ import annotations

import argparse
import json
import logging
from datetime import date, datetime, timezone
from pathlib import Path
from typing import Any, Dict, List, Optional

import requests

from scripts.config import (
    DEFAULT_DB_PATH,
    HKJC_ODDS_GRAPHQL_URL,
    HTTP_HEADERS,
    LIVE_DIR,
    REQUEST_TIMEOUT_SEC,
    assign_odds_bucket,
)
from scripts.db import get_connection, init_db, insert_odds_snapshot, utc_now_iso

logger = logging.getLogger("hkjc.live_odds")

WIN_PLACE_ODDS_QUERY = """
query racing($date: String, $venueCode: String, $oddsTypes: [OddsType], $raceNo: Int) {
  raceMeetings(date: $date, venueCode: $venueCode) {
    pmPools(oddsTypes: $oddsTypes, raceNo: $raceNo) {
      id
      status
      oddsType
      oddsNodes {
        combString
        oddsValue
        hotFavourite
      }
    }
  }
}
"""


def normalize_implied_probabilities(
    runners: List[Dict[str, Any]],
) -> List[Dict[str, Any]]:
    """
    Compute raw (1/odds) and normalized implied win probabilities strictly
    across non-scratched runners with valid positive odds.
    Scratched runners get implied_prob_raw=None, implied_prob_norm=0.0.
    """
    raw_probs: Dict[int, float] = {}
    for idx, r in enumerate(runners):
        odds = r.get("win_odds")
        scratched = bool(r.get("scratched_flag", 0))
        if not scratched and odds is not None and float(odds) > 1.0:
            raw_probs[idx] = 1.0 / float(odds)

    total_raw = sum(raw_probs.values())
    out: List[Dict[str, Any]] = []
    for idx, r in enumerate(runners):
        item = dict(r)
        if idx in raw_probs and total_raw > 0:
            item["implied_prob_raw"] = round(raw_probs[idx], 6)
            item["implied_prob_norm"] = round(raw_probs[idx] / total_raw, 6)
        else:
            item["implied_prob_raw"] = None
            item["implied_prob_norm"] = 0.0 if r.get("scratched_flag") else None
        out.append(item)
    return out


def compute_mins_to_post(post_time_utc: Optional[str], now_utc: Optional[datetime] = None) -> Optional[float]:
    """Return minutes remaining until scheduled post time (negative if past off)."""
    if not post_time_utc:
        return None
    ref = now_utc or datetime.now(timezone.utc)
    try:
        post_dt = datetime.fromisoformat(post_time_utc.replace("Z", "+00:00"))
        return round((post_dt - ref).total_seconds() / 60.0, 2)
    except ValueError:
        return None


def fetch_hkjc_graphql_odds(race_date: str, venue_code: str, race_no: int) -> Dict[int, Dict[str, Optional[float]]]:
    """
    Fetch live WIN & PLA odds keyed by horse_no from HKJC public GraphQL endpoint.
    Returns empty dict gracefully on network/schema error so caller never crashes.
    """
    payload = {
        "operationName": "racing",
        "variables": {
            "date": race_date,
            "venueCode": venue_code,
            "oddsTypes": ["WIN", "PLA"],
            "raceNo": race_no,
        },
        "query": WIN_PLACE_ODDS_QUERY,
    }
    try:
        resp = requests.post(
            HKJC_ODDS_GRAPHQL_URL,
            json=payload,
            headers={**HTTP_HEADERS, "Content-Type": "application/json"},
            timeout=REQUEST_TIMEOUT_SEC,
        )
        resp.raise_for_status()
        data = resp.json()
    except Exception as exc:
        logger.warning("HKJC GraphQL odds fetch failed for %s %s R%d: %s", race_date, venue_code, race_no, exc)
        return {}

    result: Dict[int, Dict[str, Optional[float]]] = {}
    meetings = (data.get("data") or {}).get("raceMeetings") or []
    for meeting in meetings:
        for pool in meeting.get("pmPools") or []:
            otype = pool.get("oddsType")
            for node in pool.get("oddsNodes") or []:
                comb = str(node.get("combString", "")).strip()
                if not comb.isdigit():
                    continue
                horse_no = int(comb)
                try:
                    val = float(node.get("oddsValue")) if node.get("oddsValue") else None
                except ValueError:
                    val = None
                entry = result.setdefault(horse_no, {"win_odds": None, "place_odds": None})
                if otype == "WIN":
                    entry["win_odds"] = val
                elif otype == "PLA":
                    entry["place_odds"] = val
    return result


def export_odds_timeseries_json(
    race_date: str,
    db_path: str = str(DEFAULT_DB_PATH),
    output_path: Path = LIVE_DIR / "odds_timeseries.json",
) -> Path:
    """Export compact JSON time-series of live odds snapshots for the web dashboard."""
    with get_connection(db_path) as conn:
        rows = conn.execute(
            """
            SELECT o.race_id, o.horse_id, o.timestamp_utc, o.mins_to_post,
                   o.win_odds, o.place_odds, o.implied_prob_raw,
                   o.implied_prob_norm, o.bucket_label
            FROM odds_snapshots o
            JOIN races r ON r.race_id = o.race_id
            WHERE r.race_date = ?
            ORDER BY o.race_id ASC, o.horse_id ASC, o.timestamp_utc ASC
            """,
            (race_date,),
        ).fetchall()

    grouped: Dict[str, Dict[str, List[Dict[str, Any]]]] = {}
    for row in rows:
        race_map = grouped.setdefault(row["race_id"], {})
        series = race_map.setdefault(row["horse_id"], [])
        series.append(
            {
                "t": row["timestamp_utc"],
                "m": row["mins_to_post"],
                "w": row["win_odds"],
                "p": row["place_odds"],
                "ip_raw": row["implied_prob_raw"],
                "ip": row["implied_prob_norm"],
                "b": row["bucket_label"],
            }
        )

    payload = {
        "race_date": race_date,
        "updated_at_utc": utc_now_iso(),
        "races": grouped,
    }
    output_path.parent.mkdir(parents=True, exist_ok=True)
    output_path.write_text(json.dumps(payload, ensure_ascii=False, separators=(",", ":")), encoding="utf-8")
    return output_path


def capture_live_odds_for_date(
    race_date: str,
    db_path: str = str(DEFAULT_DB_PATH),
    output_path: Path = LIVE_DIR / "odds_timeseries.json",
) -> int:
    """Snapshot live odds for all scheduled/live races on `race_date`."""
    init_db(db_path)
    ts_utc = utc_now_iso()
    now_dt = datetime.now(timezone.utc)
    inserted = 0

    with get_connection(db_path) as conn:
        races = conn.execute(
            """
            SELECT race_id, racecourse, race_no, post_time_utc
            FROM races
            WHERE race_date = ? AND status IN ('SCHEDULED', 'LIVE')
            ORDER BY race_no ASC
            """,
            (race_date,),
        ).fetchall()

        for race in races:
            odds_map = fetch_hkjc_graphql_odds(race_date, race["racecourse"], int(race["race_no"]))
            if not odds_map:
                continue
            runners = [
                dict(r)
                for r in conn.execute(
                    "SELECT horse_id, horse_no, scratched_flag FROM runners WHERE race_id = ?",
                    (race["race_id"],),
                ).fetchall()
            ]
            for r in runners:
                om = odds_map.get(int(r["horse_no"]), {})
                r["win_odds"] = om.get("win_odds")
                r["place_odds"] = om.get("place_odds")

            normed = normalize_implied_probabilities(runners)
            mins_to_post = compute_mins_to_post(race["post_time_utc"], now_dt)
            bucket = assign_odds_bucket(mins_to_post)

            for r in normed:
                if r.get("win_odds") is None and not r.get("scratched_flag"):
                    continue
                insert_odds_snapshot(
                    conn,
                    {
                        "race_id": race["race_id"],
                        "horse_id": r["horse_id"],
                        "timestamp_utc": ts_utc,
                        "mins_to_post": mins_to_post,
                        "win_odds": r.get("win_odds"),
                        "place_odds": r.get("place_odds"),
                        "implied_prob_raw": r.get("implied_prob_raw"),
                        "implied_prob_norm": r.get("implied_prob_norm"),
                        "bucket_label": bucket,
                    },
                )
                inserted += 1

    export_odds_timeseries_json(race_date, db_path, output_path)
    logger.info("Captured %d odds snapshots for %s", inserted, race_date)
    return inserted


def main() -> None:
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(name)s: %(message)s")
    parser = argparse.ArgumentParser(description="Capture HKJC live odds snapshots.")
    parser.add_argument("--date", default=date.today().isoformat(), help="ISO YYYY-MM-DD")
    parser.add_argument("--db-path", default=str(DEFAULT_DB_PATH))
    args = parser.parse_args()
    capture_live_odds_for_date(args.date, args.db_path)


if __name__ == "__main__":
    main()

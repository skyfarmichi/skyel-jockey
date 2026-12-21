"""SQLite / Cloudflare D1 compatible database helpers for HKJC Quant v2.0."""

from __future__ import annotations

import json
import sqlite3
from contextlib import contextmanager
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, Iterable, Iterator, List, Optional, Sequence

from scripts.config import DEFAULT_DB_PATH, SCHEMA_PATH


def utc_now_iso() -> str:
    """Return ISO-8601 UTC timestamp string."""
    return datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")


@contextmanager
def get_connection(db_path: Path | str = DEFAULT_DB_PATH) -> Iterator[sqlite3.Connection]:
    """Open SQLite connection with foreign keys and row factory enabled."""
    path = Path(db_path)
    path.parent.mkdir(parents=True, exist_ok=True)
    conn = sqlite3.connect(str(path))
    conn.row_factory = sqlite3.Row
    conn.execute("PRAGMA foreign_keys = ON;")
    conn.execute("PRAGMA journal_mode = WAL;")
    try:
        yield conn
        conn.commit()
    except Exception:
        conn.rollback()
        raise
    finally:
        conn.close()


def init_db(db_path: Path | str = DEFAULT_DB_PATH, schema_path: Path = SCHEMA_PATH) -> None:
    """Initialize database schema idempotently."""
    schema_sql = schema_path.read_text(encoding="utf-8")
    with get_connection(db_path) as conn:
        conn.executescript(schema_sql)


def _json_or_none(value: Any) -> Optional[str]:
    if value is None:
        return None
    if isinstance(value, str):
        return value
    return json.dumps(value, ensure_ascii=False)


# ---------------------------------------------------------------------------
# Idempotent Upserts
# ---------------------------------------------------------------------------

def upsert_race(conn: sqlite3.Connection, race: Dict[str, Any]) -> None:
    """Insert or update a race-level record."""
    conn.execute(
        """
        INSERT INTO races (
            race_id, season, race_date, race_no, post_time_utc, racecourse,
            distance, surface, rail_config, race_class, class_rank, going,
            total_runners, prize_money_hkd, race_time_sec, sectional_times_json,
            status, updated_at_utc
        ) VALUES (
            :race_id, :season, :race_date, :race_no, :post_time_utc, :racecourse,
            :distance, :surface, :rail_config, :race_class, :class_rank, :going,
            :total_runners, :prize_money_hkd, :race_time_sec, :sectional_times_json,
            :status, :updated_at_utc
        )
        ON CONFLICT(race_id) DO UPDATE SET
            season               = excluded.season,
            post_time_utc        = COALESCE(excluded.post_time_utc, races.post_time_utc),
            distance             = excluded.distance,
            surface              = excluded.surface,
            rail_config          = COALESCE(excluded.rail_config, races.rail_config),
            race_class           = excluded.race_class,
            class_rank           = COALESCE(excluded.class_rank, races.class_rank),
            going                = COALESCE(excluded.going, races.going),
            total_runners        = COALESCE(excluded.total_runners, races.total_runners),
            prize_money_hkd      = COALESCE(excluded.prize_money_hkd, races.prize_money_hkd),
            race_time_sec        = COALESCE(excluded.race_time_sec, races.race_time_sec),
            sectional_times_json = COALESCE(excluded.sectional_times_json, races.sectional_times_json),
            status               = excluded.status,
            updated_at_utc       = excluded.updated_at_utc
        """,
        {
            "race_id": race["race_id"],
            "season": race["season"],
            "race_date": race["race_date"],
            "race_no": int(race["race_no"]),
            "post_time_utc": race.get("post_time_utc"),
            "racecourse": race["racecourse"],
            "distance": int(race["distance"]),
            "surface": race["surface"],
            "rail_config": race.get("rail_config"),
            "race_class": race["race_class"],
            "class_rank": race.get("class_rank"),
            "going": race.get("going"),
            "total_runners": race.get("total_runners"),
            "prize_money_hkd": race.get("prize_money_hkd"),
            "race_time_sec": race.get("race_time_sec"),
            "sectional_times_json": _json_or_none(race.get("sectional_times_json") or race.get("sectional_times")),
            "status": race.get("status", "SCHEDULED"),
            "updated_at_utc": race.get("updated_at_utc") or utc_now_iso(),
        },
    )


def upsert_entity_refs(conn: sqlite3.Connection, runners: Iterable[Dict[str, Any]]) -> None:
    """Populate horses, jockeys, and trainers reference tables idempotently."""
    now = utc_now_iso()
    for r in runners:
        conn.execute(
            """
            INSERT INTO horses (horse_id, horse_name, updated_at_utc)
            VALUES (?, ?, ?)
            ON CONFLICT(horse_id) DO UPDATE SET
                horse_name = excluded.horse_name,
                updated_at_utc = excluded.updated_at_utc
            """,
            (r["horse_id"], r["horse_name"], now),
        )
        if r.get("jockey_id") and r.get("jockey_name"):
            conn.execute(
                """
                INSERT INTO jockeys (jockey_id, jockey_name, updated_at_utc)
                VALUES (?, ?, ?)
                ON CONFLICT(jockey_id) DO UPDATE SET
                    jockey_name = excluded.jockey_name,
                    updated_at_utc = excluded.updated_at_utc
                """,
                (r["jockey_id"], r["jockey_name"], now),
            )
        if r.get("trainer_id") and r.get("trainer_name"):
            conn.execute(
                """
                INSERT INTO trainers (trainer_id, trainer_name, updated_at_utc)
                VALUES (?, ?, ?)
                ON CONFLICT(trainer_id) DO UPDATE SET
                    trainer_name = excluded.trainer_name,
                    updated_at_utc = excluded.updated_at_utc
                """,
                (r["trainer_id"], r["trainer_name"], now),
            )


def upsert_runners(conn: sqlite3.Connection, runners: Sequence[Dict[str, Any]]) -> None:
    """Insert or update runner rows while preserving existing non-null fields."""
    if not runners:
        return
    upsert_entity_refs(conn, runners)
    now = utc_now_iso()
    for r in runners:
        conn.execute(
            """
            INSERT INTO runners (
                race_id, horse_id, horse_no, horse_name, jockey_id, jockey_name,
                trainer_id, trainer_name, draw, actual_weight, declared_horse_weight,
                rating, gear, scratched_flag, finish_position, finish_status,
                lbw, lbw_raw, running_position_json, wide_trip_positions_json,
                sectional_times_json, finish_time_sec, win_odds, final_place_odds,
                updated_at_utc
            ) VALUES (
                :race_id, :horse_id, :horse_no, :horse_name, :jockey_id, :jockey_name,
                :trainer_id, :trainer_name, :draw, :actual_weight, :declared_horse_weight,
                :rating, :gear, :scratched_flag, :finish_position, :finish_status,
                :lbw, :lbw_raw, :running_position_json, :wide_trip_positions_json,
                :sectional_times_json, :finish_time_sec, :win_odds, :final_place_odds,
                :updated_at_utc
            )
            ON CONFLICT(race_id, horse_id) DO UPDATE SET
                horse_no                 = excluded.horse_no,
                horse_name               = excluded.horse_name,
                jockey_id                = COALESCE(excluded.jockey_id, runners.jockey_id),
                jockey_name              = COALESCE(excluded.jockey_name, runners.jockey_name),
                trainer_id               = COALESCE(excluded.trainer_id, runners.trainer_id),
                trainer_name             = COALESCE(excluded.trainer_name, runners.trainer_name),
                draw                     = COALESCE(excluded.draw, runners.draw),
                actual_weight            = COALESCE(excluded.actual_weight, runners.actual_weight),
                declared_horse_weight    = COALESCE(excluded.declared_horse_weight, runners.declared_horse_weight),
                rating                   = COALESCE(excluded.rating, runners.rating),
                gear                     = COALESCE(excluded.gear, runners.gear),
                scratched_flag           = excluded.scratched_flag,
                finish_position          = COALESCE(excluded.finish_position, runners.finish_position),
                finish_status            = COALESCE(excluded.finish_status, runners.finish_status),
                lbw                      = COALESCE(excluded.lbw, runners.lbw),
                lbw_raw                  = COALESCE(excluded.lbw_raw, runners.lbw_raw),
                running_position_json    = COALESCE(excluded.running_position_json, runners.running_position_json),
                wide_trip_positions_json = COALESCE(excluded.wide_trip_positions_json, runners.wide_trip_positions_json),
                sectional_times_json     = COALESCE(excluded.sectional_times_json, runners.sectional_times_json),
                finish_time_sec          = COALESCE(excluded.finish_time_sec, runners.finish_time_sec),
                win_odds                 = COALESCE(excluded.win_odds, runners.win_odds),
                final_place_odds         = COALESCE(excluded.final_place_odds, runners.final_place_odds),
                updated_at_utc           = excluded.updated_at_utc
            """,
            {
                "race_id": r["race_id"],
                "horse_id": r["horse_id"],
                "horse_no": int(r["horse_no"]),
                "horse_name": r["horse_name"],
                "jockey_id": r.get("jockey_id"),
                "jockey_name": r.get("jockey_name"),
                "trainer_id": r.get("trainer_id"),
                "trainer_name": r.get("trainer_name"),
                "draw": r.get("draw"),
                "actual_weight": r.get("actual_weight"),
                "declared_horse_weight": r.get("declared_horse_weight"),
                "rating": r.get("rating"),
                "gear": r.get("gear"),
                "scratched_flag": int(r.get("scratched_flag", 0)),
                "finish_position": r.get("finish_position"),
                "finish_status": r.get("finish_status"),
                "lbw": r.get("lbw"),
                "lbw_raw": r.get("lbw_raw"),
                "running_position_json": _json_or_none(r.get("running_position_json") or r.get("running_position")),
                "wide_trip_positions_json": _json_or_none(
                    r.get("wide_trip_positions_json") or r.get("wide_trip_positions")
                ),
                "sectional_times_json": _json_or_none(r.get("sectional_times_json") or r.get("sectional_times")),
                "finish_time_sec": r.get("finish_time_sec"),
                "win_odds": r.get("win_odds"),
                "final_place_odds": r.get("final_place_odds"),
                "updated_at_utc": r.get("updated_at_utc") or now,
            },
        )


def upsert_dividends(conn: sqlite3.Connection, dividends: Sequence[Dict[str, Any]]) -> None:
    """Insert or update pari-mutuel dividend records."""
    now = utc_now_iso()
    for d in dividends:
        conn.execute(
            """
            INSERT INTO dividends (race_id, pool_type, combination, dividend_hkd, updated_at_utc)
            VALUES (?, ?, ?, ?, ?)
            ON CONFLICT(race_id, pool_type, combination) DO UPDATE SET
                dividend_hkd = excluded.dividend_hkd,
                updated_at_utc = excluded.updated_at_utc
            """,
            (d["race_id"], d["pool_type"], d["combination"], float(d["dividend_hkd"]), now),
        )


def upsert_incident_report(
    conn: sqlite3.Connection,
    race_id: str,
    horse_id: str,
    raw_report: str,
    tags: Optional[Dict[str, int]] = None,
    tag_source: str = "RULE",
) -> None:
    """Insert or update runner incident report."""
    conn.execute(
        """
        INSERT INTO incident_reports (race_id, horse_id, raw_report, tags_json, tag_source, updated_at_utc)
        VALUES (?, ?, ?, ?, ?, ?)
        ON CONFLICT(race_id, horse_id) DO UPDATE SET
            raw_report = excluded.raw_report,
            tags_json = COALESCE(excluded.tags_json, incident_reports.tags_json),
            tag_source = excluded.tag_source,
            updated_at_utc = excluded.updated_at_utc
        """,
        (race_id, horse_id, raw_report, _json_or_none(tags), tag_source, utc_now_iso()),
    )


def upsert_weather(conn: sqlite3.Connection, obs: Dict[str, Any]) -> None:
    """Insert or update HKO weather observation."""
    conn.execute(
        """
        INSERT INTO weather_observations (
            race_date, station_code, obs_time_utc, rainfall_mm, avg_temp_c,
            humidity_pct, wind_speed_kmh, wind_dir_deg, source
        ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)
        ON CONFLICT(race_date, station_code, obs_time_utc) DO UPDATE SET
            rainfall_mm    = COALESCE(excluded.rainfall_mm, weather_observations.rainfall_mm),
            avg_temp_c     = COALESCE(excluded.avg_temp_c, weather_observations.avg_temp_c),
            humidity_pct   = COALESCE(excluded.humidity_pct, weather_observations.humidity_pct),
            wind_speed_kmh = COALESCE(excluded.wind_speed_kmh, weather_observations.wind_speed_kmh),
            wind_dir_deg   = COALESCE(excluded.wind_dir_deg, weather_observations.wind_dir_deg),
            source         = excluded.source
        """,
        (
            obs["race_date"],
            obs["station_code"],
            obs.get("obs_time_utc", "DAILY"),
            obs.get("rainfall_mm"),
            obs.get("avg_temp_c"),
            obs.get("humidity_pct"),
            obs.get("wind_speed_kmh"),
            obs.get("wind_dir_deg"),
            obs.get("source", "HKO"),
        ),
    )


def insert_odds_snapshot(conn: sqlite3.Connection, snap: Dict[str, Any]) -> None:
    """Insert an idempotent live odds snapshot row."""
    conn.execute(
        """
        INSERT OR IGNORE INTO odds_snapshots (
            race_id, horse_id, timestamp_utc, mins_to_post, win_odds,
            place_odds, implied_prob_raw, implied_prob_norm, bucket_label
        ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)
        """,
        (
            snap["race_id"],
            snap["horse_id"],
            snap["timestamp_utc"],
            snap.get("mins_to_post"),
            snap.get("win_odds"),
            snap.get("place_odds"),
            snap.get("implied_prob_raw"),
            snap.get("implied_prob_norm"),
            snap.get("bucket_label", "LIVE"),
        ),
    )


def record_race_day_change(
    conn: sqlite3.Connection,
    race_id: str,
    change_type: str,
    old_value: Optional[str],
    new_value: Optional[str],
    horse_id: Optional[str] = None,
) -> None:
    """Append a real-time race-day change event."""
    conn.execute(
        """
        INSERT INTO race_day_changes (race_id, horse_id, change_type, old_value, new_value)
        VALUES (?, ?, ?, ?, ?)
        """,
        (race_id, horse_id, change_type, old_value, new_value),
    )


def set_checkpoint(
    conn: sqlite3.Connection,
    pipeline_name: str,
    checkpoint_key: str,
    status: str,
    records_written: int = 0,
    error_message: Optional[str] = None,
) -> None:
    """Record checkpoint state for idempotent resume & schema-drift alerts."""
    conn.execute(
        """
        INSERT INTO ingestion_checkpoints (
            pipeline_name, checkpoint_key, status, records_written, error_message, updated_at_utc
        ) VALUES (?, ?, ?, ?, ?, ?)
        ON CONFLICT(pipeline_name, checkpoint_key) DO UPDATE SET
            status          = excluded.status,
            records_written = excluded.records_written,
            error_message   = excluded.error_message,
            updated_at_utc  = excluded.updated_at_utc
        """,
        (pipeline_name, checkpoint_key, status, records_written, error_message, utc_now_iso()),
    )


def get_checkpoint(
    conn: sqlite3.Connection, pipeline_name: str, checkpoint_key: str
) -> Optional[sqlite3.Row]:
    """Fetch an existing checkpoint row."""
    return conn.execute(
        """
        SELECT * FROM ingestion_checkpoints
        WHERE pipeline_name = ? AND checkpoint_key = ?
        """,
        (pipeline_name, checkpoint_key),
    ).fetchone()


# ---------------------------------------------------------------------------
# Strict Point-in-Time Query Guards (Zero Data Leakage)
# ---------------------------------------------------------------------------

def fetch_historical_runs_before_date(
    conn: sqlite3.Connection, as_of_date: str
) -> List[sqlite3.Row]:
    """Return ONLY completed runner rows strictly BEFORE `as_of_date` (< T)."""
    return conn.execute(
        """
        SELECT r.*, ra.race_date, ra.race_no, ra.racecourse, ra.distance,
               ra.surface, ra.rail_config, ra.race_class, ra.class_rank, ra.going,
               ra.total_runners, ra.race_time_sec
        FROM runners r
        JOIN races ra ON ra.race_id = r.race_id
        WHERE ra.race_date < ?
          AND ra.status = 'FINAL'
        ORDER BY ra.race_date ASC, ra.race_no ASC, r.horse_no ASC
        """,
        (as_of_date,),
    ).fetchall()


def fetch_intraday_completed_runs(
    conn: sqlite3.Connection,
    race_date: str,
    racecourse: str,
    surface: str,
    before_race_no: int,
) -> List[sqlite3.Row]:
    """
    Return completed runner rows strictly from earlier races (< R) on `race_date`
    matching EXACT `racecourse` AND EXACT `surface` ('Turf' vs 'AWT' never mixed).
    """
    if surface not in ("Turf", "AWT"):
        raise ValueError(f"Invalid surface '{surface}'. Expected 'Turf' or 'AWT'.")
    return conn.execute(
        """
        SELECT r.*, ra.race_date, ra.race_no, ra.racecourse, ra.distance,
               ra.surface, ra.rail_config, ra.race_class, ra.class_rank, ra.going,
               ra.total_runners, ra.race_time_sec
        FROM runners r
        JOIN races ra ON ra.race_id = r.race_id
        WHERE ra.race_date = ?
          AND ra.racecourse = ?
          AND ra.surface = ?
          AND ra.race_no < ?
          AND ra.status = 'FINAL'
        ORDER BY ra.race_no ASC, r.horse_no ASC
        """,
        (race_date, racecourse, surface, int(before_race_no)),
    ).fetchall()

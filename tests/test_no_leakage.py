"""Phase 1 unit tests: zero data leakage, strict surface separation, and parsers."""

from __future__ import annotations

import pytest

from scripts.config import assign_odds_bucket
from scripts.db import (
    fetch_historical_runs_before_date,
    fetch_intraday_completed_runs,
    get_connection,
    init_db,
    upsert_race,
    upsert_runners,
)
from scripts.fetch_hkjc_daily import detect_and_record_changes, parse_racecard_page
from scripts.fetch_hkjc_history import (
    extract_incident_tags,
    parse_finish_time,
    parse_lbw,
    parse_running_position,
)
from scripts.fetch_hko_weather import parse_hko_current_report
from scripts.fetch_live_odds import normalize_implied_probabilities


@pytest.fixture
def tmp_db(tmp_path):
    db_path = tmp_path / "test_hkjc.sqlite"
    init_db(db_path)
    return str(db_path)


def _seed_sample_meetings(db_path: str) -> None:
    with get_connection(db_path) as conn:
        # Day 1: historical completed race
        upsert_race(
            conn,
            {
                "race_id": "2026-12-13_ST_R01",
                "season": "2026/27",
                "race_date": "2026-12-13",
                "race_no": 1,
                "racecourse": "ST",
                "distance": 1200,
                "surface": "Turf",
                "rail_config": "A",
                "race_class": "Class 4",
                "class_rank": 3,
                "going": "G",
                "total_runners": 2,
                "race_time_sec": 69.5,
                "status": "FINAL",
            },
        )
        upsert_runners(
            conn,
            [
                {
                    "race_id": "2026-12-13_ST_R01",
                    "horse_id": "HK_2022_H01",
                    "horse_no": 1,
                    "horse_name": "ALPHA STAR",
                    "jockey_id": "ZUP",
                    "jockey_name": "Z Purton",
                    "trainer_id": "SJJ",
                    "trainer_name": "J Size",
                    "draw": 2,
                    "actual_weight": 128.0,
                    "finish_position": 1,
                    "lbw": 0.0,
                    "finish_time_sec": 69.5,
                    "win_odds": 2.5,
                },
                {
                    "race_id": "2026-12-13_ST_R01",
                    "horse_id": "HK_2022_H02",
                    "horse_no": 2,
                    "horse_name": "BETA WIND",
                    "jockey_id": "BAV",
                    "jockey_name": "B Avdulla",
                    "trainer_id": "FCK",
                    "trainer_name": "C Fownes",
                    "draw": 8,
                    "actual_weight": 124.0,
                    "finish_position": 2,
                    "lbw": 1.25,
                    "finish_time_sec": 69.7,
                    "win_odds": 4.0,
                },
            ],
        )

        # Day 2 (Target day): R1 Turf FINAL, R2 AWT FINAL, R3 Turf SCHEDULED, R4 Turf FINAL (future!)
        for rno, surf, status in [
            (1, "Turf", "FINAL"),
            (2, "AWT", "FINAL"),
            (3, "Turf", "SCHEDULED"),
            (4, "Turf", "FINAL"),
        ]:
            rid = f"2026-12-20_ST_R{rno:02d}"
            upsert_race(
                conn,
                {
                    "race_id": rid,
                    "season": "2026/27",
                    "race_date": "2026-12-20",
                    "race_no": rno,
                    "racecourse": "ST",
                    "distance": 1200,
                    "surface": surf,
                    "rail_config": "A" if surf == "Turf" else None,
                    "race_class": "Class 4",
                    "class_rank": 3,
                    "going": "GF" if surf == "Turf" else "FT",
                    "total_runners": 1,
                    "status": status,
                },
            )
            upsert_runners(
                conn,
                [
                    {
                        "race_id": rid,
                        "horse_id": "HK_2022_H01",
                        "horse_no": 1,
                        "horse_name": "ALPHA STAR",
                        "jockey_id": "ZUP",
                        "jockey_name": "Z Purton",
                        "trainer_id": "SJJ",
                        "trainer_name": "J Size",
                        "draw": 4,
                        "actual_weight": 126.0,
                        "gear": "B",
                        "finish_position": 1 if status == "FINAL" else None,
                        "lbw": 0.0 if status == "FINAL" else None,
                    }
                ],
            )


def test_historical_query_blocks_same_day_and_future_races(tmp_db):
    _seed_sample_meetings(tmp_db)
    with get_connection(tmp_db) as conn:
        rows = fetch_historical_runs_before_date(conn, "2026-12-20")
    assert len(rows) == 2
    assert all(r["race_date"] < "2026-12-20" for r in rows)


def test_intraday_query_enforces_race_order_and_surface_separation(tmp_db):
    _seed_sample_meetings(tmp_db)
    with get_connection(tmp_db) as conn:
        turf_rows = fetch_intraday_completed_runs(conn, "2026-12-20", "ST", "Turf", before_race_no=3)
        awt_rows = fetch_intraday_completed_runs(conn, "2026-12-20", "ST", "AWT", before_race_no=3)

    # Strictly R1 only for Turf before R3 (R2 is AWT, R4 is >= 3)
    assert [r["race_no"] for r in turf_rows] == [1]
    assert all(r["surface"] == "Turf" for r in turf_rows)
    # Strictly R2 only for AWT before R3
    assert [r["race_no"] for r in awt_rows] == [2]
    assert all(r["surface"] == "AWT" for r in awt_rows)


def test_intraday_query_rejects_invalid_surface(tmp_db):
    with get_connection(tmp_db) as conn:
        with pytest.raises(ValueError):
            fetch_intraday_completed_runs(conn, "2026-12-20", "ST", "Dirt", before_race_no=2)


def test_change_detector_records_scratch_jockey_gear_going(tmp_db):
    _seed_sample_meetings(tmp_db)
    with get_connection(tmp_db) as conn:
        changes = detect_and_record_changes(
            conn,
            {"race_id": "2026-12-20_ST_R03", "going": "GY", "rail_config": "A"},
            [
                {
                    "horse_id": "HK_2022_H01",
                    "jockey_id": "BAV",
                    "jockey_name": "B Avdulla",
                    "gear": "B/TT",
                    "scratched_flag": 1,
                    "actual_weight": 126.0,
                }
            ],
        )
    types = {c["type"] for c in changes}
    assert types == {"going_change", "late_scratching", "jockey_substitution", "gear_change"}


def test_normalize_implied_probabilities_sums_to_one_excluding_scratched():
    runners = [
        {"horse_id": "H1", "win_odds": 2.0, "scratched_flag": 0},
        {"horse_id": "H2", "win_odds": 5.0, "scratched_flag": 0},
        {"horse_id": "H3", "win_odds": 10.0, "scratched_flag": 0},
        {"horse_id": "H4", "win_odds": 3.0, "scratched_flag": 1},
    ]
    out = normalize_implied_probabilities(runners)
    active_sum = sum(r["implied_prob_norm"] for r in out if not r["scratched_flag"])
    assert active_sum == pytest.approx(1.0, abs=1e-5)
    assert out[3]["implied_prob_norm"] == 0.0
    assert out[3]["implied_prob_raw"] is None


def test_odds_bucket_assignment():
    assert assign_odds_bucket(180) == "T-180m"
    assert assign_odds_bucket(60) == "T-60m"
    assert assign_odds_bucket(15) == "T-15m"
    assert assign_odds_bucket(5) == "T-5m"
    assert assign_odds_bucket(1) == "T-1m"
    assert assign_odds_bucket(300) == "LIVE"
    assert assign_odds_bucket(None) == "LIVE"


def test_racecard_parser_leaves_post_race_fields_null():
    html = """
    <div class="margin_top10">Class 4 - 1200M - Turf - "A" Course - Going : GOOD</div>
    <table class="starter"><tbody>
      <tr>
        <td>1</td><td>1</td><td></td>
        <td><a href="/racing/information/English/Horse/Horse.aspx?HorseId=HK_2023_Z99">TEST RUNNER</a></td>
        <td>12</td><td>128</td>
        <td><a href="?JockeyId=ZUP">Z Purton</a></td>
        <td>-</td><td>4</td>
        <td><a href="?TrainerId=SJJ">J Size</a></td>
        <td>0</td><td>58</td><td>-</td><td>1120</td><td>B</td>
      </tr>
    </tbody></table>
    """
    race, runners, warnings = parse_racecard_page(html, "2026-12-23", "HV", 1)
    assert not warnings
    assert race is not None and race["surface"] == "Turf" and race["rail_config"] == "A"
    assert len(runners) == 1
    r = runners[0]
    assert r["finish_position"] is None
    assert r["lbw"] is None
    assert r["finish_time_sec"] is None
    assert r["running_position_json"] is None


def test_parsers_and_weather():
    assert parse_lbw("SH") == pytest.approx(0.10)
    assert parse_lbw("NK") == pytest.approx(0.25)
    assert parse_lbw("1-1/4") == pytest.approx(1.25)
    assert parse_lbw("2 1/2") == pytest.approx(2.5)
    assert parse_finish_time("1:22.45") == pytest.approx(82.45)
    pos, wide = parse_running_position("4 3W 2 1")
    assert pos == [4, 2, 1]
    assert wide == ["3W"]
    tags = extract_incident_tags("Slow to begin and raced wide without cover throughout.")
    assert tags["slow_away"] == 1 and tags["wide_trip"] == 1 and tags["lame"] == 0

    weather = parse_hko_current_report(
        {
            "updateTime": "2026-12-20T06:00:00Z",
            "temperature": {"data": [{"place": "Sha Tin", "value": 22}, {"place": "King's Park", "value": 21}]},
            "humidity": {"data": [{"place": "Hong Kong Observatory", "value": 68}]},
            "rainfall": {"data": [{"place": "Sha Tin", "max": 0}, {"place": "Yau Tsim Mong", "max": 1.5}]},
        },
        race_date="2026-12-20",
    )
    by_code = {w["station_code"]: w for w in weather}
    assert by_code["ST"]["avg_temp_c"] == 22.0
    assert by_code["KP"]["avg_temp_c"] == 21.0
    assert by_code["KP"]["rainfall_mm"] == 1.5

"""Phase 2 unit tests: point-in-time quantitative features & zero leakage."""

from __future__ import annotations

import pandas as pd
import pytest

from scripts.features import (
    build_point_in_time_features,
    compute_odds_momentum_features,
    compute_prb,
    compute_speed_figure,
    estimate_ground_loss_meters,
)


def _sample_runs_df() -> pd.DataFrame:
    return pd.DataFrame(
        [
            # Day 1: R1
            {
                "race_id": "2026-11-01_ST_R01",
                "race_date": "2026-11-01",
                "race_no": 1,
                "racecourse": "ST",
                "surface": "Turf",
                "distance": 1200,
                "going": "G",
                "rail_config": "A",
                "class_rank": 3,
                "horse_id": "H1",
                "horse_no": 1,
                "horse_name": "ALPHA",
                "jockey_id": "J1",
                "trainer_id": "T1",
                "draw": 1,
                "actual_weight": 126.0,
                "declared_horse_weight": 1100.0,
                "rating": 58,
                "gear": "B",
                "scratched_flag": 0,
                "finish_position": 1,
                "finish_time_sec": 69.2,
                "running_position_json": "[2, 1, 1]",
                "wide_trip_positions_json": '["1W", "2W"]',
                "sectional_times_json": "[23.5, 22.8, 22.9]",
                "win_odds": 2.4,
            },
            {
                "race_id": "2026-11-01_ST_R01",
                "race_date": "2026-11-01",
                "race_no": 1,
                "racecourse": "ST",
                "surface": "Turf",
                "distance": 1200,
                "going": "G",
                "rail_config": "A",
                "class_rank": 3,
                "horse_id": "H2",
                "horse_no": 2,
                "horse_name": "BETA",
                "jockey_id": "J2",
                "trainer_id": "T2",
                "draw": 10,
                "actual_weight": 124.0,
                "declared_horse_weight": 1080.0,
                "rating": 56,
                "gear": None,
                "scratched_flag": 0,
                "finish_position": 2,
                "finish_time_sec": 69.5,
                "running_position_json": "[8, 6, 2]",
                "wide_trip_positions_json": '["4W", "4W"]',
                "sectional_times_json": "[24.1, 23.0, 22.4]",
                "win_odds": 5.5,
            },
            # Day 2: 2 weeks later (same horses)
            {
                "race_id": "2026-11-15_ST_R01",
                "race_date": "2026-11-15",
                "race_no": 1,
                "racecourse": "ST",
                "surface": "Turf",
                "distance": 1400,
                "going": "GF",
                "rail_config": "B",
                "class_rank": 3,
                "horse_id": "H1",
                "horse_no": 1,
                "horse_name": "ALPHA",
                "jockey_id": "J1",
                "trainer_id": "T1",
                "draw": 4,
                "actual_weight": 129.0,
                "declared_horse_weight": 1105.0,
                "rating": 63,
                "gear": "B/TT",
                "scratched_flag": 0,
                "finish_position": 2,
                "finish_time_sec": 82.0,
                "running_position_json": "[1, 1, 2]",
                "wide_trip_positions_json": '["1W"]',
                "sectional_times_json": "[24.0, 23.2, 23.1]",
                "win_odds": 2.8,
            },
            {
                "race_id": "2026-11-15_ST_R01",
                "race_date": "2026-11-15",
                "race_no": 1,
                "racecourse": "ST",
                "surface": "Turf",
                "distance": 1400,
                "going": "GF",
                "rail_config": "B",
                "class_rank": 3,
                "horse_id": "H2",
                "horse_no": 2,
                "horse_name": "BETA",
                "jockey_id": "J2",
                "trainer_id": "T2",
                "draw": 3,
                "actual_weight": 123.0,
                "declared_horse_weight": 1078.0,
                "rating": 57,
                "gear": "B",
                "scratched_flag": 0,
                "finish_position": 1,
                "finish_time_sec": 81.8,
                "running_position_json": "[5, 4, 1]",
                "wide_trip_positions_json": '["2W"]',
                "sectional_times_json": "[24.4, 22.8, 22.1]",
                "win_odds": 3.5,
            },
        ]
    )


def test_prb_and_ground_loss_credit():
    assert compute_prb(1, 14) == pytest.approx(1.0)
    assert compute_prb(14, 14) == pytest.approx(0.0)
    assert compute_prb(7.5, 14) == pytest.approx(0.5)

    gl_inner = estimate_ground_loss_meters(["1W", "1W"], 1600)
    gl_wide = estimate_ground_loss_meters(["4W", "4W"], 1600)
    assert gl_inner == 0.0
    assert gl_wide > 15.0

    sf_raw = compute_speed_figure(69.5, 1200, "G", 3, ground_loss_m=0.0)
    sf_gl = compute_speed_figure(69.5, 1200, "G", 3, ground_loss_m=gl_wide)
    assert sf_gl > sf_raw


def test_features_strictly_point_in_time():
    df = _sample_runs_df()
    feat = build_point_in_time_features(df)

    # Day 1 runners must have ZERO prior history (elo=1500, career_runs_prior=0)
    day1 = feat[feat["race_date"] == "2026-11-01"]
    assert (day1["career_runs_prior"] == 0).all()
    assert (day1["horse_elo"] == 1500.0).all()

    # Day 2 H1 won Day 1 => Elo > 1500, layoff_days == 14, ft_tongue_tie == 1, ft_blinkers == 0
    d2_h1 = feat[(feat["race_date"] == "2026-11-15") & (feat["horse_id"] == "H1")].iloc[0]
    d2_h2 = feat[(feat["race_date"] == "2026-11-15") & (feat["horse_id"] == "H2")].iloc[0]
    assert d2_h1["horse_elo"] > d2_h2["horse_elo"]
    assert d2_h1["layoff_days"] == 14
    assert d2_h1["actual_weight_delta"] == pytest.approx(3.0)
    assert d2_h1["ft_tongue_tie"] == 1
    assert d2_h1["ft_blinkers"] == 0
    assert d2_h2["ft_blinkers"] == 1
    # H2 ran 4W on Day 1 => ground-loss adjusted speed fig > raw speed fig
    assert d2_h2["speed_fig_gl_adj_avg3"] > d2_h2["speed_fig_avg3"]

    # Within-race z-scores exist and sum to ~0 within race
    d2 = feat[feat["race_date"] == "2026-11-15"]
    assert d2["horse_elo_z"].sum() == pytest.approx(0.0, abs=1e-5)


def test_odds_momentum_steamer_and_drifter():
    odds_df = pd.DataFrame(
        [
            {"race_id": "R1", "horse_id": "H1", "timestamp_utc": "2026-11-15T04:00:00Z", "mins_to_post": 180, "implied_prob_norm": 0.20, "bucket_label": "T-180m"},
            {"race_id": "R1", "horse_id": "H1", "timestamp_utc": "2026-11-15T06:55:00Z", "mins_to_post": 5, "implied_prob_norm": 0.28, "bucket_label": "T-5m"},
            {"race_id": "R1", "horse_id": "H2", "timestamp_utc": "2026-11-15T04:00:00Z", "mins_to_post": 180, "implied_prob_norm": 0.30, "bucket_label": "T-180m"},
            {"race_id": "R1", "horse_id": "H2", "timestamp_utc": "2026-11-15T06:55:00Z", "mins_to_post": 5, "implied_prob_norm": 0.24, "bucket_label": "T-5m"},
        ]
    )
    out = compute_odds_momentum_features(odds_df).set_index("horse_id")
    assert out.loc["H1", "is_steamer"] == 1
    assert out.loc["H1", "odds_momentum_total"] == pytest.approx(0.08)
    assert out.loc["H2", "is_drifter"] == 1
    assert out.loc["H2", "odds_momentum_total"] == pytest.approx(-0.06)

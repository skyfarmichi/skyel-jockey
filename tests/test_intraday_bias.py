"""Phase 3 unit tests: Turf/AWT isolation, Bayesian shrinkage, and Softmax updates."""

from __future__ import annotations

import pytest

from scripts.intraday_update import (
    apply_intraday_bias_adjustments,
    bayesian_shrink,
    compute_intraday_bias_state,
)


def test_bayesian_shrinkage_decays_with_sample_size():
    val0, w0 = bayesian_shrink(2.0, n_races=0, prior_mean=0.0, prior_strength=4.0)
    val1, w1 = bayesian_shrink(2.0, n_races=1, prior_mean=0.0, prior_strength=4.0)
    val4, w4 = bayesian_shrink(2.0, n_races=4, prior_mean=0.0, prior_strength=4.0)

    assert val0 == 0.0 and w0 == 1.0
    assert w1 == pytest.approx(0.80)
    assert val1 == pytest.approx(0.40)
    assert w4 == pytest.approx(0.50)
    assert val4 == pytest.approx(1.00)


def test_surface_contamination_is_strictly_rejected():
    mixed_runs = [
        {"race_id": "R1", "surface": "Turf", "distance": 1200, "finish_position": 1, "draw": 1},
        {"race_id": "R2", "surface": "AWT", "distance": 1200, "finish_position": 1, "draw": 2},
    ]
    with pytest.raises(ValueError, match="Surface contamination"):
        compute_intraday_bias_state(mixed_runs, surface="Turf")


def test_rail_and_pace_bias_direction():
    # Inner draw front-runners dominate R1 & R2 on Turf
    completed = []
    for rid in ("R1", "R2"):
        completed.extend(
            [
                {
                    "race_id": rid,
                    "surface": "Turf",
                    "distance": 1200,
                    "going": "G",
                    "finish_position": 1,
                    "finish_time_sec": 68.4,  # Fast vs par
                    "draw": 1,
                    "running_position_json": "[1, 1, 1]",
                },
                {
                    "race_id": rid,
                    "surface": "Turf",
                    "distance": 1200,
                    "going": "G",
                    "finish_position": 2,
                    "finish_time_sec": 68.6,
                    "draw": 2,
                    "running_position_json": "[2, 2, 2]",
                },
                {
                    "race_id": rid,
                    "surface": "Turf",
                    "distance": 1200,
                    "going": "G",
                    "finish_position": 3,
                    "finish_time_sec": 69.0,
                    "draw": 10,
                    "running_position_json": "[8, 7, 3]",
                },
                {
                    "race_id": rid,
                    "surface": "Turf",
                    "distance": 1200,
                    "going": "G",
                    "finish_position": 4,
                    "finish_time_sec": 69.3,
                    "draw": 12,
                    "running_position_json": "[9, 8, 4]",
                },
            ]
        )

    state = compute_intraday_bias_state(completed, surface="Turf", prior_strength=4.0, going_prior="G")
    assert state["completed_surface_races"] == 2
    assert state["speed_variant_z"] > 0
    assert state["rail_bias_z"] > 0
    assert state["pace_style_bias_z"] > 0


def test_apply_intraday_bias_renormalizes_and_computes_ev_kelly():
    runners = [
        {"horse_id": "H1", "draw": 1, "pace_role": "Front-runner", "p_final": 0.40, "win_odds": 3.0, "scratched_flag": 0},
        {"horse_id": "H2", "draw": 12, "pace_role": "Closer", "p_final": 0.40, "win_odds": 2.5, "scratched_flag": 0},
        {"horse_id": "H3", "draw": 6, "pace_role": "Stalker", "p_final": 0.20, "win_odds": 6.0, "scratched_flag": 0},
    ]
    bias = {"rail_bias_z": 1.2, "pace_style_bias_z": 1.0}
    out = apply_intraday_bias_adjustments(runners, bias)
    prob_sum = sum(r["p_final_adj"] for r in out)
    assert prob_sum == pytest.approx(1.0, abs=1e-4)
    # H1 (inner front-runner) must gain probability over H2 (outer closer)
    assert out[0]["p_final_adj"] > out[1]["p_final_adj"]
    assert out[0]["ev_win"] is not None
    assert out[0]["kelly_fraction"] > 0.0

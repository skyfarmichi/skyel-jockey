"""Intraday Dynamic Track Bias & Weather Adjustment Engine (HKJC Quant v2.0).

Computes Bayesian-shrunk intraday track bias metrics from completed earlier
races (< R) on the SAME race_date, racecourse, and STRICTLY SAME surface
('Turf' vs. 'AWT' are NEVER mixed):
  1. Intraday Speed Variant (`speed_variant_z`): + means track running faster than par
  2. Rail / Draw Bias (`rail_bias_z`): + means inner gates outperforming outer gates
  3. Running Style Bias (`pace_style_bias_z`): + means front-runners outperforming closers

Recalculates remaining races R+1..N in < 1 sec and exports:
  - `data/live/intraday_bias.json`
  - `data/live/predictions_live.json`
"""

from __future__ import annotations

import argparse
import json
import logging
from datetime import date
from pathlib import Path
from typing import Any, Dict, List, Optional

import numpy as np

from scripts.config import DEFAULT_DB_PATH, LIVE_DIR
from scripts.db import (
    fetch_intraday_completed_runs,
    get_connection,
    init_db,
    utc_now_iso,
)
from scripts.features import (
    GOING_PAR_ADJ_PER_1000M,
    compute_prb,
    parse_json_list,
)

logger = logging.getLogger("hkjc.intraday")

# Default Bayesian shrinkage parameters (tunable via Optuna in Phase 4)
DEFAULT_PRIOR_STRENGTH = 4.0  # After 1 race: prior_weight = 4/(4+1) = 0.80


def bayesian_shrink(observed_mean: float, n_races: int, prior_mean: float = 0.0, prior_strength: float = DEFAULT_PRIOR_STRENGTH) -> tuple[float, float]:
    """Return (shrunk_estimate, prior_weight)."""
    if n_races <= 0:
        return prior_mean, 1.0
    prior_weight = prior_strength / (prior_strength + float(n_races))
    shrunk = prior_weight * prior_mean + (1.0 - prior_weight) * observed_mean
    return round(float(shrunk), 4), round(float(prior_weight), 4)


def compute_intraday_bias_state(
    completed_runs: List[Dict[str, Any]],
    surface: str,
    prior_strength: float = DEFAULT_PRIOR_STRENGTH,
    going_prior: Optional[str] = None,
) -> Dict[str, Any]:
    """
    Compute Bayesian-shrunk track bias strictly from `completed_runs` on ONE surface.
    Raises ValueError if mixed surfaces are passed (hard safety guard).
    """
    if surface not in ("Turf", "AWT"):
        raise ValueError(f"Invalid surface '{surface}'. Must be 'Turf' or 'AWT'.")

    for row in completed_runs:
        if row.get("surface") != surface:
            raise ValueError(
                f"Surface contamination detected! Expected '{surface}', got '{row.get('surface')}' "
                f"in race {row.get('race_id')}."
            )

    if not completed_runs:
        return {
            "surface": surface,
            "completed_surface_races": 0,
            "prior_weight": 1.0,
            "speed_variant_z": 0.0,
            "rail_bias_z": 0.0,
            "pace_style_bias_z": 0.0,
            "going_effective": going_prior,
        }

    # Group by race_id so weighting is per completed race (not per runner count)
    by_race: Dict[str, List[Dict[str, Any]]] = {}
    for row in completed_runs:
        by_race.setdefault(str(row["race_id"]), []).append(dict(row))

    n_races = len(by_race)
    speed_devs: List[float] = []
    rail_devs: List[float] = []
    pace_devs: List[float] = []

    for _rid, rows in by_race.items():
        finished = [r for r in rows if r.get("finish_position") is not None]
        if not finished:
            continue
        n_fin = len(finished)
        dist = int(finished[0]["distance"])
        going = str(finished[0].get("going") or going_prior or "G").upper()
        going_adj = GOING_PAR_ADJ_PER_1000M.get(going, 0.0) * (dist / 1000.0)
        par_mps = 17.2 - 0.00055 * dist
        par_time = (dist / par_mps) + going_adj

        # 1) Speed variant (positive = faster than par)
        winner = min(finished, key=lambda x: int(x["finish_position"]))
        win_time = winner.get("finish_time_sec") or winner.get("race_time_sec")
        if win_time and float(win_time) > 0:
            raw_z = float(np.clip((par_time - float(win_time)) / max(0.35, dist / 2400.0), -3.0, 3.0))
            speed_devs.append(raw_z)

        # 2) Rail / Draw Bias (inner 1-4 vs outer 8+)
        inner_prbs: List[float] = []
        outer_prbs: List[float] = []
        front_prbs: List[float] = []
        closer_prbs: List[float] = []

        for r in finished:
            prb = compute_prb(r["finish_position"], n_fin)
            if prb is None:
                continue
            draw = r.get("draw")
            if draw is not None:
                if int(draw) <= 4:
                    inner_prbs.append(prb)
                elif int(draw) >= 8:
                    outer_prbs.append(prb)

            run_pos = parse_json_list(r.get("running_position_json"))
            if run_pos:
                early_norm = (float(run_pos[0]) - 1.0) / max(1.0, n_fin - 1.0)
                if early_norm <= 0.35:
                    front_prbs.append(prb)
                elif early_norm >= 0.65:
                    closer_prbs.append(prb)

        if inner_prbs and outer_prbs:
            rail_devs.append(float(np.clip((np.mean(inner_prbs) - np.mean(outer_prbs)) * 3.0, -3.0, 3.0)))
        if front_prbs and closer_prbs:
            pace_devs.append(float(np.clip((np.mean(front_prbs) - np.mean(closer_prbs)) * 3.0, -3.0, 3.0)))

    sv_obs = float(np.mean(speed_devs)) if speed_devs else 0.0
    rb_obs = float(np.mean(rail_devs)) if rail_devs else 0.0
    pb_obs = float(np.mean(pace_devs)) if pace_devs else 0.0

    sv_shrunk, prior_w = bayesian_shrink(sv_obs, n_races, 0.0, prior_strength)
    rb_shrunk, _ = bayesian_shrink(rb_obs, n_races, 0.0, prior_strength)
    pb_shrunk, _ = bayesian_shrink(pb_obs, n_races, 0.0, prior_strength)

    # Infer effective going shift when speed variant diverges strongly
    going_eff = going_prior
    if sv_shrunk >= 0.90 and going_prior == "G":
        going_eff = "GF (eff)"
    elif sv_shrunk <= -0.90 and going_prior == "G":
        going_eff = "GY (eff)"

    return {
        "surface": surface,
        "completed_surface_races": n_races,
        "prior_weight": prior_w,
        "speed_variant_z": sv_shrunk,
        "rail_bias_z": rb_shrunk,
        "pace_style_bias_z": pb_shrunk,
        "going_effective": going_eff,
    }


def apply_intraday_bias_adjustments(
    runners: List[Dict[str, Any]],
    bias_state: Dict[str, Any],
    beta_rail: float = 0.14,
    beta_pace: float = 0.16,
    kelly_fraction_cap: float = 0.05,
    kelly_multiplier: float = 0.25,
) -> List[Dict[str, Any]]:
    """
    Apply Bayesian-shrunk intraday bias adjustments in log-odds space and
    re-normalize probabilities strictly via Softmax across active runners.
    """
    active = [r for r in runners if not r.get("scratched_flag")]
    if not active:
        return [dict(r, p_final_adj=0.0, ev_win=None, kelly_fraction=0.0) for r in runners]

    rail_z = float(bias_state.get("rail_bias_z", 0.0))
    pace_z = float(bias_state.get("pace_style_bias_z", 0.0))

    raw_logits: List[float] = []
    for r in active:
        base_p = float(np.clip(r.get("p_final", 1.0 / len(active)), 1e-5, 1.0 - 1e-5))
        logit = float(np.log(base_p))

        draw = r.get("draw")
        if draw is not None:
            # Inner draw (+1) vs outer draw (-1) centered around gate 6.5
            draw_sign = float(np.clip((6.5 - float(draw)) / 5.5, -1.0, 1.0))
            logit += beta_rail * rail_z * draw_sign

        pace_role = str(r.get("pace_role") or "Stalker")
        pace_sign = 1.0 if pace_role == "Front-runner" else (-1.0 if pace_role == "Closer" else 0.0)
        logit += beta_pace * pace_z * pace_sign

        raw_logits.append(logit)

    arr = np.array(raw_logits, dtype=float)
    arr -= np.max(arr)  # Numerical stability
    exp_arr = np.exp(arr)
    probs = exp_arr / np.sum(exp_arr)

    active_iter = iter(probs)
    out: List[Dict[str, Any]] = []
    for r in runners:
        item = dict(r)
        if r.get("scratched_flag"):
            item["p_final_adj"] = 0.0
            item["ev_win"] = None
            item["kelly_fraction"] = 0.0
        else:
            p_adj = float(next(active_iter))
            item["p_final_adj"] = round(p_adj, 6)
            odds = r.get("win_odds")
            if odds is not None and float(odds) > 1.0:
                b = float(odds) - 1.0
                ev = p_adj * float(odds) - 1.0
                full_kelly = max(0.0, (b * p_adj - (1.0 - p_adj)) / b)
                item["ev_win"] = round(ev, 4)
                item["kelly_fraction"] = round(min(kelly_fraction_cap, full_kelly * kelly_multiplier), 4)
            else:
                item["ev_win"] = None
                item["kelly_fraction"] = 0.0
        out.append(item)
    return out


def persist_and_export_intraday_bias(
    race_date: str,
    db_path: str = str(DEFAULT_DB_PATH),
    bias_output: Path = LIVE_DIR / "intraday_bias.json",
    prior_strength: float = DEFAULT_PRIOR_STRENGTH,
) -> Dict[str, Any]:
    """Compute & store intraday bias per (racecourse, surface) and write JSON artifact."""
    init_db(db_path)
    ts_utc = utc_now_iso()
    export_payload: Dict[str, Any] = {
        "race_date": race_date,
        "updated_at_utc": ts_utc,
        "surfaces": {},
    }

    with get_connection(db_path) as conn:
        meetings = conn.execute(
            """
            SELECT DISTINCT racecourse, surface, going, MAX(race_no) AS max_race
            FROM races
            WHERE race_date = ?
            GROUP BY racecourse, surface
            """,
            (race_date,),
        ).fetchall()

        for m in meetings:
            course = m["racecourse"]
            surface = m["surface"]
            going_prior = m["going"]
            max_race = int(m["max_race"])

            completed = [
                dict(r)
                for r in fetch_intraday_completed_runs(
                    conn, race_date, course, surface, before_race_no=max_race + 1
                )
            ]
            state = compute_intraday_bias_state(
                completed, surface=surface, prior_strength=prior_strength, going_prior=going_prior
            )
            after_r = max((int(r["race_no"]) for r in completed), default=0)
            conn.execute(
                """
                INSERT INTO intraday_track_bias (
                    race_date, racecourse, surface, after_race_no, completed_surface_races,
                    prior_weight, speed_variant_z, rail_bias_z, pace_style_bias_z,
                    going_effective, computed_at_utc
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                ON CONFLICT(race_date, racecourse, surface, after_race_no) DO UPDATE SET
                    completed_surface_races = excluded.completed_surface_races,
                    prior_weight            = excluded.prior_weight,
                    speed_variant_z         = excluded.speed_variant_z,
                    rail_bias_z             = excluded.rail_bias_z,
                    pace_style_bias_z       = excluded.pace_style_bias_z,
                    going_effective         = excluded.going_effective,
                    computed_at_utc         = excluded.computed_at_utc
                """,
                (
                    race_date,
                    course,
                    surface,
                    after_r,
                    state["completed_surface_races"],
                    state["prior_weight"],
                    state["speed_variant_z"],
                    state["rail_bias_z"],
                    state["pace_style_bias_z"],
                    state["going_effective"],
                    ts_utc,
                ),
            )
            export_payload["surfaces"][f"{course}_{surface}"] = {**state, "after_race_no": after_r}

    bias_output.parent.mkdir(parents=True, exist_ok=True)
    bias_output.write_text(json.dumps(export_payload, indent=2), encoding="utf-8")
    logger.info("Exported intraday track bias to %s", bias_output)
    return export_payload


def main() -> None:
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(name)s: %(message)s")
    parser = argparse.ArgumentParser(description="Update intraday dynamic track bias.")
    parser.add_argument("--date", default=date.today().isoformat(), help="ISO YYYY-MM-DD")
    parser.add_argument("--db-path", default=str(DEFAULT_DB_PATH))
    parser.add_argument("--prior-strength", type=float, default=DEFAULT_PRIOR_STRENGTH)
    args = parser.parse_args()
    persist_and_export_intraday_bias(args.date, args.db_path, prior_strength=args.prior_strength)


if __name__ == "__main__":
    main()

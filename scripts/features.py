"""Point-in-time quantitative feature engineering pipeline for HKJC Quant v2.0.

ABSOLUTE RULE (ZERO DATA LEAKAGE):
    Every feature row for race R on date T is computed STRICTLY from completed
    observations occurring on dates < T (plus pre-race declared attributes for R
    and pre-race odds snapshots). Post-race results for race R are attached
    separately as training targets (`target_win`, `target_place`, `target_prb`).

Implements all 12+ institutional quantitative indices plus within-race relative
normalization (z-score, rank, delta vs. field mean).
"""

from __future__ import annotations

import json
import math
from collections import defaultdict
from dataclasses import dataclass, field
from datetime import datetime
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
import pandas as pd

# ---------------------------------------------------------------------------
# Constants & Helper Utilities
# ---------------------------------------------------------------------------

DISTANCE_BUCKETS: List[Tuple[int, str]] = [
    (1100, "SPRINT_1000"),
    (1300, "SPRINT_1200"),
    (1500, "SHORT_1400"),
    (1700, "MILE_1650"),
    (1900, "MID_1800"),
    (2100, "LONG_2000"),
    (9999, "STAYING"),
]

# Approximate extra distance (meters) per wide lane on HKJC bends
WIDE_LANE_EXTRA_METERS: Dict[str, float] = {
    "1W": 0.0,
    "2W": 4.5,
    "3W": 11.0,
    "4W": 19.0,
    "5W": 27.0,
}

# Going adjustment in seconds per 1000m (positive = slower track)
GOING_PAR_ADJ_PER_1000M: Dict[str, float] = {
    "GF": -0.35,
    "G": 0.0,
    "GY": 0.45,
    "Y": 0.90,
    "YS": 1.35,
    "S": 1.85,
    "H": 2.40,
    "FT": -0.25,
    "GD": 0.0,
    "WF": -0.45,
    "WS": 0.95,
    "SL": 1.25,
}

KEY_RELATIVE_FEATURES: Tuple[str, ...] = (
    "speed_fig_avg3",
    "speed_fig_gl_adj_avg3",
    "closing_eff_avg3",
    "prb_avg5",
    "future_form_idx",
    "affinity_bayesian_prb",
    "horse_elo",
    "jockey_elo",
    "trainer_elo",
    "jt_combo_sr",
    "early_speed_idx",
    "weight_to_bw_ratio",
    "rating_num",
    "odds_momentum_total",
)


def distance_bucket(distance: int) -> str:
    for cutoff, label in DISTANCE_BUCKETS:
        if distance <= cutoff:
            return label
    return "STAYING"


def parse_json_list(raw: Any) -> List[Any]:
    if raw is None or (isinstance(raw, float) and math.isnan(raw)):
        return []
    if isinstance(raw, list):
        return raw
    if isinstance(raw, str):
        try:
            parsed = json.loads(raw)
            return parsed if isinstance(parsed, list) else []
        except (ValueError, TypeError):
            return []
    return []


def compute_prb(finish_position: Optional[float], total_runners: Optional[float]) -> Optional[float]:
    """Percentage of Rivals Beaten in [0.0, 1.0]."""
    if finish_position is None or total_runners is None:
        return None
    if math.isnan(float(finish_position)) or math.isnan(float(total_runners)):
        return None
    n = float(total_runners)
    pos = float(finish_position)
    if n <= 1:
        return 0.5
    return float(np.clip((n - pos) / (n - 1.0), 0.0, 1.0))


def estimate_ground_loss_meters(wide_positions: List[str], distance: int) -> float:
    """Estimate extra meters traveled from wide-trip labels (2W/3W/4W)."""
    if not wide_positions:
        return 0.0
    extra = 0.0
    weight = max(0.5, distance / 1600.0)
    for label in wide_positions:
        tok = str(label).upper().strip()
        extra += WIDE_LANE_EXTRA_METERS.get(tok, 0.0)
    # Average across recorded bend calls so single-race scale stays realistic
    return round((extra / max(1, len(wide_positions))) * weight, 3)


def compute_speed_figure(
    finish_time_sec: Optional[float],
    distance: int,
    going: Optional[str],
    class_rank: Optional[int],
    ground_loss_m: float = 0.0,
) -> Optional[float]:
    """
    Normalized speed figure (~100 = par Class 4 Good turf).
    Adjusts for distance, going, class rank, and optional ground-loss credit.
    """
    if finish_time_sec is None or finish_time_sec <= 0 or distance <= 0:
        return None
    going_adj = GOING_PAR_ADJ_PER_1000M.get(str(going or "G").upper(), 0.0) * (distance / 1000.0)
    # Rough HKJC baseline pace (~16.8 m/s at 1200m, ~16.0 m/s at 2000m)
    par_mps = 17.2 - 0.00055 * distance
    par_time = (distance / par_mps) + going_adj
    # Credit wide-trip extra meters at ~16.0 m/s
    gl_credit_sec = ground_loss_m / 16.0
    adj_time = finish_time_sec - gl_credit_sec
    class_bonus = (float(class_rank) - 3.0) * 1.5 if class_rank is not None else 0.0
    raw_fig = 100.0 + (par_time - adj_time) * 8.5 + class_bonus
    return round(float(np.clip(raw_fig, 20.0, 150.0)), 3)


def compute_pace_adjusted_closing(
    sectional_times: List[float],
    early_pos_norm: Optional[float],
) -> Optional[float]:
    """
    Pace-adjusted closing efficiency = (par / last_400m_time) / energy_factor.
    Higher values indicate stronger finishing kick even after a faster early tempo.
    """
    if not sectional_times or len(sectional_times) < 2:
        return None
    last_400 = float(sectional_times[-1])
    early_avg = float(np.mean(sectional_times[:-1]))
    if last_400 <= 0 or early_avg <= 0:
        return None
    # Faster early pace (lower early_avg relative to last_400) gets higher energy credit
    energy_idx = np.clip(last_400 / early_avg, 0.75, 1.35)
    pos_factor = 1.0 + (0.05 if (early_pos_norm is not None and early_pos_norm > 0.65) else 0.0)
    return round(float((23.5 / last_400) * energy_idx * pos_factor), 4)


def parse_gear_flags(gear_str: Optional[str]) -> Dict[str, int]:
    g = str(gear_str or "").upper()
    return {
        "blinkers": int("B" in g.split("/") or g.startswith("B")),
        "tongue_tie": int("TT" in g),
        "hood": int("H" in g.split("/")),
        "visor": int("V" in g.split("/")),
    }


def _bayesian_mean(successes: float, count: int, prior_mean: float, prior_strength: float) -> float:
    return (successes + prior_strength * prior_mean) / (count + prior_strength)


def _days_between(date_a: str, date_b: str) -> int:
    da = datetime.strptime(date_a, "%Y-%m-%d").date()
    db = datetime.strptime(date_b, "%Y-%m-%d").date()
    return (db - da).days


# ---------------------------------------------------------------------------
# Stateful Point-in-Time Tracker
# ---------------------------------------------------------------------------

@dataclass
class _EntityState:
    elo: float = 1500.0
    runs: int = 0
    wins: int = 0
    prb_sum: float = 0.0


@dataclass
class _HorseHistory:
    dates: List[str] = field(default_factory=list)
    distances: List[int] = field(default_factory=list)
    prbs: List[float] = field(default_factory=list)
    speed_figs: List[float] = field(default_factory=list)
    speed_figs_gl: List[float] = field(default_factory=list)
    closing_effs: List[float] = field(default_factory=list)
    early_pos_norms: List[float] = field(default_factory=list)
    actual_weights: List[float] = field(default_factory=list)
    body_weights: List[float] = field(default_factory=list)
    race_ids: List[str] = field(default_factory=list)
    gears_seen: set = field(default_factory=set)
    best_speed_fig: float = 0.0
    best_speed_date: Optional[str] = None
    affinity: Dict[Tuple[str, str, str, str], List[float]] = field(default_factory=lambda: defaultdict(list))


def compute_odds_momentum_features(odds_df: Optional[pd.DataFrame]) -> pd.DataFrame:
    """
    Compute Smart Money / Steamer vs. Drifter features from odds_snapshots.
    Expected columns: race_id, horse_id, timestamp_utc, mins_to_post, implied_prob_norm, bucket_label.
    """
    cols = [
        "race_id",
        "horse_id",
        "odds_ip_open",
        "odds_ip_latest",
        "odds_momentum_total",
        "odds_momentum_late",
        "is_steamer",
        "is_drifter",
    ]
    if odds_df is None or odds_df.empty:
        return pd.DataFrame(columns=cols)

    df = odds_df.sort_values(["race_id", "horse_id", "timestamp_utc"]).copy()
    records: List[Dict[str, Any]] = []
    for (race_id, horse_id), grp in df.groupby(["race_id", "horse_id"], sort=False):
        valid = grp.dropna(subset=["implied_prob_norm"])
        if valid.empty:
            continue
        ip_open = float(valid.iloc[0]["implied_prob_norm"])
        ip_latest = float(valid.iloc[-1]["implied_prob_norm"])
        total_delta = ip_latest - ip_open

        # Late move: within <= 20 mins to post if available
        late_grp = valid[valid["mins_to_post"].notna() & (valid["mins_to_post"] <= 20.0)]
        if len(late_grp) >= 2:
            late_delta = float(late_grp.iloc[-1]["implied_prob_norm"] - late_grp.iloc[0]["implied_prob_norm"])
        else:
            late_delta = total_delta

        records.append(
            {
                "race_id": race_id,
                "horse_id": horse_id,
                "odds_ip_open": round(ip_open, 6),
                "odds_ip_latest": round(ip_latest, 6),
                "odds_momentum_total": round(total_delta, 6),
                "odds_momentum_late": round(late_delta, 6),
                "is_steamer": int(total_delta >= 0.03),
                "is_drifter": int(total_delta <= -0.03),
            }
        )
    return pd.DataFrame(records, columns=cols)


def add_within_race_relative_features(df: pd.DataFrame, columns: Tuple[str, ...] = KEY_RELATIVE_FEATURES) -> pd.DataFrame:
    """Add z-score, rank (pct), and delta vs. field mean strictly within each race_id."""
    if df.empty:
        return df
    out = df.copy()
    grp = out.groupby("race_id", sort=False)
    for col in columns:
        if col not in out.columns:
            continue
        vals = pd.to_numeric(out[col], errors="coerce")
        mean = grp[col].transform("mean")
        std = grp[col].transform("std").replace(0.0, np.nan)
        out[f"{col}_delta_mean"] = (vals - mean).fillna(0.0)
        out[f"{col}_z"] = ((vals - mean) / std).fillna(0.0).clip(-4.0, 4.0)
        out[f"{col}_rank_pct"] = grp[col].rank(pct=True, method="average").fillna(0.5)
    return out


def build_point_in_time_features(
    runs_df: pd.DataFrame,
    odds_df: Optional[pd.DataFrame] = None,
    media_consensus_df: Optional[pd.DataFrame] = None,
    elo_k_horse: float = 24.0,
    elo_k_jockey: float = 12.0,
    elo_k_trainer: float = 10.0,
) -> pd.DataFrame:
    """
    Build the full point-in-time feature matrix day-by-day (strictly `< race_date`).

    Returns DataFrame containing one row per runner-race with all 12+ indices,
    within-race relative normalizations, and separate `target_*` columns for training.
    """
    if runs_df.empty:
        return pd.DataFrame()

    df = runs_df.copy()
    df["race_date"] = df["race_date"].astype(str)
    df["race_no"] = df["race_no"].astype(int)
    df = df.sort_values(["race_date", "race_no", "race_id", "horse_no"]).reset_index(drop=True)

    horse_hist: Dict[str, _HorseHistory] = defaultdict(_HorseHistory)
    horse_elo: Dict[str, _EntityState] = defaultdict(_EntityState)
    jockey_elo: Dict[str, _EntityState] = defaultdict(_EntityState)
    trainer_elo: Dict[str, _EntityState] = defaultdict(_EntityState)
    jt_combo: Dict[Tuple[str, str], _EntityState] = defaultdict(_EntityState)

    # For Future Form / Race Quality Index (strictly updated AFTER date T completes)
    race_rivals: Dict[str, List[str]] = {}
    horse_future_prb_sum: Dict[str, float] = defaultdict(float)
    horse_future_runs: Dict[str, int] = defaultdict(int)

    feature_rows: List[Dict[str, Any]] = []

    # Process strictly ONE race_date at a time so same-day races NEVER leak into each other
    for race_date, day_df in df.groupby("race_date", sort=True):
        # 1) EXTRACT FEATURES using strictly state from dates < race_date
        for race_id, r_df in day_df.groupby("race_id", sort=False):
            active_count = int((r_df["scratched_flag"].fillna(0) == 0).sum()) if "scratched_flag" in r_df else len(r_df)
            total_n = max(1, active_count)

            # Projected Pace Scenario (aggregated early speed indices of this race's field)
            field_early_speeds: List[float] = []
            for _, row in r_df.iterrows():
                hh = horse_hist[str(row["horse_id"])]
                es = float(np.mean(hh.early_pos_norms[-5:])) if hh.early_pos_norms else 0.5
                field_early_speeds.append(es)
            mean_early_speed = float(np.mean(field_early_speeds)) if field_early_speeds else 0.5
            # Lower early_pos_norm = closer to lead => FAST tempo
            if mean_early_speed <= 0.40:
                projected_tempo = "Fast"
            elif mean_early_speed >= 0.58:
                projected_tempo = "Slow"
            else:
                projected_tempo = "Honest"

            for idx_in_race, (_, row) in enumerate(r_df.iterrows()):
                hid = str(row["horse_id"])
                jid = str(row.get("jockey_id") or "UNK_J")
                tid = str(row.get("trainer_id") or "UNK_T")
                dist = int(row["distance"])
                course = str(row["racecourse"])
                surface = str(row["surface"])
                going = str(row.get("going") or "G").upper()
                dbucket = distance_bucket(dist)
                hh = horse_hist[hid]

                # Basic form & speed
                speed_avg3 = float(np.mean(hh.speed_figs[-3:])) if hh.speed_figs else 90.0
                speed_gl_avg3 = float(np.mean(hh.speed_figs_gl[-3:])) if hh.speed_figs_gl else 90.0
                closing_avg3 = float(np.mean(hh.closing_effs[-3:])) if hh.closing_effs else 1.0
                prb_avg5 = float(np.mean(hh.prbs[-5:])) if hh.prbs else 0.5
                early_speed = field_early_speeds[idx_in_race]

                # Pace Role & Pace Match Advantage
                if early_speed <= 0.35:
                    pace_role = "Front-runner"
                    pace_match = 0.15 if projected_tempo == "Slow" else (-0.15 if projected_tempo == "Fast" else 0.05)
                elif early_speed >= 0.65:
                    pace_role = "Closer"
                    pace_match = 0.15 if projected_tempo == "Fast" else (-0.15 if projected_tempo == "Slow" else 0.0)
                else:
                    pace_role = "Stalker"
                    pace_match = 0.05

                # Future Form / Race Quality Index (rivals' subsequent PRB strictly before race_date)
                rival_scores: List[float] = []
                for past_rid in hh.race_ids[-5:]:
                    for rv_id in race_rivals.get(past_rid, []):
                        if rv_id != hid and horse_future_runs[rv_id] > 0:
                            rival_scores.append(horse_future_prb_sum[rv_id] / horse_future_runs[rv_id])
                future_form_idx = float(np.mean(rival_scores)) if rival_scores else 0.5

                # Bayesian-Smoothed Affinity for exact (course, dist_bucket, surface, going)
                aff_key = (course, dbucket, surface, going)
                aff_vals = hh.affinity.get(aff_key, [])
                affinity_bayes = _bayesian_mean(sum(aff_vals), len(aff_vals), prb_avg5, prior_strength=4.0)

                # Fatigue & Layoff & Peak-Performance Bounce Risk
                if hh.dates:
                    layoff_days = max(0, _days_between(hh.dates[-1], race_date))
                    dist_30d = sum(d for dt, d in zip(hh.dates, hh.distances) if _days_between(dt, race_date) <= 30)
                    dist_60d = sum(d for dt, d in zip(hh.dates, hh.distances) if _days_between(dt, race_date) <= 60)
                    dist_90d = sum(d for dt, d in zip(hh.dates, hh.distances) if _days_between(dt, race_date) <= 90)
                else:
                    layoff_days, dist_30d, dist_60d, dist_90d = 60, 0, 0, 0

                bounce_risk = 0.0
                if hh.speed_figs and hh.best_speed_fig > 0 and hh.best_speed_date:
                    last_fig = hh.speed_figs[-1]
                    if last_fig >= hh.best_speed_fig - 0.5 and layoff_days <= 28:
                        bounce_risk = float(np.clip((last_fig - speed_avg3) / 10.0, 0.0, 1.0))

                # Weight-to-Body-Weight Ratio & Deltas
                act_w = float(row["actual_weight"]) if pd.notna(row.get("actual_weight")) else np.nan
                body_w = float(row["declared_horse_weight"]) if pd.notna(row.get("declared_horse_weight")) else np.nan
                wt_ratio = (act_w / body_w) if (not math.isnan(act_w) and not math.isnan(body_w) and body_w > 0) else 0.115
                act_w_delta = (act_w - hh.actual_weights[-1]) if (not math.isnan(act_w) and hh.actual_weights) else 0.0
                body_w_delta = (body_w - hh.body_weights[-1]) if (not math.isnan(body_w) and hh.body_weights) else 0.0

                # Connections & First-Time Gear Flags
                jt_state = jt_combo[(jid, tid)]
                jt_sr = _bayesian_mean(jt_state.wins, jt_state.runs, 0.085, prior_strength=15.0)
                gear_flags = parse_gear_flags(row.get("gear"))
                ft_blinkers = int(gear_flags["blinkers"] == 1 and "B" not in hh.gears_seen)
                ft_tongue_tie = int(gear_flags["tongue_tie"] == 1 and "TT" not in hh.gears_seen)
                ft_hood = int(gear_flags["hood"] == 1 and "H" not in hh.gears_seen)

                # Separate targets (NEVER fed into model features)
                fin_pos = row.get("finish_position")
                fin_pos_val = float(fin_pos) if pd.notna(fin_pos) else np.nan
                target_win = int(fin_pos_val == 1) if not math.isnan(fin_pos_val) else np.nan
                target_place = int(fin_pos_val <= 3) if not math.isnan(fin_pos_val) else np.nan
                target_prb = compute_prb(fin_pos_val if not math.isnan(fin_pos_val) else None, total_n)

                feature_rows.append(
                    {
                        "race_id": race_id,
                        "race_date": race_date,
                        "race_no": int(row["race_no"]),
                        "racecourse": course,
                        "surface": surface,
                        "distance": dist,
                        "distance_bucket": dbucket,
                        "going": going,
                        "rail_config": row.get("rail_config"),
                        "horse_id": hid,
                        "horse_no": int(row["horse_no"]) if pd.notna(row.get("horse_no")) else None,
                        "horse_name": row.get("horse_name"),
                        "jockey_id": jid,
                        "trainer_id": tid,
                        "draw": float(row["draw"]) if pd.notna(row.get("draw")) else np.nan,
                        "rating_num": float(row["rating"]) if pd.notna(row.get("rating")) else 60.0,
                        "win_odds": float(row["win_odds"]) if pd.notna(row.get("win_odds")) else np.nan,
                        "scratched_flag": int(row.get("scratched_flag") or 0),
                        # 12+ Quant Features
                        "speed_fig_avg3": round(speed_avg3, 4),
                        "speed_fig_gl_adj_avg3": round(speed_gl_avg3, 4),
                        "closing_eff_avg3": round(closing_avg3, 4),
                        "early_speed_idx": round(early_speed, 4),
                        "projected_tempo": projected_tempo,
                        "pace_role": pace_role,
                        "pace_match_adv": round(pace_match, 4),
                        "prb_avg5": round(prb_avg5, 4),
                        "future_form_idx": round(future_form_idx, 4),
                        "affinity_bayesian_prb": round(affinity_bayes, 4),
                        "horse_elo": round(horse_elo[hid].elo, 2),
                        "jockey_elo": round(jockey_elo[jid].elo, 2),
                        "trainer_elo": round(trainer_elo[tid].elo, 2),
                        "layoff_days": layoff_days,
                        "cum_dist_30d": dist_30d,
                        "cum_dist_60d": dist_60d,
                        "cum_dist_90d": dist_90d,
                        "bounce_risk": round(bounce_risk, 4),
                        "weight_to_bw_ratio": round(wt_ratio, 6),
                        "actual_weight_delta": round(act_w_delta, 2),
                        "horse_weight_delta": round(body_w_delta, 2),
                        "jt_combo_sr": round(jt_sr, 4),
                        "ft_blinkers": ft_blinkers,
                        "ft_tongue_tie": ft_tongue_tie,
                        "ft_hood": ft_hood,
                        "career_runs_prior": len(hh.dates),
                        # Targets (excluded from X!)
                        "target_win": target_win,
                        "target_place": target_place,
                        "target_prb": target_prb,
                        "finish_position": fin_pos_val,
                    }
                )

        # 2) UPDATE STATE strictly AFTER all races on `race_date` have been processed
        for race_id, r_df in day_df.groupby("race_id", sort=False):
            finished = r_df[r_df["finish_position"].notna()].copy()
            if finished.empty:
                continue
            n_fin = len(finished)
            race_hids = [str(h) for h in finished["horse_id"].tolist()]
            race_rivals[race_id] = race_hids

            for _, row in finished.iterrows():
                hid = str(row["horse_id"])
                jid = str(row.get("jockey_id") or "UNK_J")
                tid = str(row.get("trainer_id") or "UNK_T")
                dist = int(row["distance"])
                course = str(row["racecourse"])
                surface = str(row["surface"])
                going = str(row.get("going") or "G").upper()
                dbucket = distance_bucket(dist)
                prb = compute_prb(row["finish_position"], n_fin)
                if prb is None:
                    continue

                wide_labels = parse_json_list(row.get("wide_trip_positions_json"))
                gl_m = estimate_ground_loss_meters(wide_labels, dist)
                fin_time = float(row["finish_time_sec"]) if pd.notna(row.get("finish_time_sec")) else None
                class_rank = int(row["class_rank"]) if pd.notna(row.get("class_rank")) else 3

                sf_raw = compute_speed_figure(fin_time, dist, going, class_rank, ground_loss_m=0.0)
                sf_gl = compute_speed_figure(fin_time, dist, going, class_rank, ground_loss_m=gl_m)

                run_pos = parse_json_list(row.get("running_position_json"))
                early_norm = float(np.clip((float(run_pos[0]) - 1.0) / max(1.0, n_fin - 1.0), 0.0, 1.0)) if run_pos else 0.5
                sectionals = [float(x) for x in parse_json_list(row.get("sectional_times_json")) if x]
                closing_eff = compute_pace_adjusted_closing(sectionals, early_norm)

                hh = horse_hist[hid]
                hh.dates.append(race_date)
                hh.distances.append(dist)
                hh.prbs.append(prb)
                hh.race_ids.append(race_id)
                hh.early_pos_norms.append(early_norm)
                hh.affinity[(course, dbucket, surface, going)].append(prb)
                if sf_raw is not None:
                    hh.speed_figs.append(sf_raw)
                    if sf_raw >= hh.best_speed_fig:
                        hh.best_speed_fig = sf_raw
                        hh.best_speed_date = race_date
                if sf_gl is not None:
                    hh.speed_figs_gl.append(sf_gl)
                if closing_eff is not None:
                    hh.closing_effs.append(closing_eff)
                if pd.notna(row.get("actual_weight")):
                    hh.actual_weights.append(float(row["actual_weight"]))
                if pd.notna(row.get("declared_horse_weight")):
                    hh.body_weights.append(float(row["declared_horse_weight"]))
                gflags = parse_gear_flags(row.get("gear"))
                if gflags["blinkers"]:
                    hh.gears_seen.add("B")
                if gflags["tongue_tie"]:
                    hh.gears_seen.add("TT")
                if gflags["hood"]:
                    hh.gears_seen.add("H")

                # Update future-form accumulator strictly for subsequent days
                horse_future_prb_sum[hid] += prb
                horse_future_runs[hid] += 1

                # Update Elo ratings (expected = 0.5 vs field avg)
                won = 1 if int(row["finish_position"]) == 1 else 0
                for state, k in ((horse_elo[hid], elo_k_horse), (jockey_elo[jid], elo_k_jockey), (trainer_elo[tid], elo_k_trainer)):
                    state.elo += k * (prb - 0.5)
                    state.runs += 1
                    state.wins += won
                    state.prb_sum += prb

                jt = jt_combo[(jid, tid)]
                jt.runs += 1
                jt.wins += won
                jt.prb_sum += prb

    feat_df = pd.DataFrame(feature_rows)

    # Merge optional live odds momentum features
    odds_feats = compute_odds_momentum_features(odds_df)
    if not odds_feats.empty:
        feat_df = feat_df.merge(odds_feats, on=["race_id", "horse_id"], how="left")
    else:
        feat_df["odds_ip_open"] = np.nan
        feat_df["odds_ip_latest"] = np.nan
        feat_df["odds_momentum_total"] = 0.0
        feat_df["odds_momentum_late"] = 0.0
        feat_df["is_steamer"] = 0
        feat_df["is_drifter"] = 0

    feat_df["odds_momentum_total"] = feat_df["odds_momentum_total"].fillna(0.0)
    feat_df["odds_momentum_late"] = feat_df["odds_momentum_late"].fillna(0.0)

    # Optional public/media consensus index hook
    if media_consensus_df is not None and not media_consensus_df.empty:
        feat_df = feat_df.merge(
            media_consensus_df[["race_id", "horse_id", "media_consensus_score"]],
            on=["race_id", "horse_id"],
            how="left",
        )
        feat_df["media_consensus_score"] = feat_df["media_consensus_score"].fillna(0.0)
    else:
        feat_df["media_consensus_score"] = 0.0

    # Within-race relative normalization (z-score, rank pct, delta vs. field mean)
    feat_df = add_within_race_relative_features(feat_df)
    return feat_df

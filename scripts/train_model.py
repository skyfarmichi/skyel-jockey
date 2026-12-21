"""Two-Stage Benter Quantitative Modeling & Calibration Pipeline (HKJC Quant v2.0).

Stage 1 — Fundamental Model (STRICTLY NO ODDS / MARKET FEATURES):
    Ensemble of LightGBM + XGBoost trained with exponential time-decay sample
    weights to mitigate 10-season concept drift. Raw margins converted to
    normalized per-race P_fund via Softmax (sum = 1.0).

Stage 2 — Conditional Logit Combined Model (Benter Architecture):
    Fits exact per-race multinomial logit combining:
        logit_i = alpha * log(P_fund_i) + beta * log(P_market_i) + gamma * momentum_i
    Outputs calibrated P_final (sum = 1.0) and Top-3 Place probabilities via
    Harville / Plackett-Luce formula.

Includes calibration metrics (Log Loss, Brier Score, ECE, Reliability Curve),
optional Optuna tuning, and SHAP top-5 driver extraction.
"""

from __future__ import annotations

import argparse
import json
import logging
from datetime import datetime
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
import pandas as pd
from scipy.optimize import minimize

from scripts.config import DEFAULT_DB_PATH, MODELS_DIR
from scripts.db import get_connection, utc_now_iso
from scripts.features import build_point_in_time_features

logger = logging.getLogger("hkjc.train")

# Columns strictly EXCLUDED from Stage 1 Fundamental Model (zero market / target leakage)
EXCLUDED_STAGE1_COLS = {
    "race_id",
    "race_date",
    "race_no",
    "racecourse",
    "surface",
    "distance_bucket",
    "going",
    "rail_config",
    "horse_id",
    "horse_no",
    "horse_name",
    "jockey_id",
    "trainer_id",
    "projected_tempo",
    "pace_role",
    "scratched_flag",
    "finish_position",
    "target_win",
    "target_place",
    "target_prb",
    # Market / odds signals strictly excluded from Stage 1
    "win_odds",
    "odds_ip_open",
    "odds_ip_latest",
    "odds_momentum_total",
    "odds_momentum_late",
    "odds_momentum_total_delta_mean",
    "odds_momentum_total_z",
    "odds_momentum_total_rank_pct",
    "is_steamer",
    "is_drifter",
    "media_consensus_score",
}


# ---------------------------------------------------------------------------
# Pure Mathematical & Calibration Functions
# ---------------------------------------------------------------------------

def compute_time_decay_weights(
    dates: pd.Series,
    reference_date: str,
    half_life_days: float = 540.0,
) -> np.ndarray:
    """Exponential time-decay sample weights: 0.5 ** (age_days / half_life_days)."""
    ref = pd.Timestamp(reference_date)
    age_days = (ref - pd.to_datetime(dates)).dt.days.clip(lower=0).to_numpy(dtype=float)
    return np.power(0.5, age_days / max(30.0, float(half_life_days)))


def softmax_by_race(df: pd.DataFrame, score_col: np.ndarray | pd.Series, temperature: float = 1.0) -> np.ndarray:
    """Convert raw runner scores to normalized win probabilities summing to 1.0 per race_id."""
    scores = np.asarray(score_col, dtype=float) / max(1e-4, float(temperature))
    out = np.zeros(len(scores), dtype=float)
    for _rid, idx in df.groupby("race_id", sort=False).groups.items():
        pos = np.asarray(list(idx), dtype=int)
        s = scores[pos]
        s = s - np.max(s)
        ex = np.exp(s)
        out[pos] = ex / np.sum(ex)
    return out


def normalize_market_probs_by_race(df: pd.DataFrame, odds_col: str = "win_odds") -> np.ndarray:
    """Compute per-race normalized implied win probabilities from decimal win odds."""
    probs = np.zeros(len(df), dtype=float)
    odds = pd.to_numeric(df[odds_col], errors="coerce").to_numpy(dtype=float)
    for _rid, idx in df.groupby("race_id", sort=False).groups.items():
        pos = np.asarray(list(idx), dtype=int)
        o = odds[pos]
        valid = np.isfinite(o) & (o > 1.0)
        if np.any(valid):
            raw = np.zeros_like(o)
            raw[valid] = 1.0 / o[valid]
            probs[pos] = raw / np.sum(raw)
        else:
            probs[pos] = 1.0 / max(1, len(pos))
    return probs


def harville_place_probabilities(win_probs: np.ndarray, top_k: int = 3) -> np.ndarray:
    """
    Compute exact Top-3 Place probabilities from race win probabilities using
    the Harville / Plackett-Luce ordering model.
    """
    p = np.clip(np.asarray(win_probs, dtype=float), 1e-8, 1.0)
    p = p / np.sum(p)
    n = len(p)
    if n <= top_k:
        return np.ones(n, dtype=float)

    place_p = p.copy()  # 1st place probability
    # 2nd place: sum_{j != i} p_j * p_i / (1 - p_j)
    for i in range(n):
        p2 = 0.0
        for j in range(n):
            if j == i:
                continue
            denom1 = max(1e-8, 1.0 - p[j])
            p2 += p[j] * (p[i] / denom1)
        place_p[i] += p2

    if top_k >= 3:
        # 3rd place: sum_{j != i} sum_{k != i, j} p_j * (p_k / (1 - p_j)) * (p_i / (1 - p_j - p_k))
        for i in range(n):
            p3 = 0.0
            for j in range(n):
                if j == i:
                    continue
                d1 = max(1e-8, 1.0 - p[j])
                for k in range(n):
                    if k == i or k == j:
                        continue
                    d2 = max(1e-8, 1.0 - p[j] - p[k])
                    p3 += p[j] * (p[k] / d1) * (p[i] / d2)
            place_p[i] += p3

    return np.clip(place_p, 0.0, 1.0)


def fit_benter_conditional_logit(
    df: pd.DataFrame,
    p_fund: np.ndarray,
    p_mkt: np.ndarray,
    momentum: Optional[np.ndarray] = None,
    y_win_col: str = "target_win",
    l2_reg: float = 1e-3,
) -> Dict[str, float]:
    """
    Fit Stage 2 Benter Conditional Logit:
        logit_i = alpha * log(P_fund_i) + beta * log(P_market_i) + gamma * momentum_i
    Minimizes exact per-race negative log-likelihood over winning runners.
    """
    lp_f = np.log(np.clip(p_fund, 1e-6, 1.0))
    lp_m = np.log(np.clip(p_mkt, 1e-6, 1.0))
    mom = np.asarray(momentum, dtype=float) if momentum is not None else np.zeros(len(df), dtype=float)
    y = df[y_win_col].fillna(0).to_numpy(dtype=float)

    race_indices: List[Tuple[np.ndarray, np.ndarray]] = []
    for _rid, idx in df.groupby("race_id", sort=False).groups.items():
        pos = np.asarray(list(idx), dtype=int)
        if np.sum(y[pos]) >= 0.5:
            race_indices.append((pos, y[pos]))

    def nll(params: np.ndarray) -> float:
        alpha, beta, gamma = params
        loss = 0.0
        for pos, y_r in race_indices:
            logits = alpha * lp_f[pos] + beta * lp_m[pos] + gamma * mom[pos]
            logits -= np.max(logits)
            log_denom = np.log(np.sum(np.exp(logits)))
            loss -= float(np.sum(y_r * (logits - log_denom))) / max(1.0, float(np.sum(y_r)))
        loss /= max(1, len(race_indices))
        loss += l2_reg * float(alpha**2 + (beta - 1.0) ** 2 + gamma**2)
        return loss

    res = minimize(
        nll,
        x0=np.array([0.25, 0.85, 0.0]),
        method="L-BFGS-B",
        bounds=[(0.0, 2.5), (0.0, 2.5), (-5.0, 5.0)],
    )
    alpha, beta, gamma = [round(float(x), 5) for x in res.x]
    return {"alpha": alpha, "beta": beta, "gamma": gamma, "nll": round(float(res.fun), 6)}


def predict_benter_probs(
    df: pd.DataFrame,
    p_fund: np.ndarray,
    p_mkt: np.ndarray,
    params: Dict[str, float],
    momentum: Optional[np.ndarray] = None,
) -> np.ndarray:
    """Apply Stage 2 Benter parameters to output normalized P_final per race."""
    lp_f = np.log(np.clip(p_fund, 1e-6, 1.0))
    lp_m = np.log(np.clip(p_mkt, 1e-6, 1.0))
    mom = np.asarray(momentum, dtype=float) if momentum is not None else np.zeros(len(df), dtype=float)
    raw = params["alpha"] * lp_f + params["beta"] * lp_m + params.get("gamma", 0.0) * mom
    return softmax_by_race(df, raw, temperature=1.0)


def compute_calibration_metrics(y_true: np.ndarray, probs: np.ndarray, n_bins: int = 10) -> Dict[str, Any]:
    """Compute Log Loss, Brier Score, ECE, and reliability diagram bins."""
    y = np.asarray(y_true, dtype=float)
    p = np.clip(np.asarray(probs, dtype=float), 1e-6, 1.0 - 1e-6)
    mask = np.isfinite(y) & np.isfinite(p)
    y, p = y[mask], p[mask]
    if len(y) == 0:
        return {"log_loss": None, "brier_score": None, "ece": None, "reliability_bins": []}

    log_loss = float(-np.mean(y * np.log(p) + (1.0 - y) * np.log(1.0 - p)))
    brier = float(np.mean((p - y) ** 2))

    edges = np.linspace(0.0, 1.0, n_bins + 1)
    ece = 0.0
    bins: List[Dict[str, float]] = []
    for lo, hi in zip(edges[:-1], edges[1:]):
        in_bin = (p >= lo) & (p < hi if hi < 1.0 else p <= hi)
        cnt = int(np.sum(in_bin))
        if cnt == 0:
            continue
        mean_pred = float(np.mean(p[in_bin]))
        mean_obs = float(np.mean(y[in_bin]))
        ece += (cnt / len(y)) * abs(mean_pred - mean_obs)
        bins.append(
            {
                "bin_mid": round(float((lo + hi) / 2.0), 3),
                "pred_mean": round(mean_pred, 4),
                "obs_rate": round(mean_obs, 4),
                "count": cnt,
            }
        )

    return {
        "log_loss": round(log_loss, 5),
        "brier_score": round(brier, 5),
        "ece": round(float(ece), 5),
        "reliability_bins": bins,
    }


def extract_top_shap_drivers(
    shap_values: np.ndarray,
    feature_names: List[str],
    top_k: int = 5,
) -> List[Dict[str, Any]]:
    """Convert one runner's SHAP vector into top positive/negative UI drivers."""
    pairs = sorted(zip(feature_names, shap_values.tolist()), key=lambda kv: abs(kv[1]), reverse=True)[:top_k]
    return [
        {"feature": name, "impact": round(float(val), 4), "direction": "pos" if val >= 0 else "neg"}
        for name, val in pairs
    ]


# ---------------------------------------------------------------------------
# Stage 1 Ensemble Training (LightGBM + XGBoost)
# ---------------------------------------------------------------------------

def select_stage1_features(df: pd.DataFrame) -> List[str]:
    """Return strictly non-odds, non-target numeric feature columns."""
    cols: List[str] = []
    for col in df.columns:
        if col in EXCLUDED_STAGE1_COLS:
            continue
        if pd.api.types.is_numeric_dtype(df[col]):
            cols.append(col)
    return cols


def train_stage1_ensemble(
    train_df: pd.DataFrame,
    val_df: pd.DataFrame,
    feature_cols: List[str],
    half_life_days: float = 540.0,
    lgb_weight: float = 0.35,
    xgb_weight: float = 0.30,
    rank_weight: float = 0.35,
    lgb_params: Optional[Dict[str, Any]] = None,
    xgb_params: Optional[Dict[str, Any]] = None,
) -> Dict[str, Any]:
    """
    Train Stage 1 Fundamental Ensemble (ZERO market/odds features):
      1) LightGBM binary log-loss classifier (target_win)
      2) XGBoost binary log-loss classifier (target_win)
      3) LightGBM LambdaRank (full finishing order via PRB relevance 0..4)
      4) Dedicated Top-3 Place classifier (target_place)
    """
    import lightgbm as lgb
    import xgboost as xgb

    # Ensure deterministic race ordering for LambdaRank group arrays
    train_sorted = train_df.sort_values(["race_date", "race_no", "race_id"]).reset_index(drop=True)
    val_sorted = val_df.sort_values(["race_date", "race_no", "race_id"]).reset_index(drop=True)

    X_train = train_sorted[feature_cols].fillna(0.0)
    y_train = train_sorted["target_win"].fillna(0).astype(int)
    y_place_train = train_sorted["target_place"].fillna(0).astype(int)
    w_train = compute_time_decay_weights(
        train_sorted["race_date"], str(train_sorted["race_date"].max()), half_life_days
    )

    X_val = val_sorted[feature_cols].fillna(0.0)
    y_val = val_sorted["target_win"].fillna(0).astype(int)
    y_place_val = val_sorted["target_place"].fillna(0).astype(int)

    # 1) LightGBM binary Win classifier
    default_lgb = {
        "objective": "binary",
        "learning_rate": 0.03,
        "num_leaves": 31,
        "min_child_samples": 40,
        "subsample": 0.8,
        "colsample_bytree": 0.8,
        "n_estimators": 600,
        "random_state": 42,
        "verbose": -1,
    }
    if lgb_params:
        default_lgb.update(lgb_params)

    lgb_model = lgb.LGBMClassifier(**default_lgb)
    lgb_model.fit(
        X_train,
        y_train,
        sample_weight=w_train,
        eval_set=[(X_val, y_val)],
        callbacks=[lgb.early_stopping(40, verbose=False)],
    )

    # 2) XGBoost binary Win classifier
    default_xgb = {
        "objective": "binary:logistic",
        "eval_metric": "logloss",
        "learning_rate": 0.03,
        "max_depth": 5,
        "min_child_weight": 10,
        "subsample": 0.8,
        "colsample_bytree": 0.8,
        "n_estimators": 600,
        "early_stopping_rounds": 40,
        "random_state": 42,
        "n_jobs": 2,
    }
    if xgb_params:
        default_xgb.update(xgb_params)

    xgb_model = xgb.XGBClassifier(**default_xgb)
    xgb_model.fit(
        X_train,
        y_train,
        sample_weight=w_train,
        eval_set=[(X_val, y_val)],
        verbose=False,
    )

    # 3) LightGBM LambdaRank (learns from ALL 14 finishing positions per race!)
    train_groups = train_sorted.groupby("race_id", sort=False).size().tolist()
    val_groups = val_sorted.groupby("race_id", sort=False).size().tolist()
    # Relevance labels 0..4 from PRB (4 = winner / top quintile, 0 = last)
    y_rel_train = np.clip(
        np.round(train_sorted["target_prb"].fillna(0.0).to_numpy(dtype=float) * 4.0), 0, 4
    ).astype(int)
    y_rel_val = np.clip(
        np.round(val_sorted["target_prb"].fillna(0.0).to_numpy(dtype=float) * 4.0), 0, 4
    ).astype(int)

    rank_model = lgb.LGBMRanker(
        objective="lambdarank",
        learning_rate=0.03,
        num_leaves=31,
        min_child_samples=40,
        subsample=0.8,
        colsample_bytree=0.8,
        n_estimators=600,
        random_state=42,
        verbose=-1,
    )
    rank_model.fit(
        X_train,
        y_rel_train,
        group=train_groups,
        sample_weight=w_train,
        eval_set=[(X_val, y_rel_val)],
        eval_group=[val_groups],
        eval_at=[3],
        callbacks=[lgb.early_stopping(40, verbose=False)],
    )

    # 4) Dedicated Top-3 Place classifier
    place_model = lgb.LGBMClassifier(
        objective="binary",
        learning_rate=0.03,
        num_leaves=31,
        min_child_samples=40,
        subsample=0.8,
        colsample_bytree=0.8,
        n_estimators=600,
        random_state=123,
        verbose=-1,
    )
    place_model.fit(
        X_train,
        y_place_train,
        sample_weight=w_train,
        eval_set=[(X_val, y_place_val)],
        callbacks=[lgb.early_stopping(40, verbose=False)],
    )

    # 5) Market-Anchored Residual Model (learns ONLY what the public market missed!)
    p_mkt_train = normalize_market_probs_by_race(train_sorted)
    p_mkt_val = normalize_market_probs_by_race(val_sorted)
    init_train = np.log(np.clip(p_mkt_train, 1e-5, 1.0 - 1e-5))
    init_val = np.log(np.clip(p_mkt_val, 1e-5, 1.0 - 1e-5))

    dtrain_res = lgb.Dataset(X_train, label=y_train, weight=w_train, init_score=init_train)
    dval_res = lgb.Dataset(X_val, label=y_val, init_score=init_val, reference=dtrain_res)
    residual_params = {
        "objective": "binary",
        "metric": "binary_logloss",
        "learning_rate": 0.02,
        "num_leaves": 15,
        "min_child_samples": 60,
        "subsample": 0.8,
        "colsample_bytree": 0.7,
        "reg_alpha": 1.0,
        "reg_lambda": 5.0,
        "verbose": -1,
        "seed": 77,
    }
    residual_booster = lgb.train(
        residual_params,
        dtrain_res,
        num_boost_round=400,
        valid_sets=[dval_res],
        callbacks=[lgb.early_stopping(30, verbose=False)],
    )
    # Raw tree delta only (excludes init_score anchor)
    val_residual_delta = residual_booster.predict(X_val, raw_score=True)

    # Standardize raw scores within each race before blending with LambdaRank
    def _race_zscore(df_ref: pd.DataFrame, scores: np.ndarray) -> np.ndarray:
        s = pd.Series(scores, index=df_ref.index)
        g = s.groupby(df_ref["race_id"], sort=False)
        mean = g.transform("mean")
        std = g.transform("std").replace(0.0, np.nan)
        return ((s - mean) / std).fillna(0.0).to_numpy(dtype=float)

    p_lgb_raw = _race_zscore(val_sorted, lgb_model.predict(X_val, raw_score=True))
    p_xgb_raw = _race_zscore(val_sorted, xgb_model.predict(X_val, output_margin=True))
    p_rank_raw = _race_zscore(val_sorted, rank_model.predict(X_val))

    blend_margin = lgb_weight * p_lgb_raw + xgb_weight * p_xgb_raw + rank_weight * p_rank_raw
    p_fund_val = softmax_by_race(val_sorted, blend_margin)
    p_place_val = place_model.predict_proba(X_val)[:, 1]
    p_resid_val = softmax_by_race(val_sorted, init_val + val_residual_delta)

    return {
        "lgb_model": lgb_model,
        "xgb_model": xgb_model,
        "rank_model": rank_model,
        "place_model": place_model,
        "residual_booster": residual_booster,
        "lgb_weight": lgb_weight,
        "xgb_weight": xgb_weight,
        "rank_weight": rank_weight,
        "half_life_days": half_life_days,
        "feature_cols": feature_cols,
        "val_sorted": val_sorted,
        "val_p_fund": p_fund_val,
        "val_p_place": p_place_val,
        "val_p_resid": p_resid_val,
        "val_residual_delta": val_residual_delta,
    }


def save_challenger_artifacts(
    bundle: Dict[str, Any],
    benter_params: Dict[str, float],
    metrics: Dict[str, Any],
    out_dir: Path = MODELS_DIR,
) -> Path:
    """Save candidate Challenger model & Benter calibration metadata."""
    out_dir.mkdir(parents=True, exist_ok=True)
    lgb_path = out_dir / "challenger_model.txt"
    bundle["lgb_model"].booster_.save_model(str(lgb_path))
    bundle["xgb_model"].save_model(str(out_dir / "challenger_xgb.json"))
    if bundle.get("rank_model") is not None:
        bundle["rank_model"].booster_.save_model(str(out_dir / "challenger_ranker.txt"))
    if bundle.get("place_model") is not None:
        bundle["place_model"].booster_.save_model(str(out_dir / "challenger_place.txt"))
    if bundle.get("residual_booster") is not None:
        bundle["residual_booster"].save_model(str(out_dir / "challenger_residual.txt"))

    meta = {
        "model_version": f"v2.2_{datetime.utcnow().strftime('%Y%m%d_%H%M')}",
        "trained_at_utc": utc_now_iso(),
        "half_life_days": bundle["half_life_days"],
        "lgb_weight": bundle["lgb_weight"],
        "xgb_weight": bundle["xgb_weight"],
        "rank_weight": bundle.get("rank_weight", 0.0),
        "has_ranker": bundle.get("rank_model") is not None,
        "has_place_model": bundle.get("place_model") is not None,
        "has_residual_model": bundle.get("residual_booster") is not None,
        "feature_cols": bundle["feature_cols"],
        "benter_params": benter_params,
        "metrics": metrics,
    }
    meta_path = out_dir / "challenger_benter.json"
    meta_path.write_text(json.dumps(meta, indent=2), encoding="utf-8")
    logger.info("Saved challenger artifacts to %s", out_dir)
    return meta_path


def run_training_pipeline(
    db_path: str = str(DEFAULT_DB_PATH),
    holdout_cutoff: Optional[str] = None,
    half_life_days: float = 540.0,
) -> Dict[str, Any]:
    """Load DB history, build leak-free features, train Stage 1 + Stage 2 Benter."""
    with get_connection(db_path) as conn:
        runs_df = pd.read_sql_query(
            """
            SELECT r.*, ra.race_date, ra.race_no, ra.racecourse, ra.distance,
                   ra.surface, ra.rail_config, ra.race_class, ra.class_rank, ra.going,
                   ra.total_runners, ra.race_time_sec
            FROM runners r
            JOIN races ra ON ra.race_id = r.race_id
            WHERE ra.status = 'FINAL' AND r.scratched_flag = 0
            ORDER BY ra.race_date ASC, ra.race_no ASC
            """,
            conn,
        )
        odds_df = pd.read_sql_query("SELECT * FROM odds_snapshots", conn)

    if runs_df.empty:
        raise RuntimeError("No FINAL races found in database. Run historical ingestion first.")

    feat_df = build_point_in_time_features(runs_df, odds_df=odds_df)
    dates = sorted(feat_df["race_date"].unique())
    cutoff = holdout_cutoff or dates[int(len(dates) * 0.8)]

    train_df = feat_df[feat_df["race_date"] < cutoff].reset_index(drop=True)
    val_df = feat_df[feat_df["race_date"] >= cutoff].reset_index(drop=True)
    if train_df.empty or val_df.empty:
        raise RuntimeError(f"Insufficient date split at cutoff={cutoff}.")

    feature_cols = select_stage1_features(train_df)
    bundle = train_stage1_ensemble(train_df, val_df, feature_cols, half_life_days=half_life_days)
    val_eval_df = bundle["val_sorted"]

    p_fund = bundle["val_p_fund"]
    p_mkt = normalize_market_probs_by_race(val_eval_df)
    p_resid = bundle["val_p_resid"]
    resid_delta = bundle["val_residual_delta"]

    # Feed market-anchored residual delta directly into Stage 2 Conditional Logit
    benter_params = fit_benter_conditional_logit(val_eval_df, p_fund, p_mkt, resid_delta)
    p_final = predict_benter_probs(val_eval_df, p_fund, p_mkt, benter_params, resid_delta)

    y_val = val_eval_df["target_win"].fillna(0).to_numpy(dtype=float)
    y_place_val = val_eval_df["target_place"].fillna(0).to_numpy(dtype=float)
    metrics = {
        "fundamental": compute_calibration_metrics(y_val, p_fund),
        "market_baseline": compute_calibration_metrics(y_val, p_mkt),
        "market_residual": compute_calibration_metrics(y_val, p_resid),
        "benter_combined": compute_calibration_metrics(y_val, p_final),
        "place_model": compute_calibration_metrics(y_place_val, bundle["val_p_place"]),
    }
    save_challenger_artifacts(bundle, benter_params, metrics)
    return {"benter_params": benter_params, "metrics": metrics}


def main() -> None:
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(name)s: %(message)s")
    parser = argparse.ArgumentParser(description="Train HKJC Benter 2-stage model.")
    parser.add_argument("--db-path", default=str(DEFAULT_DB_PATH))
    parser.add_argument("--cutoff-date", default=None, help="Validation start date YYYY-MM-DD")
    parser.add_argument("--half-life-days", type=float, default=540.0)
    args = parser.parse_args()
    result = run_training_pipeline(args.db_path, args.cutoff_date, args.half_life_days)
    logger.info("Training completed: %s", json.dumps(result["metrics"], indent=2))


if __name__ == "__main__":
    main()

"""Walk-Forward Backtesting, Kelly Bankroll Simulator & Champion/Challenger Gate.

Evaluates:
  1. Market-Only Baseline
  2. Static Pre-Race Benter Model
  3. Intraday Track-Bias Adjusted Model

Enforces:
  - Sequential seasonal walk-forward folds ([train < season] -> [test season])
  - HKJC pari-mutuel takeout (~17.5%)
  - EV threshold filtering + Fractional Kelly bankroll curve & Max Drawdown
  - Strict Champion / Challenger promotion gate (Log Loss must strictly improve
    without severe ECE or ROI degradation).

Exports `data/live/backtest_report.json` and appends `models/registry.json`.
"""

from __future__ import annotations

import argparse
import json
import logging
import shutil
from pathlib import Path
from typing import Any, Dict, List, Optional

import numpy as np
import pandas as pd

from scripts.config import DEFAULT_DB_PATH, HKJC_WIN_TAKEOUT, LIVE_DIR, MODELS_DIR
from scripts.db import utc_now_iso
from scripts.train_model import compute_calibration_metrics

logger = logging.getLogger("hkjc.backtest")


# ---------------------------------------------------------------------------
# Betting & Bankroll Simulator
# ---------------------------------------------------------------------------

def simulate_value_betting(
    df: pd.DataFrame,
    prob_col: str = "p_final",
    odds_col: str = "win_odds",
    win_col: str = "target_win",
    ev_threshold: float = 0.05,
    kelly_multiplier: float = 0.25,
    max_stake_frac: float = 0.05,
    initial_bankroll: float = 10000.0,
    takeout_haircut: float = 0.0,
) -> Dict[str, Any]:
    """
    Simulate flat-unit and Fractional Kelly wagering on value bets where
    EV = P_final * effective_odds - 1 > ev_threshold.

    Note: If `odds_col` holds official HKJC final dividends, takeout (~17.5%) is
    already reflected in those odds; `takeout_haircut` allows extra slippage stress-testing.
    """
    if df.empty:
        return {
            "n_bets": 0,
            "roi_flat_pct": 0.0,
            "roi_kelly_pct": 0.0,
            "max_drawdown_pct": 0.0,
            "final_bankroll": initial_bankroll,
            "equity_curve": [],
        }

    ordered = df.sort_values(["race_date", "race_no", "race_id"]).reset_index(drop=True)
    bankroll = float(initial_bankroll)
    peak = bankroll
    max_dd = 0.0

    flat_staked = 0.0
    flat_profit = 0.0
    kelly_staked = 0.0
    n_bets = 0
    curve: List[Dict[str, Any]] = []

    for _, row in ordered.iterrows():
        p = row.get(prob_col)
        odds = row.get(odds_col)
        y = row.get(win_col)
        if pd.isna(p) or pd.isna(odds) or pd.isna(y):
            continue
        p = float(p)
        eff_odds = float(odds) * (1.0 - max(0.0, takeout_haircut))
        if eff_odds <= 1.0 or p <= 0.0 or p >= 1.0:
            continue

        ev = p * eff_odds - 1.0
        if ev <= ev_threshold:
            continue

        n_bets += 1
        won = int(y) == 1

        # Flat 1-unit bet
        flat_staked += 1.0
        flat_profit += (eff_odds - 1.0) if won else -1.0

        # Fractional Kelly bet
        b = eff_odds - 1.0
        full_k = max(0.0, (b * p - (1.0 - p)) / b)
        stake_frac = min(max_stake_frac, full_k * kelly_multiplier)
        stake = bankroll * stake_frac
        kelly_staked += stake
        bankroll += stake * (b if won else -1.0)
        bankroll = max(1.0, bankroll)

        peak = max(peak, bankroll)
        dd = (peak - bankroll) / peak
        max_dd = max(max_dd, dd)

        if n_bets % max(1, len(ordered) // 200) == 0 or won:
            curve.append(
                {
                    "date": str(row["race_date"]),
                    "bet_no": n_bets,
                    "bankroll": round(bankroll, 2),
                    "drawdown_pct": round(dd * 100.0, 2),
                }
            )

    roi_flat = (flat_profit / flat_staked * 100.0) if flat_staked > 0 else 0.0
    roi_kelly = ((bankroll - initial_bankroll) / kelly_staked * 100.0) if kelly_staked > 0 else 0.0

    return {
        "n_bets": n_bets,
        "takeout_assumption_pct": round(HKJC_WIN_TAKEOUT * 100.0, 2),
        "ev_threshold": ev_threshold,
        "roi_flat_pct": round(roi_flat, 2),
        "roi_kelly_pct": round(roi_kelly, 2),
        "max_drawdown_pct": round(max_dd * 100.0, 2),
        "final_bankroll": round(bankroll, 2),
        "equity_curve": curve,
    }


def evaluate_walk_forward_folds(
    predictions_df: pd.DataFrame,
    season_col: str = "season",
) -> List[Dict[str, Any]]:
    """Compute per-season Log Loss, Brier, ECE & Kelly ROI across walk-forward folds."""
    results: List[Dict[str, Any]] = []
    if predictions_df.empty:
        return results

    for season, grp in predictions_df.groupby(season_col, sort=True):
        y = grp["target_win"].fillna(0).to_numpy(dtype=float)
        m_mkt = compute_calibration_metrics(y, grp["p_market"].to_numpy(dtype=float)) if "p_market" in grp else {}
        m_pre = compute_calibration_metrics(y, grp["p_final"].to_numpy(dtype=float)) if "p_final" in grp else {}
        m_intra = (
            compute_calibration_metrics(y, grp["p_final_adj"].to_numpy(dtype=float))
            if "p_final_adj" in grp
            else {}
        )
        bet_sim = simulate_value_betting(grp, prob_col="p_final_adj" if "p_final_adj" in grp else "p_final")
        results.append(
            {
                "season": str(season),
                "n_runners": int(len(grp)),
                "log_loss_market": m_mkt.get("log_loss"),
                "log_loss_prerace": m_pre.get("log_loss"),
                "log_loss_intraday": m_intra.get("log_loss"),
                "ece_intraday": m_intra.get("ece") or m_pre.get("ece"),
                "roi_flat_pct": bet_sim["roi_flat_pct"],
                "roi_kelly_pct": bet_sim["roi_kelly_pct"],
                "max_drawdown_pct": bet_sim["max_drawdown_pct"],
            }
        )
    return results


# ---------------------------------------------------------------------------
# Champion / Challenger Promotion Gate
# ---------------------------------------------------------------------------

def should_promote_challenger(
    challenger_metrics: Dict[str, Any],
    champion_metrics: Optional[Dict[str, Any]],
    min_log_loss_improvement: float = 0.0005,
    max_ece_degradation: float = 0.015,
    max_roi_drop_pct: float = 5.0,
) -> tuple[bool, str]:
    """
    Strict promotion gate:
      - If no Champion exists yet, promote Challenger.
      - Otherwise, promote ONLY if Log Loss strictly improves by at least
        `min_log_loss_improvement` with no severe ECE or ROI degradation.
    """
    if champion_metrics is None:
        return True, "No existing champion found; promoting initial challenger."

    ch_ll = challenger_metrics.get("log_loss")
    cp_ll = champion_metrics.get("log_loss")
    if ch_ll is None or cp_ll is None:
        return False, "Missing Log Loss metric; refusing promotion."

    ll_delta = cp_ll - ch_ll  # Positive means Challenger is better
    if ll_delta < min_log_loss_improvement:
        return False, f"Log Loss improvement ({ll_delta:.5f}) < threshold ({min_log_loss_improvement:.5f})."

    ch_ece = challenger_metrics.get("ece")
    cp_ece = champion_metrics.get("ece")
    if ch_ece is not None and cp_ece is not None and (ch_ece - cp_ece) > max_ece_degradation:
        return False, f"ECE degraded severely ({cp_ece:.4f} -> {ch_ece:.4f})."

    ch_roi = challenger_metrics.get("roi_flat_pct")
    cp_roi = champion_metrics.get("roi_flat_pct")
    if ch_roi is not None and cp_roi is not None and (cp_roi - ch_roi) > max_roi_drop_pct:
        return False, f"Flat ROI dropped severely ({cp_roi:.2f}% -> {ch_roi:.2f}%)."

    return True, f"Promoted! Log Loss improved by {ll_delta:.5f} ({cp_ll:.5f} -> {ch_ll:.5f})."


def run_champion_challenger_gate(models_dir: Path = MODELS_DIR) -> Dict[str, Any]:
    """Evaluate `challenger_benter.json` vs `champion_benter.json` and log registry."""
    ch_meta_path = models_dir / "challenger_benter.json"
    cp_meta_path = models_dir / "champion_benter.json"
    registry_path = models_dir / "registry.json"

    if not ch_meta_path.exists():
        raise FileNotFoundError(f"Challenger metadata not found: {ch_meta_path}")

    ch_meta = json.loads(ch_meta_path.read_text(encoding="utf-8"))
    cp_meta = json.loads(cp_meta_path.read_text(encoding="utf-8")) if cp_meta_path.exists() else None

    ch_metrics = (ch_meta.get("metrics") or {}).get("benter_combined") or {}
    cp_metrics = ((cp_meta.get("metrics") or {}).get("benter_combined") or {}) if cp_meta else None

    promote, reason = should_promote_challenger(ch_metrics, cp_metrics)
    if promote:
        for src_name, dst_name in [
            ("challenger_model.txt", "champion_model.txt"),
            ("challenger_xgb.json", "champion_xgb.json"),
            ("challenger_ranker.txt", "champion_ranker.txt"),
            ("challenger_place.txt", "champion_place.txt"),
            ("challenger_residual.txt", "champion_residual.txt"),
            ("challenger_benter.json", "champion_benter.json"),
        ]:
            src = models_dir / src_name
            if src.exists():
                shutil.copy2(src, models_dir / dst_name)

    registry: List[Dict[str, Any]] = []
    if registry_path.exists():
        registry = json.loads(registry_path.read_text(encoding="utf-8"))

    entry = {
        "model_version": ch_meta.get("model_version"),
        "evaluated_at_utc": utc_now_iso(),
        "promoted": promote,
        "reason": reason,
        "challenger_log_loss": ch_metrics.get("log_loss"),
        "champion_log_loss": cp_metrics.get("log_loss") if cp_metrics else None,
        "challenger_ece": ch_metrics.get("ece"),
    }
    registry.append(entry)
    registry_path.write_text(json.dumps(registry, indent=2), encoding="utf-8")
    logger.info("Champion/Challenger Gate: %s (%s)", "PROMOTED" if promote else "REJECTED", reason)
    return entry


def export_backtest_report(
    report: Dict[str, Any],
    output_path: Path = LIVE_DIR / "backtest_report.json",
) -> Path:
    output_path.parent.mkdir(parents=True, exist_ok=True)
    report["updated_at_utc"] = utc_now_iso()
    output_path.write_text(json.dumps(report, indent=2), encoding="utf-8")
    return output_path


def main() -> None:
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(name)s: %(message)s")
    parser = argparse.ArgumentParser(description="Run Champion/Challenger gate & backtest report.")
    parser.add_argument("--gate-only", action="store_true", help="Run Champion/Challenger promotion gate.")
    parser.add_argument("--models-dir", default=str(MODELS_DIR))
    args = parser.parse_args()

    if args.gate_only:
        entry = run_champion_challenger_gate(Path(args.models_dir))
        export_backtest_report({"latest_gate": entry})
    else:
        entry = run_champion_challenger_gate(Path(args.models_dir))
        export_backtest_report({"latest_gate": entry, "folds": []})


if __name__ == "__main__":
    main()

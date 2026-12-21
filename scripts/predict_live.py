"""End-to-end live multi-race inference & JSON exporter (HKJC Quant v2.0).

Loads promoted Champion models (`models/champion_model.txt`, `champion_xgb.json`,
`champion_benter.json`), builds strict point-in-time features for EVERY race
(R1..R11) on `target_date` using strictly historical runs (`< target_date`),
applies Stage 1 Softmax + Stage 2 Benter Conditional Logit + Harville Top-3
Place + Bayesian intraday track bias adjustment + Top-5 SHAP drivers, and
exports `data/live/predictions_live.json` for the Cloudflare Pages terminal.
"""

from __future__ import annotations

import argparse
import json
import logging
from datetime import date
from pathlib import Path
from typing import Any, Dict, List, Optional

import numpy as np
import pandas as pd

from scripts.config import DEFAULT_DB_PATH, HTTP_HEADERS, LIVE_DIR, MODELS_DIR, REQUEST_TIMEOUT_SEC
from scripts.db import get_connection, init_db, utc_now_iso
from scripts.features import build_point_in_time_features
from scripts.fetch_hkjc_history import _extract_query_param, _safe_int
from scripts.intraday_update import (
    DEFAULT_PRIOR_STRENGTH,
    apply_intraday_bias_adjustments,
    compute_intraday_bias_state,
)
from scripts.train_model import (
    extract_top_shap_drivers,
    harville_place_probabilities,
    normalize_market_probs_by_race,
    predict_benter_probs,
    softmax_by_race,
)

logger = logging.getLogger("hkjc.predict_live")

HKJC_RACECARD_ZH_URL = "https://racing.hkjc.com/racing/information/Chinese/Racing/RaceCard.aspx"
HKJC_RESULTS_ZH_URL = "https://racing.hkjc.com/racing/information/Chinese/Racing/LocalResults.aspx"


def fetch_hkjc_chinese_names(
    race_date: str,
    racecourse: str,
    race_no: int,
) -> Dict[str, Dict[str, str]]:
    """
    Fetch official HKJC Traditional Chinese names (馬名, 騎師, 練馬師) for a race.
    Tries Chinese RaceCard.aspx first (upcoming/live meetings), then falls back
    to Chinese LocalResults.aspx (completed past meetings).
    Never raises: returns {} gracefully on network/layout errors.
    """
    try:
        import requests
        from bs4 import BeautifulSoup

        params = {
            "RaceDate": race_date.replace("-", "/"),
            "Racecourse": racecourse,
            "RaceNo": race_no,
        }

        # 1) Try Chinese RaceCard (upcoming / live meetings)
        resp = requests.get(HKJC_RACECARD_ZH_URL, params=params, headers=HTTP_HEADERS, timeout=REQUEST_TIMEOUT_SEC)
        resp.raise_for_status()
        resp.encoding = "utf-8"
        soup = BeautifulSoup(resp.text, "lxml")
        card_table = soup.select_one("table.starter") or soup.select_one("div.starter table")
        if card_table is not None:
            mapping: Dict[str, Dict[str, str]] = {}
            tbody = card_table.find("tbody") or card_table
            for tr in tbody.find_all("tr"):
                tds = tr.find_all("td")
                if len(tds) < 10:
                    continue
                horse_no = _safe_int(tds[0].get_text(strip=True))
                horse_a = tds[3].find("a")
                horse_zh = horse_a.get_text(strip=True) if horse_a else tds[3].get_text(strip=True)
                horse_id = (
                    _extract_query_param(horse_a["href"], "HorseId")
                    if horse_a and horse_a.has_attr("href")
                    else None
                )
                jockey_a = tds[6].find("a")
                jockey_zh = jockey_a.get_text(strip=True) if jockey_a else tds[6].get_text(strip=True)
                trainer_a = tds[9].find("a")
                trainer_zh = trainer_a.get_text(strip=True) if trainer_a else tds[9].get_text(strip=True)
                entry = {"horse_name": horse_zh, "jockey_name": jockey_zh, "trainer_name": trainer_zh}
                if horse_id:
                    mapping[horse_id] = entry
                if horse_no is not None:
                    mapping[f"no:{horse_no}"] = entry
            if mapping:
                return mapping

        # 2) Fallback: Chinese LocalResults (completed past meetings)
        resp_res = requests.get(HKJC_RESULTS_ZH_URL, params=params, headers=HTTP_HEADERS, timeout=REQUEST_TIMEOUT_SEC)
        resp_res.raise_for_status()
        resp_res.encoding = "utf-8"
        soup_res = BeautifulSoup(resp_res.text, "lxml")
        perf_table = (
            soup_res.select_one("div.performance table")
            or soup_res.select_one("table.performance")
            or soup_res.select_one("table.draggable")
        )
        if perf_table is None:
            return {}

        mapping_res: Dict[str, Dict[str, str]] = {}
        tbody_res = perf_table.find("tbody") or perf_table
        for tr in tbody_res.find_all("tr"):
            tds = tr.find_all("td")
            if len(tds) < 6:
                continue
            horse_no = _safe_int(tds[1].get_text(strip=True))
            horse_a = tds[2].find("a")
            horse_zh = horse_a.get_text(strip=True) if horse_a else tds[2].get_text(strip=True)
            horse_id = (
                _extract_query_param(horse_a["href"], "HorseId")
                if horse_a and horse_a.has_attr("href")
                else None
            )
            jockey_a = tds[3].find("a")
            jockey_zh = jockey_a.get_text(strip=True) if jockey_a else tds[3].get_text(strip=True)
            trainer_a = tds[4].find("a")
            trainer_zh = trainer_a.get_text(strip=True) if trainer_a else tds[4].get_text(strip=True)
            entry = {"horse_name": horse_zh, "jockey_name": jockey_zh, "trainer_name": trainer_zh}
            if horse_id:
                mapping_res[horse_id] = entry
            if horse_no is not None:
                mapping_res[f"no:{horse_no}"] = entry
        return mapping_res
    except Exception as exc:
        logger.warning("Could not fetch Chinese names for %s %s R%d: %s", race_date, racecourse, race_no, exc)
        return {}

GOING_ZH: Dict[str, str] = {
    "GF": "好至快地",
    "G": "好地",
    "GY": "好至黏地",
    "Y": "黏地",
    "YS": "黏至軟地",
    "S": "軟地",
    "H": "爛地",
    "FT": "快地",
    "GD": "好地",
    "WF": "濕快地",
    "WS": "濕慢地",
}

FEATURE_ZH: Dict[str, str] = {
    "speed_fig_avg3": "近3仗平均速度指數",
    "speed_fig_gl_adj_avg3": "蝕位補償速度指數",
    "speed_fig_gl_adj_avg3_z": "蝕位補償速度 (同場相對)",
    "closing_eff_avg3": "步速調整末段衝刺效率",
    "early_speed_idx": "早段前速指數",
    "pace_match_adv": "步速配搭優勢",
    "prb_avg5": "近5仗擊敗對手比例 (PRB)",
    "future_form_idx": "同場對手再出實力指數",
    "affinity_bayesian_prb": "場地途程貝葉斯適應度",
    "horse_elo": "馬匹動態 Elo 評分",
    "jockey_elo": "騎師動態 Elo 評分",
    "trainer_elo": "練馬師動態 Elo 評分",
    "layoff_days": "休戰日數",
    "bounce_risk": "高峯後回氣風險",
    "weight_to_bw_ratio": "負磅佔體重比例",
    "actual_weight_delta": "負磅增減",
    "horse_weight_delta": "體重增減",
    "jt_combo_sr": "騎練合作勝率",
    "ft_blinkers": "首次配眼罩",
    "ft_tongue_tie": "首次綁舌帶",
    "ft_hood": "首次配頭罩",
    "draw": "排檔",
    "rating_num": "官方評分",
}


def _compute_shap_rows(lgb_booster: Any, X: pd.DataFrame, feature_cols: List[str]) -> List[List[Dict[str, Any]]]:
    """Compute Top-5 SHAP drivers per row using LightGBM TreeSHAP contrib."""
    try:
        contrib = lgb_booster.predict(X, pred_contrib=True)
        # Last column is bias term; exclude it
        shap_mat = np.asarray(contrib[:, :-1], dtype=float)
    except Exception as exc:
        logger.warning("SHAP contrib unavailable (%s); falling back to empty drivers.", exc)
        return [[] for _ in range(len(X))]

    out: List[List[Dict[str, Any]]] = []
    for i in range(len(X)):
        raw_top = extract_top_shap_drivers(shap_mat[i], feature_cols, top_k=5)
        for item in raw_top:
            item["label"] = FEATURE_ZH.get(item["feature"], item["feature"])
        out.append(raw_top)
    return out


def predict_meeting(
    target_date: str,
    db_path: str = str(DEFAULT_DB_PATH),
    models_dir: Path = MODELS_DIR,
    output_path: Path = LIVE_DIR / "predictions_live.json",
    only_race_no: Optional[int] = None,
) -> Dict[str, Any]:
    """Generate calibrated predictions for all races on `target_date`."""
    import lightgbm as lgb
    import xgboost as xgb

    meta_path = models_dir / "champion_benter.json"
    lgb_path = models_dir / "champion_model.txt"
    xgb_path = models_dir / "champion_xgb.json"

    if not (meta_path.exists() and lgb_path.exists() and xgb_path.exists()):
        raise FileNotFoundError(
            f"Champion model artifacts missing in {models_dir}. "
            "Run `python -m scripts.train_model` and `python -m scripts.backtest --gate-only` first."
        )

    meta = json.loads(meta_path.read_text(encoding="utf-8"))
    feature_cols: List[str] = meta["feature_cols"]
    lgb_weight = float(meta.get("lgb_weight", 0.55))
    xgb_weight = float(meta.get("xgb_weight", 0.45))
    benter_params: Dict[str, float] = meta["benter_params"]

    lgb_booster = lgb.Booster(model_file=str(lgb_path))
    xgb_model = xgb.XGBClassifier()
    xgb_model.load_model(str(xgb_path))

    init_db(db_path)
    with get_connection(db_path) as conn:
        hist_df = pd.read_sql_query(
            """
            SELECT r.*, ra.race_date, ra.race_no, ra.racecourse, ra.distance,
                   ra.surface, ra.rail_config, ra.race_class, ra.class_rank, ra.going,
                   ra.total_runners, ra.race_time_sec
            FROM runners r
            JOIN races ra ON ra.race_id = r.race_id
            WHERE ra.race_date < ? AND ra.status = 'FINAL'
            ORDER BY ra.race_date ASC, ra.race_no ASC
            """,
            conn,
            params=(target_date,),
        )
        today_df = pd.read_sql_query(
            """
            SELECT r.*, ra.race_date, ra.race_no, ra.racecourse, ra.distance,
                   ra.surface, ra.rail_config, ra.race_class, ra.class_rank, ra.going,
                   ra.total_runners, ra.race_time_sec
            FROM runners r
            JOIN races ra ON ra.race_id = r.race_id
            WHERE ra.race_date = ?
            ORDER BY ra.race_no ASC, r.horse_no ASC
            """,
            conn,
            params=(target_date,),
        )
        odds_df = pd.read_sql_query(
            """
            SELECT o.* FROM odds_snapshots o
            JOIN races ra ON ra.race_id = o.race_id
            WHERE ra.race_date = ?
            ORDER BY o.timestamp_utc ASC
            """,
            conn,
            params=(target_date,),
        )
        weather_rows = conn.execute(
            """
            SELECT station_code, avg_temp_c, humidity_pct, rainfall_mm
            FROM weather_observations
            WHERE race_date = ?
            ORDER BY obs_time_utc DESC
            """,
            (target_date,),
        ).fetchall()

    if today_df.empty:
        logger.warning(
            "No racecard rows found for %s (non-race day or card not yet published). Skipping predictions.",
            target_date,
        )
        return {"race_date": target_date, "updated_at_utc": utc_now_iso(), "races": []}

    # Map weather by station code
    weather_by_station: Dict[str, Dict[str, float]] = {}
    for w in weather_rows:
        st = w["station_code"]
        if st not in weather_by_station:
            weather_by_station[st] = {
                "temp_c": float(w["avg_temp_c"]) if w["avg_temp_c"] is not None else 22.0,
                "humidity_pct": float(w["humidity_pct"]) if w["humidity_pct"] is not None else 65.0,
                "rainfall_mm": float(w["rainfall_mm"]) if w["rainfall_mm"] is not None else 0.0,
            }

    # Build odds history sparkline map (race_id -> horse_id -> list of win_odds)
    odds_history_map: Dict[str, Dict[str, List[float]]] = {}
    latest_odds_map: Dict[str, Dict[str, float]] = {}
    if not odds_df.empty:
        for (rid, hid), grp in odds_df.groupby(["race_id", "horse_id"]):
            vals = [round(float(x), 2) for x in grp["win_odds"].dropna().tolist()[-8:]]
            if vals:
                odds_history_map.setdefault(str(rid), {})[str(hid)] = vals
                latest_odds_map.setdefault(str(rid), {})[str(hid)] = vals[-1]

    # Combine strictly historical + target day (features.py processes strictly one date at a time)
    combined_df = pd.concat([hist_df, today_df], ignore_index=True)
    feat_all = build_point_in_time_features(combined_df, odds_df=odds_df if not odds_df.empty else None)
    feat_today = feat_all[feat_all["race_date"] == target_date].copy().reset_index(drop=True)

    # Replace win_odds with latest live snapshot where available
    for i, row in feat_today.iterrows():
        live_o = latest_odds_map.get(str(row["race_id"]), {}).get(str(row["horse_id"]))
        if live_o is not None:
            feat_today.at[i, "win_odds"] = live_o

    # Ensure every expected model column exists
    for col in feature_cols:
        if col not in feat_today.columns:
            feat_today[col] = 0.0

    X = feat_today[feature_cols].fillna(0.0)
    lgb_raw = lgb_booster.predict(X, raw_score=True)
    xgb_raw = xgb_model.predict(X, output_margin=True)

    ranker_path = models_dir / "champion_ranker.txt"
    rank_weight = float(meta.get("rank_weight", 0.0))
    if ranker_path.exists() and rank_weight > 0.0:
        rank_booster = lgb.Booster(model_file=str(ranker_path))
        rank_raw = rank_booster.predict(X)

        def _rz(arr: np.ndarray) -> np.ndarray:
            s = pd.Series(arr, index=feat_today.index)
            g = s.groupby(feat_today["race_id"], sort=False)
            return ((s - g.transform("mean")) / g.transform("std").replace(0.0, np.nan)).fillna(0.0).to_numpy(dtype=float)

        blend_margin = lgb_weight * _rz(lgb_raw) + xgb_weight * _rz(xgb_raw) + rank_weight * _rz(rank_raw)
    else:
        blend_margin = lgb_weight * lgb_raw + xgb_weight * xgb_raw

    # Optional dedicated Top-3 Place model (blended with Harville in race loop)
    place_path = models_dir / "champion_place.txt"
    if place_path.exists():
        place_booster = lgb.Booster(model_file=str(place_path))
        feat_today["p_place_model"] = np.clip(place_booster.predict(X), 0.0, 1.0)
    else:
        feat_today["p_place_model"] = np.nan

    feat_today["p_fund"] = softmax_by_race(feat_today, blend_margin)
    feat_today["p_market"] = normalize_market_probs_by_race(feat_today)

    # Use Market-Anchored Residual delta if v2.2 champion_residual.txt is present
    resid_path = models_dir / "champion_residual.txt"
    if resid_path.exists() and meta.get("has_residual_model"):
        resid_booster = lgb.Booster(model_file=str(resid_path))
        signal = resid_booster.predict(X, raw_score=True)
    else:
        signal = feat_today["odds_momentum_total"].fillna(0.0).to_numpy(dtype=float)

    feat_today["p_final"] = predict_benter_probs(
        feat_today,
        feat_today["p_fund"].to_numpy(dtype=float),
        feat_today["p_market"].to_numpy(dtype=float),
        benter_params,
        signal,
    )
    shap_drivers = _compute_shap_rows(lgb_booster, X, feature_cols)
    feat_today["shap_top"] = shap_drivers

    # Lookup metadata (jockey/trainer/race_class) from today_df
    runner_meta = {
        (str(r["race_id"]), str(r["horse_id"])): r
        for _, r in today_df.iterrows()
    }

    ts_utc = utc_now_iso()
    race_cards: List[Dict[str, Any]] = []

    for race_id, grp in feat_today.groupby("race_id", sort=True):
        race_no = int(grp.iloc[0]["race_no"])
        if only_race_no is not None and race_no != only_race_no:
            continue

        course = str(grp.iloc[0]["racecourse"])
        surface = str(grp.iloc[0]["surface"])
        going_code = str(grp.iloc[0].get("going") or "G").upper()
        going_label = GOING_ZH.get(going_code, going_code)

        # Strict intraday bias computed ONLY from earlier races (< race_no) on SAME surface
        completed_earlier = today_df[
            (today_df["racecourse"] == course)
            & (today_df["surface"] == surface)
            & (today_df["race_no"] < race_no)
            & (today_df["finish_position"].notna())
        ].to_dict(orient="records")
        bias_state = compute_intraday_bias_state(
            completed_earlier,
            surface=surface,
            prior_strength=DEFAULT_PRIOR_STRENGTH,
            going_prior=going_code,
        )
        bias_state["going_effective"] = GOING_ZH.get(str(bias_state.get("going_effective") or going_code), going_label)

        # Fetch official HKJC Traditional Chinese names for display (馬名 / 騎師 / 練馬師)
        zh_names = fetch_hkjc_chinese_names(target_date, course, race_no)

        runners_in: List[Dict[str, Any]] = []
        for _, r in grp.iterrows():
            hid = str(r["horse_id"])
            hno = int(r["horse_no"]) if pd.notna(r.get("horse_no")) else 0
            rm = runner_meta.get((str(race_id), hid), {})
            zh = zh_names.get(hid) or zh_names.get(f"no:{hno}") or {}
            win_odds_val = float(r["win_odds"]) if pd.notna(r.get("win_odds")) else 0.0
            hist_odds = odds_history_map.get(str(race_id), {}).get(hid) or ([win_odds_val] if win_odds_val > 0 else [])
            runners_in.append(
                {
                    "horse_id": hid,
                    "horse_no": hno,
                    "horse_name": zh.get("horse_name") or str(r.get("horse_name") or hid),
                    "jockey_name": zh.get("jockey_name") or str(rm.get("jockey_name") or r.get("jockey_id") or ""),
                    "trainer_name": zh.get("trainer_name") or str(rm.get("trainer_name") or r.get("trainer_id") or ""),
                    "draw": int(r["draw"]) if pd.notna(r.get("draw")) else 0,
                    "actual_weight": float(rm.get("actual_weight")) if pd.notna(rm.get("actual_weight")) else 0.0,
                    "prb_avg5": round(float(r["prb_avg5"]), 3),
                    "pace_role": str(r["pace_role"]),
                    "p_fund": round(float(r["p_fund"]), 4),
                    "p_market": round(float(r["p_market"]), 4),
                    "p_final": round(float(r["p_final"]), 4),
                    "win_odds": win_odds_val,
                    "odds_history": hist_odds,
                    "odds_momentum_total": round(float(r["odds_momentum_total"]), 4),
                    "p_place_model": float(r["p_place_model"]) if pd.notna(r.get("p_place_model")) else None,
                    "scratched_flag": int(r.get("scratched_flag") or 0),
                    "shap_top": r["shap_top"],
                }
            )

        adjusted = apply_intraday_bias_adjustments(runners_in, bias_state)
        win_probs = np.array([max(1e-6, float(x["p_final_adj"])) for x in adjusted], dtype=float)
        harville_place = harville_place_probabilities(win_probs, top_k=3)

        final_runners: List[Dict[str, Any]] = []
        for idx_r, x in enumerate(adjusted):
            pm = x.get("p_place_model")
            p_place_final = (0.5 * float(pm) + 0.5 * float(harville_place[idx_r])) if pm is not None else float(harville_place[idx_r])
            final_runners.append(
                {
                    "horse_id": x["horse_id"],
                    "horse_no": x["horse_no"],
                    "horse_name": x["horse_name"],
                    "jockey_name": x["jockey_name"],
                    "trainer_name": x["trainer_name"],
                    "draw": x["draw"],
                    "actual_weight": x["actual_weight"],
                    "prb_avg5": x["prb_avg5"],
                    "pace_role": x["pace_role"],
                    "p_fund": x["p_fund"],
                    "p_market": x["p_market"],
                    "p_final": x["p_final_adj"],
                    "p_place": round(float(np.clip(p_place_final, 0.0, 1.0)), 4),
                    "win_odds": x["win_odds"],
                    "odds_history": x["odds_history"],
                    "odds_momentum_total": x["odds_momentum_total"],
                    "ev_win": x["ev_win"] if x["ev_win"] is not None else 0.0,
                    "kelly_fraction": x["kelly_fraction"],
                    "scratched_flag": x["scratched_flag"],
                    "shap_top": x["shap_top"],
                }
            )

        # Sort by calibrated win probability descending
        final_runners.sort(key=lambda item: item["p_final"], reverse=True)
        station_code = "ST" if course == "ST" else "KP"
        weather = weather_by_station.get(station_code, {"temp_c": 22.0, "humidity_pct": 65.0, "rainfall_mm": 0.0})
        first_meta = runner_meta.get((str(race_id), final_runners[0]["horse_id"]), {}) if final_runners else {}

        raw_rail = grp.iloc[0].get("rail_config")
        rail_val = str(raw_rail) if pd.notna(raw_rail) and str(raw_rail).strip() else None

        race_cards.append(
            {
                "race_id": str(race_id),
                "race_date": target_date,
                "race_no": race_no,
                "racecourse": course,
                "distance": int(grp.iloc[0]["distance"]),
                "surface": surface,
                "rail_config": rail_val,
                "race_class": str(first_meta.get("race_class") or ""),
                "going": going_label,
                "projected_tempo": str(grp.iloc[0]["projected_tempo"]),
                "weather": weather,
                "updated_at_utc": ts_utc,
                "bias": bias_state,
                "runners": final_runners,
            }
        )

    payload = {
        "race_date": target_date,
        "updated_at_utc": ts_utc,
        "model_version": meta.get("model_version", "champion"),
        "races": race_cards,
    }
    def _sanitize_for_json(obj: Any) -> Any:
        if isinstance(obj, dict):
            return {k: _sanitize_for_json(v) for k, v in obj.items()}
        if isinstance(obj, list):
            return [_sanitize_for_json(v) for v in obj]
        if isinstance(obj, float) and (np.isnan(obj) or np.isinf(obj)):
            return None
        return obj

    output_path.parent.mkdir(parents=True, exist_ok=True)
    serialized = json.dumps(_sanitize_for_json(payload), ensure_ascii=False, indent=2, allow_nan=False)
    # 1) Save latest alias for backward compatibility
    output_path.write_text(serialized, encoding="utf-8")
    # 2) Save per-date archive so running another date never wipes previous meetings
    dated_path = output_path.parent / f"predictions_{target_date}.json"
    dated_path.write_text(serialized, encoding="utf-8")
    # 3) Maintain meetings_index.json listing every available predicted date
    index_path = output_path.parent / "meetings_index.json"
    existing_dates: set[str] = set()
    if index_path.exists():
        try:
            old_idx = json.loads(index_path.read_text(encoding="utf-8"))
            existing_dates.update(str(d) for d in old_idx.get("dates", []))
        except Exception:
            pass
    for p in output_path.parent.glob("predictions_????-??-??.json"):
        existing_dates.add(p.stem.replace("predictions_", ""))
    existing_dates.add(target_date)
    index_path.write_text(
        json.dumps({"dates": sorted(existing_dates, reverse=True), "updated_at_utc": ts_utc}, indent=2),
        encoding="utf-8",
    )
    logger.info(
        "Exported %d predicted race(s) for %s to %s & %s",
        len(race_cards),
        target_date,
        output_path,
        dated_path,
    )
    return payload


def main() -> None:
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(name)s: %(message)s")
    parser = argparse.ArgumentParser(description="Generate live multi-race predictions JSON.")
    parser.add_argument("--date", default=date.today().isoformat(), help="ISO YYYY-MM-DD")
    parser.add_argument("--race-no", type=int, default=None, help="Optional single race number")
    parser.add_argument("--db-path", default=str(DEFAULT_DB_PATH))
    parser.add_argument("--models-dir", default=str(MODELS_DIR))
    parser.add_argument("--output", default=str(LIVE_DIR / "predictions_live.json"))
    args = parser.parse_args()
    predict_meeting(
        target_date=args.date,
        db_path=args.db_path,
        models_dir=Path(args.models_dir),
        output_path=Path(args.output),
        only_race_no=args.race_no,
    )


if __name__ == "__main__":
    main()

export interface ShapDriver {
  feature: string;
  label: string;
  impact: number;
  direction: "pos" | "neg";
}

export interface RunnerPrediction {
  horse_id: string;
  horse_no: number;
  horse_name: string;
  jockey_name: string;
  trainer_name: string;
  draw: number;
  actual_weight: number;
  prb_avg5: number;
  pace_role: "Front-runner" | "Stalker" | "Closer";
  p_fund: number;
  p_market: number;
  p_final: number;
  p_place: number;
  win_odds: number;
  odds_history: number[];
  odds_momentum_total: number;
  ev_win: number;
  kelly_fraction: number;
  scratched_flag?: number;
  shap_top: ShapDriver[];
}

export interface TrackBiasState {
  surface: "Turf" | "AWT";
  completed_surface_races: number;
  prior_weight: number;
  speed_variant_z: number;
  rail_bias_z: number;
  pace_style_bias_z: number;
  going_effective: string;
}

export interface LiveRaceCard {
  race_id: string;
  race_date: string;
  race_no: number;
  racecourse: "ST" | "HV";
  distance: number;
  surface: "Turf" | "AWT";
  rail_config: string | null;
  race_class: string;
  going: string;
  projected_tempo: "Fast" | "Honest" | "Slow";
  weather: { temp_c: number; humidity_pct: number; rainfall_mm: number };
  updated_at_utc: string;
  bias: TrackBiasState;
  runners: RunnerPrediction[];
}

export interface LiveMeetingPayload {
  race_date: string;
  updated_at_utc: string;
  model_version: string;
  races: LiveRaceCard[];
}

export interface BacktestFold {
  season: string;
  n_runners: number;
  log_loss_market: number;
  log_loss_prerace: number;
  log_loss_intraday: number;
  ece_intraday: number;
  roi_flat_pct: number;
  roi_kelly_pct: number;
  max_drawdown_pct: number;
}

export interface BacktestReport {
  updated_at_utc: string;
  champion_version: string;
  takeout_pct: number;
  latest_gate: {
    model_version: string;
    promoted: boolean;
    reason: string;
    challenger_log_loss: number;
    champion_log_loss: number;
  };
  folds: BacktestFold[];
  calibration_bins: { bin_mid: number; pred_mean: number; obs_rate: number; count: number }[];
}

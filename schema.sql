-- ============================================================================
-- HKJC Quantitative Prediction Platform (v2.0)
-- Cloudflare D1 / SQLite 3 Compatible Schema
-- ============================================================================
-- Design Guarantees:
--   1. Strict Point-in-Time ordering via (race_date, race_no) composite keys
--      and indexes to prevent future data leakage.
--   2. Strict surface separation ('Turf' | 'AWT') for intraday bias & variants.
--   3. Idempotent upserts across offline batch & intraday live pipelines.
--   4. No non-existent public fields (e.g., stable groom names omitted;
--      stable effects modeled at trainer_id level).
--   5. 100% Free-Tier friendly indexing (compact row sizes, targeted indexes).
-- ============================================================================

PRAGMA foreign_keys = ON;

-- ----------------------------------------------------------------------------
-- 1. Core Entity Reference Tables (Stable IDs)
-- ----------------------------------------------------------------------------
CREATE TABLE IF NOT EXISTS horses (
    horse_id        TEXT PRIMARY KEY,               -- e.g. 'HK_2022_G123'
    horse_name      TEXT NOT NULL,
    country_origin  TEXT,
    color           TEXT,
    sex             TEXT,
    import_type     TEXT,
    updated_at_utc  TEXT NOT NULL DEFAULT (strftime('%Y-%m-%dT%H:%M:%SZ', 'now'))
);

CREATE TABLE IF NOT EXISTS jockeys (
    jockey_id       TEXT PRIMARY KEY,               -- e.g. 'ZUP' / HKJC code
    jockey_name     TEXT NOT NULL,
    allowance_lbs   INTEGER NOT NULL DEFAULT 0,
    updated_at_utc  TEXT NOT NULL DEFAULT (strftime('%Y-%m-%dT%H:%M:%SZ', 'now'))
);

CREATE TABLE IF NOT EXISTS trainers (
    trainer_id      TEXT PRIMARY KEY,               -- e.g. 'SJJ' / HKJC code
    trainer_name    TEXT NOT NULL,
    updated_at_utc  TEXT NOT NULL DEFAULT (strftime('%Y-%m-%dT%H:%M:%SZ', 'now'))
);

-- ----------------------------------------------------------------------------
-- 2. Race-Level Master Table
-- ----------------------------------------------------------------------------
CREATE TABLE IF NOT EXISTS races (
    race_id             TEXT PRIMARY KEY,           -- e.g. '2026-12-23_HV_R01'
    season              TEXT NOT NULL,              -- e.g. '2026/27'
    race_date           TEXT NOT NULL,              -- ISO 'YYYY-MM-DD' (HKT)
    race_no             INTEGER NOT NULL CHECK (race_no BETWEEN 1 AND 12),
    post_time_utc       TEXT,                       -- ISO-8601 UTC scheduled off time
    racecourse          TEXT NOT NULL CHECK (racecourse IN ('ST', 'HV')),
    distance            INTEGER NOT NULL CHECK (distance BETWEEN 800 AND 3200),
    surface             TEXT NOT NULL CHECK (surface IN ('Turf', 'AWT')),
    rail_config         TEXT,                       -- 'A','A+3','B','B+2','C','C+3' (NULL for AWT)
    race_class          TEXT NOT NULL,              -- e.g. 'Class 4', 'G1', 'Griffin'
    class_rank          INTEGER,                    -- Ordinal numeric rank for modeling
    going               TEXT,                       -- e.g. 'G', 'GF', 'GY', 'Y', 'S', 'H', 'FT', 'GD', 'WS'
    total_runners       INTEGER,                    -- Declared starters (excluding late scratchings at off)
    prize_money_hkd     INTEGER,
    race_time_sec       REAL,                       -- Winning time in seconds
    sectional_times_json TEXT,                      -- JSON array of race-level sectionals [t1, t2, ...]
    status              TEXT NOT NULL DEFAULT 'SCHEDULED'
                        CHECK (status IN ('SCHEDULED', 'LIVE', 'FINAL', 'ABANDONED')),
    updated_at_utc      TEXT NOT NULL DEFAULT (strftime('%Y-%m-%dT%H:%M:%SZ', 'now')),
    UNIQUE (race_date, racecourse, race_no)
);

CREATE INDEX IF NOT EXISTS idx_races_date_no
    ON races (race_date, race_no);
CREATE INDEX IF NOT EXISTS idx_races_surface_date
    ON races (racecourse, surface, race_date);
CREATE INDEX IF NOT EXISTS idx_races_season
    ON races (season, status);

-- ----------------------------------------------------------------------------
-- 3. Runner-Level Entries & Results
-- ----------------------------------------------------------------------------
CREATE TABLE IF NOT EXISTS runners (
    race_id                 TEXT NOT NULL,
    horse_id                TEXT NOT NULL,
    horse_no                INTEGER NOT NULL CHECK (horse_no BETWEEN 1 AND 16),
    horse_name              TEXT NOT NULL,
    jockey_id               TEXT,
    jockey_name             TEXT,
    trainer_id              TEXT,
    trainer_name            TEXT,
    draw                    INTEGER,                -- Barrier gate (1..14)
    actual_weight           REAL,                   -- Carried weight in lbs
    declared_horse_weight   REAL,                   -- Body weight in lbs
    rating                  INTEGER,                -- Official HKJC handicap rating
    gear                    TEXT,                   -- Raw gear string e.g. 'B/TT'
    scratched_flag          INTEGER NOT NULL DEFAULT 0 CHECK (scratched_flag IN (0, 1)),

    -- Post-race results (STRICTLY NULL pre-race; NEVER used in pre-race features for same race)
    finish_position         INTEGER,                -- 1..14; NULL if DNF/PU/SCR/UR/DISQ
    finish_status           TEXT,                   -- 'FIN','SCR','PU','DNF','UR','FE','DISQ','WV'
    lbw                     REAL,                   -- Lengths behind winner (0.0 for winner)
    lbw_raw                 TEXT,                   -- Raw string e.g. 'SH', 'NK', '1-1/4'
    running_position_json   TEXT,                   -- JSON array e.g. [4, 3, 2, 1]
    wide_trip_positions_json TEXT,                  -- JSON array e.g. ["2W", "3W", "3W"] if available
    sectional_times_json    TEXT,                   -- Runner individual sectional splits
    finish_time_sec         REAL,                   -- Runner finish time in seconds
    win_odds                REAL,                   -- Final official win odds (decimal)
    final_place_odds        REAL,                   -- Final official place odds (decimal)

    updated_at_utc          TEXT NOT NULL DEFAULT (strftime('%Y-%m-%dT%H:%M:%SZ', 'now')),
    PRIMARY KEY (race_id, horse_id),
    FOREIGN KEY (race_id) REFERENCES races (race_id) ON DELETE CASCADE
);

CREATE INDEX IF NOT EXISTS idx_runners_horse_race
    ON runners (horse_id, race_id);
CREATE INDEX IF NOT EXISTS idx_runners_jockey
    ON runners (jockey_id, race_id);
CREATE INDEX IF NOT EXISTS idx_runners_trainer
    ON runners (trainer_id, race_id);
CREATE INDEX IF NOT EXISTS idx_runners_scratched
    ON runners (race_id, scratched_flag);

-- ----------------------------------------------------------------------------
-- 4. Dividends (Pari-Mutuel Payouts per $10 HKD Unit)
-- ----------------------------------------------------------------------------
CREATE TABLE IF NOT EXISTS dividends (
    race_id             TEXT NOT NULL,
    pool_type           TEXT NOT NULL CHECK (pool_type IN (
                            'WIN', 'PLACE', 'QUINELLA', 'QUINELLA_PLACE',
                            'TIERCE', 'TRIO', 'FORECAST', 'FIRST_4', 'QUARTET'
                        )),
    combination         TEXT NOT NULL,              -- e.g. '5', '3-5', '5-3-8'
    dividend_hkd        REAL NOT NULL,              -- Payout per $10 unit
    updated_at_utc      TEXT NOT NULL DEFAULT (strftime('%Y-%m-%dT%H:%M:%SZ', 'now')),
    PRIMARY KEY (race_id, pool_type, combination),
    FOREIGN KEY (race_id) REFERENCES races (race_id) ON DELETE CASCADE
);

-- ----------------------------------------------------------------------------
-- 5. Racing Incident Reports (Raw + Optional Structured LLM Tags)
-- ----------------------------------------------------------------------------
CREATE TABLE IF NOT EXISTS incident_reports (
    race_id             TEXT NOT NULL,
    horse_id            TEXT NOT NULL,
    raw_report          TEXT NOT NULL,
    tags_json           TEXT,                       -- JSON e.g. {"slow_away":1,"checked":1,"wide_trip":1,"lame":0,"bled":0}
    tag_source          TEXT DEFAULT 'RULE',        -- 'RULE' | 'LLM' | 'MANUAL'
    updated_at_utc      TEXT NOT NULL DEFAULT (strftime('%Y-%m-%dT%H:%M:%SZ', 'now')),
    PRIMARY KEY (race_id, horse_id),
    FOREIGN KEY (race_id, horse_id) REFERENCES runners (race_id, horse_id) ON DELETE CASCADE
);

-- ----------------------------------------------------------------------------
-- 6. Hong Kong Observatory (HKO) Weather
-- ----------------------------------------------------------------------------
CREATE TABLE IF NOT EXISTS weather_observations (
    race_date           TEXT NOT NULL,              -- ISO 'YYYY-MM-DD'
    station_code        TEXT NOT NULL,              -- 'ST' (Sha Tin) | 'KP' (King's Park for HV)
    obs_time_utc        TEXT NOT NULL DEFAULT 'DAILY', -- 'DAILY' or ISO hour 'YYYY-MM-DDTHH:00:00Z'
    rainfall_mm         REAL,
    avg_temp_c          REAL,
    humidity_pct        REAL,
    wind_speed_kmh      REAL,
    wind_dir_deg        REAL,
    source              TEXT NOT NULL DEFAULT 'HKO',
    PRIMARY KEY (race_date, station_code, obs_time_utc)
);

-- ----------------------------------------------------------------------------
-- 7. Live Odds Time-Series Snapshots (T-180m, T-60m, T-15m, T-5m, T-1m, etc.)
-- ----------------------------------------------------------------------------
CREATE TABLE IF NOT EXISTS odds_snapshots (
    id                  INTEGER PRIMARY KEY AUTOINCREMENT,
    race_id             TEXT NOT NULL,
    horse_id            TEXT NOT NULL,
    timestamp_utc       TEXT NOT NULL,              -- ISO-8601 UTC capture time
    mins_to_post        REAL,                       -- Positive before off, 0/-1 at off
    win_odds            REAL,
    place_odds          REAL,
    implied_prob_raw    REAL,                       -- 1.0 / win_odds
    implied_prob_norm   REAL,                       -- Normalized to sum=1.0 across non-scratched field
    bucket_label        TEXT,                       -- Optional: 'T-180m','T-60m','T-15m','T-5m','T-1m','LIVE'
    FOREIGN KEY (race_id) REFERENCES races (race_id) ON DELETE CASCADE,
    UNIQUE (race_id, horse_id, timestamp_utc)
);

CREATE INDEX IF NOT EXISTS idx_odds_race_time
    ON odds_snapshots (race_id, timestamp_utc);
CREATE INDEX IF NOT EXISTS idx_odds_race_horse_mins
    ON odds_snapshots (race_id, horse_id, mins_to_post);

-- ----------------------------------------------------------------------------
-- 8. Real-Time Race-Day Change Events
-- ----------------------------------------------------------------------------
CREATE TABLE IF NOT EXISTS race_day_changes (
    id                  INTEGER PRIMARY KEY AUTOINCREMENT,
    race_id             TEXT NOT NULL,
    horse_id            TEXT,                       -- NULL for race-level going/rail change
    detected_at_utc     TEXT NOT NULL DEFAULT (strftime('%Y-%m-%dT%H:%M:%SZ', 'now')),
    change_type         TEXT NOT NULL CHECK (change_type IN (
                            'late_scratching', 'jockey_substitution',
                            'gear_change', 'going_change', 'rail_change', 'weight_change'
                        )),
    old_value           TEXT,
    new_value           TEXT,
    processed_flag      INTEGER NOT NULL DEFAULT 0 CHECK (processed_flag IN (0, 1)),
    FOREIGN KEY (race_id) REFERENCES races (race_id) ON DELETE CASCADE
);

CREATE INDEX IF NOT EXISTS idx_changes_race_unprocessed
    ON race_day_changes (race_id, processed_flag);

-- ----------------------------------------------------------------------------
-- 9. Intraday Dynamic Track Bias State (Strict Turf vs. AWT Separation)
-- ----------------------------------------------------------------------------
CREATE TABLE IF NOT EXISTS intraday_track_bias (
    race_date               TEXT NOT NULL,
    racecourse              TEXT NOT NULL CHECK (racecourse IN ('ST', 'HV')),
    surface                 TEXT NOT NULL CHECK (surface IN ('Turf', 'AWT')),
    after_race_no           INTEGER NOT NULL DEFAULT 0, -- 0 = pure prior; R = computed from completed races < R+1
    completed_surface_races INTEGER NOT NULL DEFAULT 0,
    prior_weight            REAL NOT NULL DEFAULT 1.0,  -- Bayesian shrinkage weight on historical prior
    speed_variant_z         REAL NOT NULL DEFAULT 0.0,  -- Shrunk observed vs. par time deviation (+ = fast)
    rail_bias_z             REAL NOT NULL DEFAULT 0.0,  -- Inner vs. outer lane PRB advantage (+ = inner)
    pace_style_bias_z       REAL NOT NULL DEFAULT 0.0,  -- Front-runner vs. closer PRB advantage (+ = front)
    going_effective         TEXT,
    computed_at_utc         TEXT NOT NULL DEFAULT (strftime('%Y-%m-%dT%H:%M:%SZ', 'now')),
    PRIMARY KEY (race_date, racecourse, surface, after_race_no)
);

-- ----------------------------------------------------------------------------
-- 10. Model Registry (Champion / Challenger Gate) & Backtest Metrics
-- ----------------------------------------------------------------------------
CREATE TABLE IF NOT EXISTS model_registry (
    model_version       TEXT PRIMARY KEY,           -- e.g. 'v2.0_20261221_0300'
    stage               TEXT NOT NULL CHECK (stage IN ('CHAMPION', 'CHALLENGER', 'ARCHIVED')),
    trained_at_utc      TEXT NOT NULL,
    train_start_date    TEXT NOT NULL,
    train_end_date      TEXT NOT NULL,
    holdout_start_date  TEXT NOT NULL,
    holdout_end_date    TEXT NOT NULL,
    time_decay_halflife REAL,
    lgb_weight          REAL,
    xgb_weight          REAL,
    log_loss_fund       REAL,
    log_loss_market     REAL,
    log_loss_combined   REAL,
    log_loss_intraday   REAL,
    brier_score         REAL,
    ece_score           REAL,
    roi_flat_pct        REAL,
    roi_kelly_pct       REAL,
    max_drawdown_pct    REAL,
    promoted_flag       INTEGER NOT NULL DEFAULT 0 CHECK (promoted_flag IN (0, 1)),
    artifact_path       TEXT,                       -- e.g. 'models/champion_model.txt'
    notes               TEXT
);

-- ----------------------------------------------------------------------------
-- 11. Live & Historical Model Predictions (with EV, Kelly & SHAP Top Drivers)
-- ----------------------------------------------------------------------------
CREATE TABLE IF NOT EXISTS predictions (
    race_id             TEXT NOT NULL,
    horse_id            TEXT NOT NULL,
    model_version       TEXT NOT NULL,
    prediction_mode     TEXT NOT NULL CHECK (prediction_mode IN ('PRE_RACE', 'INTRADAY_LIVE', 'BACKTEST')),
    predicted_at_utc    TEXT NOT NULL,
    p_fund              REAL NOT NULL,              -- Stage 1 pure historical Softmax probability
    p_market            REAL,                       -- Normalized market implied probability
    p_final             REAL NOT NULL,              -- Stage 2 Benter Conditional Logit calibrated prob
    p_place             REAL,                       -- Top-3 Harville / Plackett-Luce probability
    win_odds_used       REAL,
    odds_momentum_delta REAL,                       -- Steamer (+) / Drifter (-) implied prob delta
    ev_win              REAL,                       -- p_final * win_odds_used - 1
    kelly_fraction      REAL,                       -- Recommended fractional Kelly stake (capped)
    pace_role           TEXT,                       -- 'Front-runner' | 'Stalker' | 'Closer'
    projected_tempo     TEXT,                       -- 'Fast' | 'Honest' | 'Slow'
    shap_top_json       TEXT,                       -- Top 5 positive / negative SHAP drivers
    PRIMARY KEY (race_id, horse_id, model_version, prediction_mode),
    FOREIGN KEY (race_id) REFERENCES races (race_id) ON DELETE CASCADE
);

CREATE INDEX IF NOT EXISTS idx_predictions_race_mode
    ON predictions (race_id, prediction_mode);

-- ----------------------------------------------------------------------------
-- 12. Pipeline Checkpoints / Audit Log (Idempotent Resume & Schema Drift)
-- ----------------------------------------------------------------------------
CREATE TABLE IF NOT EXISTS ingestion_checkpoints (
    pipeline_name       TEXT NOT NULL,              -- e.g. 'fetch_hkjc_history'
    checkpoint_key      TEXT NOT NULL,              -- e.g. '2025-09-07_ST'
    status              TEXT NOT NULL CHECK (status IN ('OK', 'EMPTY', 'FAILED', 'SCHEMA_WARN')),
    records_written     INTEGER NOT NULL DEFAULT 0,
    error_message       TEXT,
    updated_at_utc      TEXT NOT NULL DEFAULT (strftime('%Y-%m-%dT%H:%M:%SZ', 'now')),
    PRIMARY KEY (pipeline_name, checkpoint_key)
);

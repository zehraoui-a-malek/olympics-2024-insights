# Prediction Data Contract — Paris 2024 Medal Prediction

## Dataset

- File: `data/processed/prediction_base.parquet` (gitignored cache; rebuilt by `python src/data_pipeline.py`)
- Granularity: one row per `(athlete_code, sport, event)`
- Size: 13,568 rows × 14 columns
- Unique key: `["athlete_code", "sport", "event"]` (0 duplicates)
- Join/event note: raw `event` labels collide across sports (288 labels vs 329 unique `(sport, event)` pairs), so the model uses a combined `sport_event` feature.

## Targets

- Binary target: `medaled` (`0` / `1`)
  - Positive: 2,315 rows (17.06%)
  - Negative: 11,253 rows (82.94%)
- Medal color target: `medal_type` (non-null only when `medaled == 1`)
  - Gold Medal: 752
  - Silver Medal: 756
  - Bronze Medal: 807

## Allowed pre-event features

Raw source columns:

- `athlete_gender`
- `birth_date` → derived `age` at `2024-07-26`
- `height` (with missing indicator; weight excluded)
- `country_code`
- `sport`
- `event`
- `event_gender`
- `is_team_event`

Derived pre-event features:

- `age`: `(2024-07-26 - birth_date) / 365.25`
- `height_missing`: binary indicator of missing height
- `sport_event`: combined `sport + " | " + event`
- Pre-event delegation aggregates computed from roster/participation columns only (no medals/results):
  - `delegation_n_athletes`
  - `delegation_n_sports`
  - `delegation_n_events`
  - `delegation_team_event_share`
  - `delegation_female_share`

## Excluded from model features (leakage controls)

- Targets: `medaled`, `medal_type`
- Identifiers/grouping keys: `athlete_code`, `athlete_name`
- Post-event result/medal fields: `result`, `result_type`, `result_WLT`, `rank`, `score`, `time`, `start_order`, `stage`, `stage_code`, `event_stage`, `phase`, `status`, `medal_code`, `medal_date`, `is_medallist`
- Medal aggregates: `Gold Medal`, `Silver Medal`, `Bronze Medal`, `Total`, `medals_total`, or any target-derived country/event statistics
- `weight`: 97.67% missing (13,252 / 13,568) and observed only for Rugby Sevens (316 rows), so it is not a usable general feature

Automated guards live in `src/prediction_features.py`:

- `assert_no_leakage(feature_columns)`
- `assert_feature_contract(feature_columns)`
- `validate_prediction_base(df)`

## Missing-value policy

- `weight`: dropped from the feature set.
- `height`: kept; imputed with the training median by `sport + athlete_gender` group (global median fallback), plus `height_missing` indicator.
- `birth_date` / `athlete_gender`: 14 rows (0.10%) missing; dropped from training.
- Imputers/scalers/encoders are fit inside the sklearn pipeline on training data only and reused at inference.

## Modeling decisions

- Binary model: medal probability (`medaled`).
- Color model: two-stage — binary medal model + 3-class color model trained on the 2,315 medaled rows; combined probability `P(medal) × P(color | medal)`.
- Split/validation: 80/20 grouped by `athlete_code` (`RANDOM_SEED = 42`); 5-fold `StratifiedGroupKFold` grouped by athlete on the training split; additional event-grouped sensitivity check because athletes share sport-event outcomes.
- Pre-event delegation aggregates included.
- Prediction feature module: `src/prediction_features.py`, separate from Person B's clustering `src/features.py`.

## Known data limitations

- 10,944 unique athletes across 13,568 rows; 2,084 athletes appear in more than one row (max 7) and 31 in multiple sports — grouped splits are required.
- 6,369 team-event rows (46.9%): team medals are repeated across roster athletes.
- Height missingness is mostly determined by sport (present in 15/45 sports), and height missingness is similar for medaled vs non-medaled rows (60.9% vs 59.8%).
- `athlete_name` missing for 11 rows; `athlete_gender`/`birth_date` missing for 14 rows.
- Dataset covers Paris 2024 only; no historical Olympic seasons are available, so generalization to other Games is not validated.
- Model outputs are statistical associations, not causal effects or team-selection recommendations.

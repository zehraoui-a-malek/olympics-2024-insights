# Prediction Model Evaluation Summary

Generated: 2026-12-26T20:59:53Z

## Setup

- Rows modelled: 13,554 (dropped incomplete: 14)
- Binary target: `medaled` (positive rate 0.1708)
- Athlete-grouped holdout: 10,844 train / 2,710 test athletes-grouped rows
- Tuning: 5-fold StratifiedGroupKFold by `athlete_code`
- Final binary threshold (tuned on OOF F1): **0.6850**

## Binary medal model — baseline vs final

| Model | Threshold | ROC-AUC | PR-AUC | Precision | Recall | F1 | Balanced Acc |
|---|---:|---:|---:|---:|---:|---:|---:|
| Dummy (prior) | 0.500 | 0.5000 | 0.1708 | 0.0000 | 0.0000 | 0.0000 | 0.5000 |
| LogisticRegression | 0.500 | 0.7348 | 0.3404 | 0.2943 | 0.7063 | 0.4155 | 0.6787 |
| XGBoost (test @ 0.5) | 0.500 | 0.8336 | 0.6511 | 0.4334 | 0.7235 | 0.5421 | 0.7643 |
| XGBoost (test @ 0.685) | 0.685 | 0.8336 | 0.6511 | 0.6771 | 0.5616 | 0.6139 | 0.7532 |

Confusion matrix (XGBoost @ tuned threshold; [[TN, FP], [FN, TP]]):
`[[2123, 124], [203, 260]]`

## Medal color model (two-stage, second stage on medaled rows)

| Model | Accuracy (test) | Macro-F1 (test) | CV Macro-F1 (train) |
|---|---:|---:|---:|
| Dummy (prior) | 0.3823 | 0.1844 | — |
| LogisticRegression | 0.3866 | 0.3861 | 0.4053 |
| XGBoost | 0.5875 | 0.5848 | 0.6009 |

Selected color model: **xgboost** (highest grouped CV macro-F1).
Test per-class metrics (xgboost):

| Class | Precision | Recall | F1 | Support |
|---|---:|---:|---:|---:|
| Gold Medal | 0.6028 | 0.5903 | 0.5965 | 144 |
| Silver Medal | 0.5203 | 0.5423 | 0.5310 | 142 |
| Bronze Medal | 0.6322 | 0.6215 | 0.6268 | 177 |

## Event-grouped sensitivity check

- 5-fold StratifiedGroupKFold by `sport_event` (unseen events): mean PR-AUC **0.3921**, mean ROC-AUC **0.7131**
- OOF @0.5: PR-AUC 0.3831, ROC-AUC 0.7125

## SHAP explainability (global)

- Explainer: `TreeExplainer` on 1,000 test rows; base value 0.0926; 591 transformed features.
- Full table: `models/shap_global_importance.csv`; plot: `docs/shap_global_importance.png`.

Top transformed features by mean absolute SHAP value:

| Rank | Feature | Group | Mean abs SHAP |
|---:|---|---|---:|
| 1 | Delegation events | delegation_n_events | 0.4139 |
| 2 | Team event | is_team_event | 0.2566 |
| 3 | Age (years) | age | 0.1700 |
| 4 | Delegation female share | delegation_female_share | 0.1545 |
| 5 | Delegation athletes | delegation_n_athletes | 0.1504 |
| 6 | Sport = Athletics | sport | 0.1153 |
| 7 | Delegation team-event share | delegation_team_event_share | 0.1151 |
| 8 | Delegation sports | delegation_n_sports | 0.0968 |
| 9 | Sport = Swimming | sport | 0.0941 |
| 10 | Height (cm) | height | 0.0610 |
| 11 | Country/NOC = EGY | country_code | 0.0413 |
| 12 | Sport = Wrestling | sport | 0.0381 |
| 13 | Event gender = M | event_gender | 0.0379 |
| 14 | Height missing | height_missing | 0.0302 |
| 15 | Country/NOC = POL | country_code | 0.0270 |
| 16 | Sport = Tennis | sport | 0.0258 |
| 17 | Sport = Boxing | sport | 0.0244 |
| 18 | Country/NOC = GBR | country_code | 0.0239 |
| 19 | Sport = Equestrian | sport | 0.0219 |
| 20 | Country/NOC = CAN | country_code | 0.0205 |

Top grouped raw features (sum of mean abs SHAP across encoded columns):

| Rank | Feature group | Grouped mean abs SHAP | Encoded columns |
|---:|---|---:|---:|
| 1 | Sport | 0.6073 | 45 |
| 2 | Sport + event | 0.4485 | 329 |
| 3 | Delegation events | 0.4139 | 1 |
| 4 | Country/NOC | 0.3991 | 202 |
| 5 | Team event | 0.2566 | 1 |
| 6 | Age (years) | 0.1700 | 1 |
| 7 | Delegation female share | 0.1545 | 1 |
| 8 | Delegation athletes | 0.1504 | 1 |
| 9 | Delegation team-event share | 0.1151 | 1 |
| 10 | Delegation sports | 0.0968 | 1 |

## Why this model

- XGBoost was selected by highest mean grouped-CV PR-AUC on the training split; PR-AUC is the primary metric because only ~17% of athlete-event rows medal.
- The decision threshold is tuned on out-of-fold predictions to maximize F1, rather than using an uncalibrated default of 0.5.
- The color model is a separate 3-class stage trained only on medaled rows, so it does not distort the binary medal probability.
- Features use pre-event athlete/event/delegation data only; all post-event result/medal fields are excluded by contract and assertions.

## Known limitations

- Paris 2024 only; no historical seasons, so cross-Games generalization is untested.
- Height is missing for 60.0% of rows and mostly available for certain sports; weight was dropped (97.7% missing, only Rugby Sevens).
- Team medals are repeated across roster athletes.
- Random forest/boosting associations are not causal and must not be used for real team-selection decisions.

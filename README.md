# Olympic 2024 Analytics & ML Deployment

End-to-end analytics and machine learning web application built on the **Paris 2024 Olympic Summer Games** dataset ([Kaggle](https://www.kaggle.com/datasets/piterfm/paris-2024-olympic-summer-games)), combining an interactive Gradio dashboard with two tracked, explainable ML models and MLOps via Weights & Biases.

## Problem Statement

The Paris 2024 dataset contains athlete, results, medal, country, and schedule data for the Olympic Games. This project explores two complementary questions on that data:

1. **Prediction** — Given an athlete or team's pre-event profile (historical performance, country stats, event type), can we predict whether they will medal, and which color? *(Only features known before the event are used — results-based features that would leak post-event information are explicitly excluded.)*
2. **Clustering** — Can countries or sports be grouped by medal profile and physical/performance attributes to reveal structurally similar competitive groups?

Both questions are served through a single Gradio application with shared, dynamic filters (Country/NOC, Sport, Medal Type) across all tabs.

## Features

- **Overview & KPIs** — total athletes, countries, sports, medals, events; medal distribution and top-10 standings.
- **Prediction** — interactive inference UI for the medal prediction model, with SHAP-based explanations and confidence scores.
- **Geography & Continental Analysis** — choropleth/map of medals by country, medal hierarchy breakdowns.
- **Clustering** — clusters countries by sport mix (n_athletes, sport_entropy, number_events, specialities of countries, pct_female, avg_age...).
- **Athlete Profiles** — searchable athlete cards (name, NOC, height, weight, coach, disciplines).
- **Schedule & Venues** — event timelines and a venue map of Paris.
- **MLOps** — all training runs, sweeps, and model artifacts tracked in Weights & Biases, with live inference logging from the deployed app.

## Architecture

```
Kaggle CSVs → data pipeline (clean/join/cache as parquet)
     ├── Prediction data slice → prediction model (+ SHAP) → W&B
     └── Clustering data slice → clustering model → W&B
                     ↓
            Gradio app (app.py)
                     ↓
         Hugging Face Spaces (deployed)
         + live inference logging to W&B
```

## Tech Stack

| Layer               | Tools                                      |
| ------------------- | ------------------------------------------ |
| Data                | pandas, pyarrow (parquet)                  |
| Visualization       | Plotly                                     |
| ML                  | scikit-learn (+ XGBoost/LightGBM optional) |
| Explainability      | SHAP                                       |
| Experiment tracking | Weights & Biases                           |
| App                 | Gradio (Blocks)                            |
| Deployment          | Hugging Face Spaces                        |
| Testing / CI        | pytest, GitHub Actions                     |

## Repository Structure

```
olympics-2024-insights/
├── README.md
├── requirements.txt
├── .github/workflows/ci.yml
├── data/
│   ├── raw/              # gitignored — populated via download script
│   ├── processed/        # cached parquet
│   └── download_data.py
├── src/
│   ├── data_pipeline.py
│   ├── features.py
│   ├── train_prediction.py
│   ├── train_clustering.py
│   ├── predict.py
│   ├── viz.py
│   └── config.py
├── models/                # saved artifacts / pulled from W&B registry
├── app.py
├── tests/
│   ├── test_pipeline.py
│   └── test_predict.py
├── notebooks/
│   └── 01_eda.ipynb
└── demo/                  # screen recording, screenshots
```

## Getting Started

### Prerequisites

- Python 3.10+
- A [Weights &amp; Biases](https://wandb.ai) account (free tier is sufficient)
- Kaggle API credentials (for dataset download)

### Setup

```bash
git clone https://github.com/<org>/olympics-2024-insights.git
cd olympics-2024-insights
python -m venv .venv
source .venv/bin/activate   # Windows: .venv\Scripts\activate
pip install -r requirements.txt
```

### Download the data

```bash
python data/download_data.py
```

### Run the pipeline and train models

```bash
python src/data_pipeline.py
python src/train_prediction.py
python src/train_clustering.py
```

### Launch the app locally

```bash
python app.py
```

## Testing

```bash
pytest tests/
```

## Roadmap

- [ ] Data pipeline: clean + join core tables, cache as parquet
- [ ] Prediction model: baseline → tuned → SHAP explainability
- [ ] Clustering model: baseline → refined → cluster profiling
- [ ] Gradio app: shell + shared filters + all tabs
- [ ] W&B: experiment tracking, model registry, live inference logging
- [ ] Tests + CI
- [ ] Deploy to Hugging Face Spaces
- [ ] Demo video + final README polish

## Team

| Member              | Focus                                                                    |
| ------------------- | ------------------------------------------------------------------------ |
| [Name A]            | Prediction model, Overview & Prediction tabs, W&B experiment tracking    |
| Beloued Bouabdellah | Clustering model, Geography/Profile/Schedule tabs, W&B inference logging |

## Acknowledgments

- Dataset: [Paris 2024 Olympic Summer Games](https://www.kaggle.com/datasets/piterfm/paris-2024-olympic-summer-games) (Kaggle, piterfm)

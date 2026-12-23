"""
Shared configuration constants .
Import from here instead of hardcoding paths, seeds, or column names
in data_pipeline.py / features.py / train_prediction.py / predict.py.
"""

from pathlib import Path

# --- Paths ---
PROJECT_ROOT = Path(__file__).resolve().parent.parent

RAW_DATA_DIR = PROJECT_ROOT / "data" / "raw"
PROCESSED_DATA_DIR = PROJECT_ROOT / "data" / "processed"
MODELS_DIR = PROJECT_ROOT / "models"

RAW_ATHLETES_PATH = RAW_DATA_DIR / "athletes.csv"
RAW_MEDALS_PATH = RAW_DATA_DIR / "medals.csv"
RAW_TEAMS_PATH = RAW_DATA_DIR / "teams.csv"

RAW_RESULTS_DIR = RAW_DATA_DIR / "results"

PROCESSED_PREDICTION_PATH = PROCESSED_DATA_DIR / "prediction_base.parquet"

# --- Data contract: only the columns each pipeline step actually needs ---
ATHLETE_COLUMNS = [
    "code",
    "name",
    "gender",
    "country_code",
    "country",
    "height",
    "weight",
    "birth_date",
]
TEAM_COLUMNS = ["code", "athletes_codes"]
RESULT_COLUMNS = [
    "event_name",
    "gender",
    "participant_type",
    "participant_code",
    "participant_name",
    "participant_country_code",
    "participant_country",
]
MEDAL_COLUMNS = ["medal_type", "discipline", "event", "code"]

# One row per athlete, sport and event after team rows are expanded.
PREDICTION_JOIN_KEYS = ["athlete_code", "sport", "event"]
PREDICTION_COLUMNS = [
    "athlete_code",
    "athlete_name",
    "athlete_gender",
    "birth_date",
    "height",
    "weight",
    "country_code",
    "country",
    "sport",
    "event",
    "event_gender",
    "is_team_event",
    "medaled",
    "medal_type",
]

MODEL_PATH = MODELS_DIR / "prediction_model.pkl"
MODEL_COLUMNS_PATH = MODELS_DIR / "prediction_columns.pkl"

# --- Reproducibility ---
RANDOM_SEED = 42

# --- Train/test split ---
TEST_SIZE = 0.2

TARGET_COLUMN = "medaled"

DEFAULT_MODEL_PARAMS = {
    "n_estimators": 200,
    "max_depth": None,
    "class_weight": "balanced",
    "random_state": RANDOM_SEED,
}

WANDB_PROJECT = "olympics-prediction"
WANDB_ENTITY = None  # set to your W&B team/username if using a shared entity

# --- Inference defaults ---
PREDICTION_THRESHOLD = 0.5
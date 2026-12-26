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
COLOR_MODEL_PATH = MODELS_DIR / "medal_color_model.pkl"
PREDICTION_CONFIG_PATH = MODELS_DIR / "prediction_config.json"
PREDICTION_DELEGATION_PATH = MODELS_DIR / "delegation_profile.csv"
PREDICTION_METRICS_PATH = MODELS_DIR / "prediction_metrics.json"
PREDICTION_EVALUATION_PATH = PROJECT_ROOT / "docs" / "prediction_evaluation.md"

# --- SHAP explainability artifacts ---
SHAP_GLOBAL_IMPORTANCE_PATH = MODELS_DIR / "shap_global_importance.csv"
SHAP_GLOBAL_PLOT_PATH = PROJECT_ROOT / "docs" / "shap_global_importance.png"
SHAP_MAX_SAMPLES = 1000
SHAP_TOP_N = 20

# --- Reproducibility ---
RANDOM_SEED = 42

# --- Train/test split ---
TEST_SIZE = 0.2

TARGET_COLUMN = "medaled"
COLOR_TARGET_COLUMN = "medal_type"
COLOR_CLASSES = ["Gold Medal", "Silver Medal", "Bronze Medal"]

DEFAULT_MODEL_PARAMS = {
    "n_estimators": 200,
    "max_depth": None,
    "class_weight": "balanced",
    "random_state": RANDOM_SEED,
}

WANDB_PROJECT = "olympics-prediction"
WANDB_ENTITY = None  # set to your W&B team/username if using a shared entity

# --- Prediction W&B tracking / registry (separate from clustering) ---
WANDB_PROJECT_PREDICTION = WANDB_PROJECT
WANDB_PREDICTION_MODEL_NAME = "medal-prediction"
WANDB_PREDICTION_COLOR_MODEL_NAME = "medal-color-model"
WANDB_PREDICTION_REGISTRY_TARGET = "wandb-registry-model/medal-prediction"
WANDB_PREDICTION_DATASET_NAME = "prediction-base"

# --- Prediction data contract (pre-event features only) ---
# These are the only source columns needed to build model features.
PREDICTION_INPUT_COLUMNS = [
    "athlete_gender",
    "birth_date",
    "height",
    "country_code",
    "sport",
    "event",
    "event_gender",
    "is_team_event",
]

# Rows without these fields are dropped from training (<0.1% of rows).
PREDICTION_REQUIRED_COMPLETE_COLUMNS = ["birth_date", "athlete_gender"]
PREDICTION_OPENING_DAY = "2024-07-26"

# Weight is excluded: 97.67% missing and only observed for Rugby Sevens.
PREDICTION_EXCLUDED_FEATURES = ["weight"]

PREDICTION_BASE_NUMERIC_FEATURES = [
    "age",
    "height",
    "height_missing",
    "is_team_event",
]
PREDICTION_DELEGATION_FEATURES = [
    "delegation_n_athletes",
    "delegation_n_sports",
    "delegation_n_events",
    "delegation_team_event_share",
    "delegation_female_share",
]
PREDICTION_NUMERIC_FEATURES = (
    PREDICTION_BASE_NUMERIC_FEATURES + PREDICTION_DELEGATION_FEATURES
)
PREDICTION_CATEGORICAL_FEATURES = [
    "athlete_gender",
    "country_code",
    "sport",
    "sport_event",
    "event_gender",
]
PREDICTION_FEATURES = PREDICTION_NUMERIC_FEATURES + PREDICTION_CATEGORICAL_FEATURES
PREDICTION_HEIGHT_GROUP_COLUMNS = ["sport", "athlete_gender"]
PREDICTION_GROUP_COLUMN = "athlete_code"

# Must never appear in model features: targets, IDs, and post-event fields.
PREDICTION_FORBIDDEN_FEATURE_COLUMNS = [
    "medaled",
    "medal_type",
    "medal_code",
    "medal_date",
    "is_medallist",
    "athlete_code",
    "athlete_name",
    "result",
    "result_type",
    "result_WLT",
    "rank",
    "score",
    "time",
    "start_order",
    "stage",
    "stage_code",
    "event_stage",
    "phase",
    "status",
    "Gold Medal",
    "Silver Medal",
    "Bronze Medal",
    "Total",
    "medals_total",
]

# --- Inference defaults ---
PREDICTION_THRESHOLD = 0.5


# =====================================================================
# Clustering: country sport-profile model
# =====================================================================

# --- Raw / processed files ---
RAW_MEDALS_TOTAL_PATH = RAW_DATA_DIR / "medals_total.csv"
PROCESSED_COUNTRY_PATH = PROCESSED_DATA_DIR / "country_profile.csv"
PROCESSED_GLOBAL_SHARE_PATH = PROCESSED_DATA_DIR / "country_global_share.json"

# --- Data contract (columns the clustering pipeline reads) ---
CLUSTER_ATHLETE_COLUMNS = [
    "gender", "country_code", "birth_date", "disciplines", "events",
]
MEDAL_TOTAL_COLUMNS = ["country_code", "Gold Medal", "Total"]   # medals are for profiling only
OPENING_DAY = "2024-07-26"        # ages are computed on this date

# --- Sport families (every Paris 2024 discipline must appear exactly once) ---
SPORT_FAMILIES = {
    "athletics":       ["Athletics"],
    "aquatics":        ["Swimming", "Diving", "Artistic Swimming", "Marathon Swimming"],
    "team_ball":       ["Football", "Hockey", "Handball", "Rugby Sevens", "Volleyball",
                        "Basketball", "Water Polo", "Beach Volleyball", "3x3 Basketball"],
    "combat_strength": ["Judo", "Wrestling", "Boxing", "Taekwondo", "Fencing", "Weightlifting"],
    "gymnastics":      ["Artistic Gymnastics", "Rhythmic Gymnastics", "Trampoline Gymnastics"],
    "cycling":         ["Cycling Track", "Cycling Road", "Cycling Mountain Bike",
                        "Cycling BMX Racing", "Cycling BMX Freestyle"],
    "water_boat":      ["Rowing", "Canoe Sprint", "Canoe Slalom", "Sailing"],
    "racket":          ["Tennis", "Table Tennis", "Badminton"],
    "precision_other": ["Shooting", "Archery", "Golf", "Equestrian", "Triathlon", "Modern Pentathlon"],
    "urban_action":    ["Skateboarding", "Sport Climbing", "Breaking", "Surfing"],
}
FAMILY_NAMES = sorted(SPORT_FAMILIES)
SHARE_COLS = [f"share_{f}" for f in FAMILY_NAMES]
SHARE_SMOOTHING_ALPHA = 5         # "pseudo-athletes" with the world's sport mix

# --- Feature sets compared during model selection ---
COUNT_COLS = ["n_athletes", "n_sports", "n_events"]        # get log1p; share_* get sqrt
FEATURE_SETS = {
    "base":         ["n_athletes", "n_sports", "n_events", "sport_entropy", "pct_female", "avg_age"],
    "mix":          ["n_athletes", "n_sports", "sport_entropy", "pct_female", "avg_age"] + SHARE_COLS,
    "mix_lean":     ["n_athletes", "n_sports", "sport_entropy"] + SHARE_COLS,
    "mix_lean_e":   ["n_athletes", "n_sports", "mix_entropy"] + SHARE_COLS,
    "mix_lean_noe": ["n_athletes", "n_sports"] + SHARE_COLS,
}

# --- Final model (chosen after model selection) ---
FINAL_FEATURE_SET = "mix_lean_e"
FINAL_CLUSTER_CONFIG = {"algo": "kmeans", "k": 6, "init": "k-means++"}
CLUSTER_NAMES = {
    0: "Small Delegations",
    1: "Team-Ball Nations",
    2: "Precision & Racket Nations",
    3: "Combat Sports Nations",
    4: "Large All-Round Delegations",
    5: "Athletics Specialists",
}   # tied to this exact model: regenerate if the model is retrained

CLUSTER_MODEL_PATH = MODELS_DIR / "country_kmeans.joblib"
CLUSTER_NAMES_PATH = MODELS_DIR / "cluster_names.json"
CLUSTER_CONFIG_PATH = MODELS_DIR / "cluster_config.json"      # features, tau, global share
CLUSTER_PROFILE_PATH = MODELS_DIR / "cluster_profile.csv"
COUNTRY_CLUSTERS_PATH = MODELS_DIR / "country_clusters.csv"

# --- Clustering experiment tracking (W&B) ---
WANDB_PROJECT_CLUSTERING = WANDB_PROJECT  
WANDB_DATASET_NAME = "country-profile"
WANDB_CLUSTER_MODEL_NAME = "country-clustering"
WANDB_REGISTRY_TARGET = "wandb-registry-country-clustering/country-clustering"   
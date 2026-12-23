"""Data loading, cleaning and caching for the Paris 2024 dataset.

The prediction dataset is stored as one row per athlete / sport / event, with
only pre-event profile features (plus the medal target) so downstream models
do not accidentally train on post-event result columns.
"""

from __future__ import annotations

import ast
from pathlib import Path

import pandas as pd

import config


def _normalize_code(series: pd.Series) -> pd.Series:
    """Normalise athlete/team codes to trimmed strings (they are mixed int/str in raw CSVs)."""
    return series.astype("string").str.strip()


def _parse_code_list(value) -> list[str]:
    """Convert a raw `athletes_codes` cell (string or list) into a list of code strings."""
    if isinstance(value, (list, tuple, set)):
        values = list(value)
    elif value is None or (not isinstance(value, str) and pd.isna(value)):
        return []
    else:
        text = str(value).strip()
        if not text:
            return []
        parsed = ast.literal_eval(text)
        values = list(parsed) if isinstance(parsed, (list, tuple, set)) else [parsed]
    return [str(item).strip() for item in values if pd.notna(item) and str(item).strip()]


def _read_selected_columns(csv_path: Path, columns: list[str]) -> pd.DataFrame:
    """Read only the requested columns and fail clearly if any are missing."""
    df = pd.read_csv(csv_path, usecols=lambda col: col in columns)
    missing = [col for col in columns if col not in df.columns]
    if missing:
        raise ValueError(f"{csv_path} is missing required columns: {missing}")
    return df


def load_results() -> pd.DataFrame:
    """
    Reads every CSV in the results/ folder, tags each row with its sport
    (derived from the filename), and concatenates them into one lean table.
    """
    csv_paths = sorted(Path(config.RAW_RESULTS_DIR).glob("*.csv"))
    if not csv_paths:
        raise FileNotFoundError(f"No result CSV files found in {config.RAW_RESULTS_DIR}")

    frames = []
    for csv_path in csv_paths:
        df = _read_selected_columns(csv_path, config.RESULT_COLUMNS)
        df["sport"] = csv_path.stem
        frames.append(df)

    return pd.concat(frames, ignore_index=True)


def load_teams() -> pd.DataFrame:
    """Load teams and parse the `athletes_codes` string literal into a Python list."""
    teams = _read_selected_columns(config.RAW_TEAMS_PATH, config.TEAM_COLUMNS)
    teams["code"] = _normalize_code(teams["code"])
    teams["athletes_codes"] = teams["athletes_codes"].apply(_parse_code_list)
    return teams


def load_athletes() -> pd.DataFrame:
    """Load only athlete profile columns, with cleaned codes and numeric fields."""
    athletes = _read_selected_columns(config.RAW_ATHLETES_PATH, config.ATHLETE_COLUMNS)
    athletes = athletes.rename(
        columns={
            "code": "athlete_code",
            "name": "athlete_name",
            "gender": "athlete_gender",
        }
    )
    athletes["athlete_code"] = _normalize_code(athletes["athlete_code"])

    for column in ("height", "weight"):
        athletes[column] = pd.to_numeric(athletes[column], errors="coerce")
        # Zero is used as "missing" in the raw dataset.
        athletes[column] = athletes[column].where(athletes[column] > 0)

    athletes["birth_date"] = pd.to_datetime(athletes["birth_date"], errors="coerce")
    return athletes


def load_medals() -> pd.DataFrame:
    """Load only the medal columns needed to label athlete/event outcomes."""
    medals = _read_selected_columns(config.RAW_MEDALS_PATH, config.MEDAL_COLUMNS)
    medals = medals.rename(columns={"discipline": "sport"})
    medals["code"] = _normalize_code(medals["code"])
    return medals[["medal_type", "sport", "event", "code"]]


def expand_to_athlete_level(
    df: pd.DataFrame,
    code_col: str,
    athletes: pd.DataFrame,
    teams: pd.DataFrame,
) -> pd.DataFrame:
    """
    Resolve a participant code column into athlete-level rows.

    `code_col` holds either an athlete code or a team code. Team rows are
    expanded across their roster from `teams`, and every row gets a single
    consistent `athlete_code` column. Unknown individual codes are kept (their
    profile fields stay missing after the later athlete-profile merge).
    """
    if code_col not in df.columns:
        raise KeyError(f"Column {code_col!r} not found in dataframe")
    if "code" not in athletes.columns and "athlete_code" not in athletes.columns:
        raise KeyError("athletes must contain a 'code' or 'athlete_code' column")
    if not {"code", "athletes_codes"}.issubset(teams.columns):
        raise KeyError("teams must contain 'code' and 'athletes_codes' columns")

    roster = teams[["code", "athletes_codes"]].copy()
    roster["_team_code"] = _normalize_code(roster["code"])
    roster["athlete_code"] = roster["athletes_codes"].apply(_parse_code_list)
    roster = (
        roster[["_team_code", "athlete_code"]]
        .explode("athlete_code")
        .dropna(subset=["athlete_code"])
        .drop_duplicates()
    )

    team_codes = set(_normalize_code(teams["code"]).dropna())
    work = df.copy()
    work["_participant_code"] = _normalize_code(work[code_col])
    is_team = work["_participant_code"].isin(team_codes)

    individual_rows = work.loc[~is_team].copy()
    individual_rows["athlete_code"] = individual_rows["_participant_code"]

    team_rows = work.loc[is_team].merge(
        roster,
        left_on="_participant_code",
        right_on="_team_code",
        how="left",
    )
    team_rows = team_rows.drop(columns=["_team_code"], errors="ignore")

    expanded = pd.concat([individual_rows, team_rows], ignore_index=True)
    return expanded.drop(columns=["_participant_code"])


def build_prediction_data() -> pd.DataFrame:
    """Build the lean athlete/event prediction dataset from the raw CSV files."""
    athletes = load_athletes()
    teams = load_teams()

    results = load_results().rename(
        columns={"event_name": "event", "gender": "event_gender"}
    )
    # Multiple stage rows per participant/event are collapsed to one event entry.
    results = results.drop_duplicates(subset=["participant_code", "sport", "event"])

    medals = load_medals().drop_duplicates(subset=["code", "sport", "event"])

    results_expanded = expand_to_athlete_level(
        results, "participant_code", athletes, teams
    )
    results_expanded = results_expanded.drop_duplicates(
        subset=config.PREDICTION_JOIN_KEYS
    )

    medals_expanded = expand_to_athlete_level(medals, "code", athletes, teams)
    medals_expanded = medals_expanded[
        config.PREDICTION_JOIN_KEYS + ["medal_type"]
    ]
    duplicate_medals = medals_expanded.duplicated(
        subset=config.PREDICTION_JOIN_KEYS, keep=False
    )
    if duplicate_medals.any():
        raise ValueError(
            "Medal expansion produced duplicate athlete/sport/event rows:\n"
            f"{medals_expanded.loc[duplicate_medals].head().to_string()}"
        )

    df = results_expanded.merge(
        medals_expanded,
        on=config.PREDICTION_JOIN_KEYS,
        how="left",
        validate="many_to_one",
    )
    df["medaled"] = df["medal_type"].notna().astype(int)

    df = df.merge(
        athletes,
        on="athlete_code",
        how="left",
        validate="many_to_one",
    )

    # Fall back to result-side identity/country where the athlete profile is missing.
    df["athlete_name"] = df["athlete_name"].fillna(
        df["participant_name"].where(df["participant_type"].eq("Person"))
    )
    df["country_code"] = df["country_code"].fillna(df["participant_country_code"])
    df["country"] = df["country"].fillna(df["participant_country"])
    df["is_team_event"] = df["participant_type"].eq("Team").astype(int)

    df = df[config.PREDICTION_COLUMNS]
    df = df.sort_values(
        ["sport", "event", "athlete_code"], kind="stable"
    ).reset_index(drop=True)

    if df.duplicated(subset=config.PREDICTION_JOIN_KEYS).any():
        raise ValueError(
            "Prediction dataset is not unique on "
            f"{config.PREDICTION_JOIN_KEYS}"
        )
    if not df["medaled"].isin([0, 1]).all():
        raise ValueError("Target column 'medaled' must only contain 0/1")
    return df


def save_prediction_data(
    df: pd.DataFrame, path: Path | str | None = None
) -> Path:
    """Persist the prediction dataset as parquet and return the saved path."""
    target = Path(path) if path is not None else Path(config.PROCESSED_PREDICTION_PATH)
    target.parent.mkdir(parents=True, exist_ok=True)
    df.to_parquet(target, index=False)
    return target


def load_prediction_data(force_rebuild: bool = False) -> pd.DataFrame:
    """
    Return the processed prediction dataset from the parquet cache.

    If the cache does not exist (or `force_rebuild=True`), rebuild it from the
    raw Kaggle CSVs and save it to `config.PROCESSED_PREDICTION_PATH`.
    """
    cache_path = Path(config.PROCESSED_PREDICTION_PATH)
    if cache_path.exists() and not force_rebuild:
        return pd.read_parquet(cache_path)

    df = build_prediction_data()
    save_prediction_data(df, cache_path)
    return df


def main() -> None:
    """Rebuild the cache, then verify the parquet file reloads correctly."""
    df = load_prediction_data(force_rebuild=True)
    cache_path = Path(config.PROCESSED_PREDICTION_PATH)
    reloaded = pd.read_parquet(cache_path)

    if reloaded.shape != df.shape or list(reloaded.columns) != list(df.columns):
        raise RuntimeError("Reloaded parquet does not match the built dataset")

    print(f"Saved prediction dataset: {cache_path}")
    print(f"Shape: {reloaded.shape[0]} rows x {reloaded.shape[1]} columns")
    print(f"Columns: {', '.join(reloaded.columns)}")
    print("Target distribution (medaled):")
    print(reloaded["medaled"].value_counts().sort_index().to_string())
    print("Medal types:")
    print(reloaded["medal_type"].value_counts(dropna=False).to_string())
    print("Parquet reload check: OK")


if __name__ == "__main__":
    main()

import pandas as pd
from pathlib import Path
import config
import ast

def load_results() -> pd.DataFrame:
    """
    Reads every CSV in the results/ folder, tags each row with its sport
    (derived from the filename), and concatenates them into one table.
    """
    all_results = []
    for csv_path in Path(config.RAW_RESULTS_DIR).glob("*.csv"):
        sport_name = csv_path.stem  
        df = pd.read_csv(csv_path)
        df["sport"] = sport_name
        all_results.append(df)

    return pd.concat(all_results, ignore_index=True)


def load_teams() -> pd.DataFrame:
    teams = pd.read_csv(config.RAW_TEAMS_PATH)
    teams["athletes_codes"] = teams["athletes_codes"].apply(ast.literal_eval)
    return teams


def expand_to_athlete_level(df: pd.DataFrame, code_col: str, athletes: pd.DataFrame, teams: pd.DataFrame) -> pd.DataFrame:
    """
    Generic resolver: given any dataframe with a column that holds EITHER
    an athlete code or a team code, returns one row per athlete, with team
    rows expanded across their full roster.

    code_col: name of the column in `df` holding the athlete-or-team code
              (e.g. "participant_code" in results, "code" in medals).
    """
    is_individual = df[code_col].isin(athletes["code"])

    individual_rows = df[is_individual].merge(
        athletes, left_on=code_col, right_on="code", how="left", suffixes=("", "_athlete")
    )

    team_rows = df[~is_individual].merge(
        teams[["code", "athletes_codes"]],
        left_on=code_col, right_on="code", how="left", suffixes=("", "_team")
    )
    team_rows = team_rows.explode("athletes_codes")
    team_rows = team_rows.merge(
        athletes, left_on="athletes_codes", right_on="code", how="left", suffixes=("", "_athlete")
    )

    return pd.concat([individual_rows, team_rows], ignore_index=True)



def load_prediction_data() -> pd.DataFrame:
    athletes = pd.read_csv(config.RAW_ATHLETES_PATH)
    teams = load_teams()
    results = load_results()
    medals_raw = pd.read_csv(config.RAW_MEDALS_PATH)

    results_expanded = expand_to_athlete_level(results, "participant_code", athletes, teams)
    medals_expanded = expand_to_athlete_level(medals_raw, "code", athletes, teams)

    # merge medal outcome onto the athlete-level results, matched on athlete + event
    # NOTE: confirm the actual event-identifying column name once you see medals.csv —
    # it may be "event", "event_title", or something else, and must match on both sides.
    df = results_expanded.merge(
        medals_expanded[["athlete_id", "event", "medal_type"]],  # placeholder column names
        on=["athlete_id", "event"], how="left"
    )
    df["medaled"] = df["medal_type"].notna().astype(int)

    return df
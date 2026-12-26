"""Inference wrapper for the two-stage Paris 2024 medal predictor.

The service loads the trained binary medal model, the conditional medal-color
model, the tuned decision threshold, the saved delegation profile, and (on
demand) SHAP local explanations. It is intended to be reused by the Gradio
Prediction tab and tests so that inference logic lives in one place.

Example
-------
>>> service = get_prediction_service()
>>> payload = service.predict_medal(
...     {
...         "athlete_gender": "Male",
...         "age": 24,
...         "height": 185,
...         "country_code": "USA",
...         "sport": "Swimming",
...         "event": "Men's 100m Freestyle",
...         "event_gender": "M",
...         "is_team_event": 0,
...     }
... )
>>> payload["prediction"]["medal_probability"]
0.7...

Inputs use the pre-event contract only (`config.PREDICTION_INPUT_COLUMNS`),
except that `age` may be supplied instead of `birth_date`. Any extra fields
(such as target columns) are ignored and never used as features.
"""

from __future__ import annotations

import argparse
import json
from collections.abc import Mapping
from functools import lru_cache
from pathlib import Path
from typing import Any

import joblib
import numpy as np
import pandas as pd

import config
import explainability as ex
import prediction_features as pf


def _is_missing(value: Any) -> bool:
    if value is None:
        return True
    if isinstance(value, str):
        return not value.strip()
    try:
        result = pd.isna(value)
    except (TypeError, ValueError):
        return False
    return bool(result) if np.ndim(result) == 0 else False


def _require_text(data: Mapping[str, Any], field: str) -> str:
    value = data.get(field)
    if _is_missing(value):
        raise ValueError(f"Missing required input field: {field!r}")
    return str(value).strip()


def _parse_binary_flag(value: Any, field: str) -> int:
    if _is_missing(value):
        raise ValueError(f"Missing required input field: {field!r}")
    if isinstance(value, (bool, np.bool_)):
        return int(bool(value))
    if isinstance(value, (int, np.integer)):
        if int(value) in (0, 1):
            return int(value)
    if isinstance(value, (float, np.floating)):
        if np.isfinite(value) and float(value) in (0.0, 1.0):
            return int(value)
    if isinstance(value, str):
        normalized = value.strip().lower()
        if normalized in {"1", "true", "yes", "y", "team"}:
            return 1
        if normalized in {"0", "false", "no", "n", "individual"}:
            return 0
    raise ValueError(f"{field!r} must be 0/1 or boolean; got {value!r}")


def _safe_float(value: Any, field: str) -> float:
    try:
        number = float(value)
    except (TypeError, ValueError) as exc:
        raise ValueError(f"{field!r} must be numeric; got {value!r}") from exc
    if not np.isfinite(number):
        raise ValueError(f"{field!r} must be finite; got {value!r}")
    return number


class PredictionService:
    """Load saved prediction artifacts and serve single/batch predictions."""

    def __init__(
        self,
        model_path: Path = config.MODEL_PATH,
        color_model_path: Path = config.COLOR_MODEL_PATH,
        columns_path: Path = config.MODEL_COLUMNS_PATH,
        config_path: Path = config.PREDICTION_CONFIG_PATH,
        delegation_path: Path = config.PREDICTION_DELEGATION_PATH,
    ) -> None:
        for path in (model_path, color_model_path, columns_path, delegation_path):
            if not Path(path).exists():
                raise FileNotFoundError(
                    f"Required prediction artifact is missing: {path}. "
                    "Run `python src/train_prediction.py` first."
                )

        self.binary_model = joblib.load(model_path)
        self.color_model = joblib.load(color_model_path)
        self.feature_columns = list(joblib.load(columns_path))
        pf.assert_feature_contract(self.feature_columns)

        self.artifact_config: dict[str, Any] = {}
        if Path(config_path).exists():
            self.artifact_config = json.loads(
                Path(config_path).read_text(encoding="utf-8")
            )
        saved_features = self.artifact_config.get("feature_columns")
        if saved_features is not None and list(saved_features) != self.feature_columns:
            raise ValueError(
                "Saved prediction_config.json feature columns do not match "
                "prediction_columns.pkl / config.PREDICTION_FEATURES."
            )

        self.threshold = float(
            self.artifact_config.get("threshold", config.PREDICTION_THRESHOLD)
        )
        if not np.isfinite(self.threshold) or not (0.0 < self.threshold < 1.0):
            raise ValueError(f"Invalid prediction threshold: {self.threshold!r}")

        self.color_classes = list(config.COLOR_CLASSES)
        saved_colors = self.artifact_config.get("color_classes")
        if saved_colors is not None and list(saved_colors) != self.color_classes:
            raise ValueError(
                "Saved prediction_config.json color classes do not match "
                "config.COLOR_CLASSES."
            )

        self.delegation_profile = pd.read_csv(delegation_path)
        missing_profile = [
            column
            for column in ["country_code", *config.PREDICTION_DELEGATION_FEATURES]
            if column not in self.delegation_profile.columns
        ]
        if missing_profile:
            raise ValueError(
                f"Delegation profile is missing columns: {missing_profile}"
            )
        self.delegation_profile["country_code"] = (
            self.delegation_profile["country_code"].astype(str).str.strip()
        )
        self._profile_by_country = (
            self.delegation_profile.set_index("country_code").to_dict(orient="index")
        )

        preprocessor = self.binary_model.named_steps.get("preprocessor")
        if preprocessor is None:
            raise ValueError("Binary model pipeline is missing 'preprocessor' step")
        onehot = preprocessor.named_transformers_["cat"].named_steps["onehot"]
        self._category_values = {
            column: [str(value) for value in values]
            for column, values in zip(
                config.PREDICTION_CATEGORICAL_FEATURES, onehot.categories_
            )
        }
        self._athlete_genders = set(self._category_values["athlete_gender"])
        self._sports = set(self._category_values["sport"])
        self._event_genders = set(self._category_values["event_gender"])
        self._events_by_sport: dict[str, list[str]] = {}
        for key in self._category_values["sport_event"]:
            sport, event = key.split(" | ", 1)
            self._events_by_sport.setdefault(sport, []).append(event)

        # Validate model class layouts once at load time.
        self._binary_positive_index = self._class_index(
            self.binary_model, positive_class=1, name="binary"
        )
        self._color_class_indices = self._resolve_color_classes()

    @staticmethod
    def _class_index(model, positive_class: int, name: str) -> int:
        classes = [int(value) for value in model.named_steps["classifier"].classes_]
        if positive_class not in classes:
            raise ValueError(
                f"{name} model does not contain class {positive_class}: {classes}"
            )
        return classes.index(positive_class)

    def _resolve_color_classes(self) -> list[int]:
        raw_classes = [
            int(value)
            for value in self.color_model.named_steps["classifier"].classes_
        ]
        if set(raw_classes) != set(range(len(self.color_classes))):
            raise ValueError(
                "Color model classes do not align with config.COLOR_CLASSES: "
                f"{raw_classes}"
            )
        return [raw_classes.index(index) for index in range(len(self.color_classes))]

    def available_options(self) -> dict[str, Any]:
        """Values known to the trained preprocessors, useful for UI dropdowns."""
        return {
            "countries": sorted(self._profile_by_country),
            "sports": sorted(self._sports),
            "events_by_sport": {
                sport: list(events)
                for sport, events in sorted(self._events_by_sport.items())
            },
            "sport_events": list(self._category_values["sport_event"]),
            "event_genders": sorted(self._event_genders),
            "athlete_genders": sorted(self._athlete_genders),
        }

    def get_delegation_profile(self, country_code: str) -> dict[str, float]:
        """Return pre-event delegation aggregates for a known country code."""
        code = str(country_code).strip()
        if code not in self._profile_by_country:
            code = code.upper()
        if code not in self._profile_by_country:
            raise ValueError(f"Unknown country_code: {country_code!r}")
        row = self._profile_by_country[code]
        return {
            column: float(row[column])
            for column in config.PREDICTION_DELEGATION_FEATURES
        }

    def _normalize_input(self, inputs: Mapping[str, Any]) -> dict[str, Any]:
        if isinstance(inputs, pd.Series):
            data = inputs.to_dict()
        elif isinstance(inputs, Mapping):
            data = dict(inputs)
        else:
            raise TypeError("Prediction input must be a mapping or pandas Series")

        athlete_gender = _require_text(data, "athlete_gender").capitalize()
        if athlete_gender not in self._athlete_genders:
            raise ValueError(
                f"Unknown athlete_gender: {athlete_gender!r}. "
                f"Allowed: {sorted(self._athlete_genders)}"
            )

        event_gender = _require_text(data, "event_gender").upper()
        if event_gender not in self._event_genders:
            raise ValueError(
                f"Unknown event_gender: {event_gender!r}. "
                f"Allowed: {sorted(self._event_genders)}"
            )

        sport = _require_text(data, "sport")
        if sport not in self._sports:
            raise ValueError(
                f"Unknown sport: {sport!r}. Use available_options()['sports']."
            )
        event = _require_text(data, "event")
        allowed_events = self._events_by_sport.get(sport, [])
        if event not in allowed_events:
            raise ValueError(
                f"Unknown event {event!r} for sport {sport!r}. "
                f"Allowed events include: {allowed_events[:10]}"
            )

        country_code = _require_text(data, "country_code")
        if country_code not in self._profile_by_country:
            candidate = country_code.upper()
            if candidate in self._profile_by_country:
                country_code = candidate
            else:
                raise ValueError(
                    f"Unknown country_code: {country_code!r} "
                    "(not present in the saved delegation profile)"
                )

        is_team_event = _parse_binary_flag(data.get("is_team_event"), "is_team_event")

        age_raw = data.get("age")
        birth_date_raw = data.get("birth_date")
        opening_day = pd.Timestamp(config.PREDICTION_OPENING_DAY)
        if not _is_missing(age_raw):
            age_value = _safe_float(age_raw, "age")
            if not (10.0 <= age_value <= 90.0):
                raise ValueError(
                    f"'age' must be between 10 and 90 years at the opening day; "
                    f"got {age_value}"
                )
            days = int(round(age_value * 365.25))
            birth_date = (opening_day - pd.Timedelta(days=days)).strftime("%Y-%m-%d")
        elif not _is_missing(birth_date_raw):
            try:
                parsed = pd.to_datetime(birth_date_raw, errors="raise").normalize()
                age_days = int((opening_day - parsed).days)
            except Exception as exc:  # noqa: BLE001
                raise ValueError(
                    f"'birth_date' could not be parsed: {birth_date_raw!r}"
                ) from exc
            age_value = age_days / 365.25
            if not (10.0 <= age_value <= 90.0):
                raise ValueError(
                    "Derived age from 'birth_date' must be between 10 and 90 "
                    f"years at the opening day; got {age_value:.2f}"
                )
            birth_date = parsed.strftime("%Y-%m-%d")
        else:
            raise ValueError("Provide 'age' or 'birth_date' for the athlete")

        height_raw = data.get("height")
        if _is_missing(height_raw):
            height = np.nan
        else:
            height = _safe_float(height_raw, "height")
            if not (100.0 <= height <= 250.0):
                raise ValueError(
                    f"'height' must be in centimetres between 100 and 250; got {height}"
                )

        return {
            "athlete_gender": athlete_gender,
            "birth_date": birth_date,
            "height": height,
            "country_code": country_code,
            "sport": sport,
            "event": event,
            "event_gender": event_gender,
            "is_team_event": is_team_event,
        }

    def _frame_and_matrix(self, normalized_rows: list[dict[str, Any]]):
        input_df = pd.DataFrame(normalized_rows, columns=config.PREDICTION_INPUT_COLUMNS)
        frame = pf.build_feature_frame(
            input_df,
            delegation_profile=self.delegation_profile,
            drop_incomplete=False,
        )
        if len(frame) != len(normalized_rows):
            raise RuntimeError("Feature building unexpectedly changed row count")
        X = frame[self.feature_columns].copy()
        return frame, X

    def _binary_probabilities(self, X: pd.DataFrame) -> np.ndarray:
        proba = np.asarray(self.binary_model.predict_proba(X), dtype=float)
        if proba.shape[1] <= self._binary_positive_index:
            raise ValueError("Binary model returned an unexpected probability shape")
        return proba[:, self._binary_positive_index]

    def _color_probabilities(self, X: pd.DataFrame) -> np.ndarray:
        raw = np.asarray(self.color_model.predict_proba(X), dtype=float)
        if raw.shape[1] != len(self.color_classes):
            raise ValueError("Color model returned an unexpected probability shape")
        ordered = np.zeros_like(raw, dtype=float)
        for output_idx, source_idx in enumerate(self._color_class_indices):
            ordered[:, output_idx] = raw[:, source_idx]
        return ordered

    def _predict_arrays(self, frame: pd.DataFrame, X: pd.DataFrame):
        probabilities = self._binary_probabilities(X)
        if not np.isfinite(probabilities).all():
            raise ValueError("Binary model produced non-finite probabilities")
        color_probs = self._color_probabilities(X)
        if not np.isfinite(color_probs).all():
            raise ValueError("Color model produced non-finite probabilities")
        return probabilities, color_probs

    def predict_medal(
        self,
        inputs: Mapping[str, Any] | pd.Series,
        include_explanation: bool = True,
        top_n: int = 10,
    ) -> dict[str, Any]:
        """Predict one athlete and return probabilities, decision, and SHAP."""
        if not isinstance(top_n, int) or top_n < 1:
            raise ValueError("top_n must be a positive integer")

        normalized = self._normalize_input(inputs)
        frame, X = self._frame_and_matrix([normalized])
        probabilities, color_probs = self._predict_arrays(frame, X)

        probability = float(probabilities[0])
        predicted_medal = bool(probability >= self.threshold)
        color_index = int(np.argmax(color_probs[0]))
        color_map = {
            label: float(color_probs[0, idx])
            for idx, label in enumerate(self.color_classes)
        }
        row = frame.iloc[0]

        payload: dict[str, Any] = {
            "input": {
                "athlete_gender": normalized["athlete_gender"],
                "age": float(row["age"]),
                "height": None if pd.isna(row["height"]) else float(row["height"]),
                "height_missing": int(row["height_missing"]),
                "country_code": normalized["country_code"],
                "sport": normalized["sport"],
                "event": normalized["event"],
                "event_gender": normalized["event_gender"],
                "is_team_event": int(normalized["is_team_event"]),
                "delegation": {
                    column: float(row[column])
                    for column in config.PREDICTION_DELEGATION_FEATURES
                },
            },
            "prediction": {
                "medal_probability": probability,
                "threshold": float(self.threshold),
                "predicted_medal": predicted_medal,
                "label": "Medal" if predicted_medal else "No medal",
                "confidence": float(max(probability, 1.0 - probability)),
                "color": {
                    "predicted_color": self.color_classes[color_index],
                    "probabilities": color_map,
                    "confidence": float(color_probs[0, color_index]),
                    "applicable_when_medal": predicted_medal,
                },
            },
            "explanation": None,
        }

        if include_explanation:
            payload["explanation"] = ex.local_explanation(
                self.binary_model, X, top_n=top_n
            )
        return payload

    def predict_batch(self, inputs: pd.DataFrame | list[Mapping[str, Any]]) -> pd.DataFrame:
        """Predict multiple athletes; returns a compact tabular result."""
        if isinstance(inputs, pd.DataFrame):
            records = inputs.to_dict(orient="records")
        else:
            records = list(inputs)
        if not records:
            return pd.DataFrame(
                columns=[
                    "athlete_gender",
                    "age",
                    "height",
                    "country_code",
                    "sport",
                    "event",
                    "event_gender",
                    "is_team_event",
                    "medal_probability",
                    "predicted_medal",
                    "predicted_label",
                    "color_gold_probability",
                    "color_silver_probability",
                    "color_bronze_probability",
                    "predicted_color",
                ]
            )

        normalized_rows = []
        for index, record in enumerate(records):
            try:
                normalized_rows.append(self._normalize_input(record))
            except ValueError as exc:
                raise ValueError(f"Row {index}: {exc}") from exc

        frame, X = self._frame_and_matrix(normalized_rows)
        probabilities, color_probs = self._predict_arrays(frame, X)
        predicted = probabilities >= self.threshold
        output = pd.DataFrame(
            {
                "athlete_gender": frame["athlete_gender"].to_numpy(),
                "age": frame["age"].to_numpy(dtype=float),
                "height": frame["height"].to_numpy(dtype=float),
                "country_code": frame["country_code"].to_numpy(),
                "sport": frame["sport"].to_numpy(),
                "event": frame["event"].to_numpy(),
                "event_gender": frame["event_gender"].to_numpy(),
                "is_team_event": frame["is_team_event"].astype(int).to_numpy(),
                "medal_probability": probabilities,
                "predicted_medal": predicted,
                "predicted_label": np.where(predicted, "Medal", "No medal"),
            }
        )
        for idx, label in enumerate(self.color_classes):
            slug = {
                "Gold Medal": "gold",
                "Silver Medal": "silver",
                "Bronze Medal": "bronze",
            }.get(label, label.lower().replace(" ", "_"))
            output[f"color_{slug}_probability"] = color_probs[:, idx]
        output["predicted_color"] = [
            self.color_classes[int(index)] for index in np.argmax(color_probs, axis=1)
        ]
        return output


@lru_cache(maxsize=1)
def get_prediction_service() -> PredictionService:
    """Return a process-wide cached PredictionService instance."""
    return PredictionService()


def predict_medal(
    inputs: Mapping[str, Any] | pd.Series,
    include_explanation: bool = True,
    top_n: int = 10,
) -> dict[str, Any]:
    """Convenience wrapper around PredictionService.predict_medal."""
    return get_prediction_service().predict_medal(
        inputs, include_explanation=include_explanation, top_n=top_n
    )


def predict_batch(
    inputs: pd.DataFrame | list[Mapping[str, Any]],
) -> pd.DataFrame:
    """Convenience wrapper around PredictionService.predict_batch."""
    return get_prediction_service().predict_batch(inputs)


DEFAULT_EXAMPLE_INPUT = {
    "athlete_gender": "Male",
    "age": 24,
    "height": 185,
    "country_code": "USA",
    "sport": "Swimming",
    "event": "Men's 100m Freestyle",
    "event_gender": "M",
    "is_team_event": 0,
}


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Run local medal prediction inference for one athlete."
    )
    parser.add_argument(
        "--json",
        dest="json_input",
        help="JSON object with athlete input; defaults to a built-in example",
    )
    parser.add_argument(
        "--input-file",
        type=Path,
        help="Path to a JSON file containing one athlete input object",
    )
    parser.add_argument("--top-n", type=int, default=10, help="SHAP features to return")
    parser.add_argument(
        "--no-explanation", action="store_true", help="skip SHAP local explanation"
    )
    args = parser.parse_args()

    if args.input_file:
        inputs = json.loads(args.input_file.read_text(encoding="utf-8"))
    elif args.json_input:
        inputs = json.loads(args.json_input)
    else:
        inputs = dict(DEFAULT_EXAMPLE_INPUT)

    payload = predict_medal(
        inputs,
        include_explanation=not args.no_explanation,
        top_n=args.top_n,
    )
    print(json.dumps(payload, indent=2, allow_nan=False))


if __name__ == "__main__":
    main()

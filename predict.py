"""Load the trained AQI classifier and predict pollutant readings."""

from __future__ import annotations

import argparse
import math
from numbers import Real
from pathlib import Path

import joblib
import pandas as pd
from sklearn.base import BaseEstimator

from train_model import DEFAULT_MODEL_PATH, FEATURE_COLUMNS


DEFAULT_INPUTS = {
    "pm25": 35.0,
    "pm10": 75.0,
    "co": 0.8,
    "no2": 30.0,
    "so2": 8.0,
    "o3": 40.0,
}


def load_model(model_path: Path = DEFAULT_MODEL_PATH) -> BaseEstimator:
    """Load a trained classifier, reporting a useful error when it is missing."""
    if not model_path.is_file():
        raise FileNotFoundError(
            f"Trained model not found at {model_path}. Run `python train_model.py` first."
        )
    return joblib.load(model_path)


def predict_aqi(
    pm25: float,
    pm10: float,
    co: float,
    no2: float,
    so2: float,
    o3: float,
    *,
    model: BaseEstimator | None = None,
    model_path: Path = DEFAULT_MODEL_PATH,
) -> str:
    """Predict an AQI category from six pollutant measurements."""
    pollutant_values = {
        "pm25": pm25,
        "pm10": pm10,
        "co": co,
        "no2": no2,
        "so2": so2,
        "o3": o3,
    }
    for name, value in pollutant_values.items():
        if not isinstance(value, Real) or not math.isfinite(value):
            raise ValueError(f"{name} must be a finite number.")
        if value < 0:
            raise ValueError(f"{name} cannot be negative.")

    features = pd.DataFrame(
        [[pollutant_values[name] for name in FEATURE_COLUMNS]],
        columns=FEATURE_COLUMNS,
    )
    classifier = model if model is not None else load_model(model_path)
    return str(classifier.predict(features)[0])


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(
        description="Predict an AQI category from pollutant measurements."
    )
    for name, value in DEFAULT_INPUTS.items():
        parser.add_argument(f"--{name}", type=float, default=value)
    args = parser.parse_args(argv)

    category = predict_aqi(**vars(args))
    print(f"Predicted AQI category: {category}")


if __name__ == "__main__":
    main()

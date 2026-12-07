"""Train, evaluate, and save AQI category classifiers."""

from __future__ import annotations

from pathlib import Path

import joblib
import pandas as pd
from sklearn.base import BaseEstimator
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.tree import DecisionTreeClassifier


FEATURE_COLUMNS = ("pm25", "pm10", "no2", "so2", "co", "o3")
TARGET_COLUMN = "aqi_category"
CLASS_LABELS = ("Good", "Moderate", "Unhealthy")
DEFAULT_DATA_PATH = (
    Path(__file__).resolve().parent / "data" / "processed" / "air_quality_clean.csv"
)
DEFAULT_MODEL_PATH = Path(__file__).resolve().parent / "models" / "aqi_model.joblib"


def train_models(
    data_path: Path = DEFAULT_DATA_PATH,
    model_path: Path = DEFAULT_MODEL_PATH,
) -> dict[str, BaseEstimator]:
    """Train and evaluate the classifiers, saving the best one to ``model_path``."""
    data = pd.read_csv(data_path)
    X = data.loc[:, FEATURE_COLUMNS]
    y = data.loc[:, TARGET_COLUMN]
    usable_data = pd.concat((X, y.rename(TARGET_COLUMN)), axis=1).dropna(
        subset=[*FEATURE_COLUMNS, TARGET_COLUMN]
    )
    X = usable_data.loc[:, FEATURE_COLUMNS]
    y = usable_data.loc[:, TARGET_COLUMN]

    unexpected_labels = set(y.unique()) - set(CLASS_LABELS)
    if unexpected_labels:
        raise ValueError(
            f"Unexpected values in {TARGET_COLUMN}: "
            + ", ".join(sorted(map(str, unexpected_labels)))
        )

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42, stratify=y
    )

    models: dict[str, BaseEstimator] = {
        "Logistic Regression": Pipeline(
            [
                ("scaler", StandardScaler()),
                ("classifier", LogisticRegression(max_iter=1000)),
            ]
        ),
        "Decision Tree": DecisionTreeClassifier(random_state=42),
        "Random Forest": RandomForestClassifier(n_estimators=100, random_state=42),
    }

    best_model: BaseEstimator | None = None
    best_accuracy = -1.0
    for name, model in models.items():
        model.fit(X_train, y_train)
        predictions = model.predict(X_test)
        accuracy = accuracy_score(y_test, predictions)

        print(f"\n{name}")
        print(f"Accuracy: {accuracy:.4f}")
        print(
            "Classification report:\n"
            + classification_report(
                y_test,
                predictions,
                labels=CLASS_LABELS,
                zero_division=0,
            )
        )
        print(
            "Confusion matrix:\n"
            + str(confusion_matrix(y_test, predictions, labels=CLASS_LABELS))
        )

        if accuracy > best_accuracy:
            best_model = model
            best_accuracy = accuracy

    random_forest = models["Random Forest"]
    importances = pd.Series(
        random_forest.feature_importances_, index=FEATURE_COLUMNS
    ).sort_values(ascending=False)
    print("\nRandom Forest feature importances:")
    print(importances.to_string())

    model_path.parent.mkdir(parents=True, exist_ok=True)
    joblib.dump(best_model, model_path)
    print(f"\nSaved best model to: {model_path}")
    return models


if __name__ == "__main__":
    train_models()

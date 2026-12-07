from __future__ import annotations

from pathlib import Path

import pytest

import predict
from train_model import FEATURE_COLUMNS


class RecordingModel:
    def __init__(self) -> None:
        self.features = None

    def predict(self, features):
        self.features = features
        return ["Moderate"]


def test_predict_aqi_passes_named_features_in_training_order() -> None:
    model = RecordingModel()

    category = predict.predict_aqi(
        pm25=10,
        pm10=20,
        co=0.3,
        no2=4,
        so2=5,
        o3=6,
        model=model,
    )

    assert category == "Moderate"
    assert model.features.columns.tolist() == list(FEATURE_COLUMNS)
    assert model.features.iloc[0].to_dict() == {
        "pm25": 10,
        "pm10": 20,
        "no2": 4,
        "so2": 5,
        "co": 0.3,
        "o3": 6,
    }


@pytest.mark.parametrize("value", [-1, float("nan"), float("inf")])
def test_predict_aqi_rejects_negative_or_non_finite_measurements(value: float) -> None:
    with pytest.raises(ValueError, match="pm25"):
        predict.predict_aqi(value, 20, 0.3, 4, 5, 6, model=RecordingModel())


def test_load_model_reports_missing_artifact(tmp_path: Path) -> None:
    with pytest.raises(FileNotFoundError, match="python train_model.py"):
        predict.load_model(tmp_path / "missing.joblib")


def test_cli_uses_sample_values_and_accepts_overrides(
    monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    received = {}

    def fake_predict(**values: float) -> str:
        received.update(values)
        return "Moderate"

    monkeypatch.setattr(predict, "predict_aqi", fake_predict)
    predict.main(["--pm25", "55", "--co", "1.2"])

    assert received == {
        **predict.DEFAULT_INPUTS,
        "pm25": 55.0,
        "co": 1.2,
    }
    assert capsys.readouterr().out.strip() == "Predicted AQI category: Moderate"

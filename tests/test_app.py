from pathlib import Path

from streamlit.testing.v1 import AppTest


def test_app_submits_measurements_to_prediction_backend() -> None:
    app_path = Path(__file__).resolve().parents[1] / "app.py"
    app = AppTest.from_file(str(app_path)).run()

    assert not app.exception
    assert len(app.number_input) == 6

    app.button[0].click().run()

    assert not app.exception
    categories = {
        "Good",
        "Moderate",
        "Unhealthy",
    }
    assert any(
        metric.label == "Predicted AQI category" and metric.value in categories
        for metric in app.metric
    )
    assert len(app.metric) == 7

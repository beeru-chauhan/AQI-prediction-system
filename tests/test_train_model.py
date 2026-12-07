import tempfile
import unittest
from contextlib import redirect_stdout
from io import StringIO
from pathlib import Path

import joblib
import pandas as pd

from train_model import CLASS_LABELS, FEATURE_COLUMNS, train_models


class TrainAQIModelsTests(unittest.TestCase):
    def test_trains_models_and_saves_predictor_with_expected_shape(self) -> None:
        rows = []
        for class_index, category in enumerate(CLASS_LABELS):
            for sample_index in range(12):
                pollutant_value = class_index * 100 + sample_index
                rows.append(
                    {
                        "pm25": pollutant_value,
                        "pm10": pollutant_value + 1,
                        "no2": pollutant_value + 2,
                        "so2": pollutant_value + 3,
                        "co": pollutant_value + 4,
                        "o3": pollutant_value + 5,
                        "aqi": class_index * 50,
                        "aqi_category": category,
                    }
                )
        data = pd.DataFrame(rows)
        data.loc[0, "pm25"] = None

        with tempfile.TemporaryDirectory() as directory:
            directory_path = Path(directory)
            data_path = directory_path / "air_quality.csv"
            model_path = directory_path / "models" / "aqi_model.joblib"
            data.to_csv(data_path, index=False)

            with redirect_stdout(StringIO()):
                models = train_models(data_path, model_path)

            self.assertEqual(
                set(models), {"Logistic Regression", "Decision Tree", "Random Forest"}
            )
            sample = data.loc[1:5, list(FEATURE_COLUMNS)]
            for model in models.values():
                self.assertEqual(model.feature_names_in_.tolist(), list(FEATURE_COLUMNS))
                self.assertEqual(model.predict(sample).shape, (5,))

            self.assertTrue(model_path.is_file())
            saved_model = joblib.load(model_path)
            self.assertEqual(saved_model.predict(sample).shape, (5,))


if __name__ == "__main__":
    unittest.main()

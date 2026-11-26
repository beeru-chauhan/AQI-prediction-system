import unittest

import pandas as pd

from prepare_data import clean_air_quality_data


class CleanAirQualityDataTests(unittest.TestCase):
    def setUp(self) -> None:
        self.data = pd.DataFrame(
            {
                "PM2.5": [1, 2, 3, 4, -1, 7],
                "PM10": [10, 20, 30, 40, 50, 60],
                "NO2": [1, 2, 3, 4, 5, 6],
                "SO2": [1, 2, 3, 4, 5, 6],
                "CO": [0.1, 0.2, 0.3, 0.4, 0.5, 0.6],
                "O3": [1, 2, 3, 4, 5, 6],
                "AQI": [0, 50, 51, 100, 25, "not available"],
                "City": ["A", "B", "C", "D", "E", "F"],
            }
        )

    def test_normalizes_columns_and_assigns_class_boundaries(self) -> None:
        cleaned = clean_air_quality_data(self.data)

        self.assertEqual(cleaned["aqi_category"].tolist(), [
            "Good",
            "Good",
            "Moderate",
            "Moderate",
        ])
        self.assertIn("City", cleaned.columns)
        self.assertIn("pm25", cleaned.columns)

    def test_removes_rows_with_invalid_required_values(self) -> None:
        cleaned = clean_air_quality_data(self.data)

        self.assertEqual(len(cleaned), 4)
        self.assertTrue((cleaned[list(("pm25", "pm10", "no2", "so2", "co", "o3", "aqi"))] >= 0).all().all())

    def test_reports_missing_required_columns(self) -> None:
        with self.assertRaisesRegex(ValueError, "Missing required columns"):
            clean_air_quality_data(self.data.drop(columns=["O3"]))

    def test_rejects_duplicate_alias_columns(self) -> None:
        duplicate = self.data.assign(pm25=self.data["PM2.5"])

        with self.assertRaisesRegex(ValueError, "Multiple input columns"):
            clean_air_quality_data(duplicate)


if __name__ == "__main__":
    unittest.main()

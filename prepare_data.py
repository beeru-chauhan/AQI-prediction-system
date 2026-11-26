"""Clean a raw air-quality CSV and add the project's three-class AQI target."""

from __future__ import annotations

import argparse
import re
from pathlib import Path

import pandas as pd


FEATURE_COLUMNS = ("pm25", "pm10", "no2", "so2", "co", "o3")
REQUIRED_COLUMNS = (*FEATURE_COLUMNS, "aqi")
ALIASES = {
    "pm25": {"pm25", "pm2p5"},
    "pm10": {"pm10"},
    "no2": {"no2", "nitrogendioxide"},
    "so2": {"so2", "sulfurdioxide", "sulphurdioxide"},
    "co": {"co", "carbonmonoxide"},
    "o3": {"o3", "ozone"},
    "aqi": {"aqi", "airqualityindex"},
}
DEFAULT_INPUT = Path("data/raw/air_quality.csv")
DEFAULT_OUTPUT = Path("data/processed/air_quality_clean.csv")


def _column_key(column: object) -> str:
    return re.sub(r"[^a-z0-9]", "", str(column).lower())


def _canonical_column(column: object) -> str | None:
    key = _column_key(column)
    for canonical, aliases in ALIASES.items():
        if key in aliases:
            return canonical
    return None


def clean_air_quality_data(data: pd.DataFrame) -> pd.DataFrame:
    """Return standardized, usable rows with a simplified ``aqi_category``."""
    frame = data.copy()
    renamed = {
        column: canonical
        for column in frame.columns
        if (canonical := _canonical_column(column)) is not None
    }
    frame = frame.rename(columns=renamed)

    duplicated_columns = frame.columns[frame.columns.duplicated()].tolist()
    if duplicated_columns:
        raise ValueError(
            "Multiple input columns map to the same field: "
            + ", ".join(map(str, duplicated_columns))
        )

    missing_columns = [column for column in REQUIRED_COLUMNS if column not in frame]
    if missing_columns:
        raise ValueError(
            "Missing required columns: "
            + ", ".join(missing_columns)
            + ". Required pollutant fields are PM2.5, PM10, NO2, SO2, CO, O3, and AQI."
        )

    for column in REQUIRED_COLUMNS:
        frame[column] = pd.to_numeric(frame[column], errors="coerce")
        frame.loc[frame[column] < 0, column] = pd.NA

    frame = frame.drop_duplicates()
    frame = frame.dropna(subset=list(REQUIRED_COLUMNS)).copy()
    frame["aqi_category"] = pd.cut(
        frame["aqi"],
        bins=[-1, 50, 100, float("inf")],
        labels=["Good", "Moderate", "Unhealthy"],
    ).astype("string")

    return frame.reset_index(drop=True)


def prepare_csv(input_path: Path, output_path: Path) -> tuple[int, int]:
    if input_path.resolve() == output_path.resolve():
        raise ValueError("Input and output paths must be different to protect the raw dataset.")

    raw_data = pd.read_csv(input_path)
    cleaned_data = clean_air_quality_data(raw_data)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    cleaned_data.to_csv(output_path, index=False)
    return len(raw_data), len(cleaned_data)


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Clean air-quality measurements and derive AQI categories."
    )
    parser.add_argument("--input", type=Path, default=DEFAULT_INPUT)
    parser.add_argument("--output", type=Path, default=DEFAULT_OUTPUT)
    args = parser.parse_args()

    if not args.input.is_file():
        parser.error(
            f"Input CSV not found: {args.input}. Download a dataset and place it there, "
            "or pass --input with its path."
        )

    input_rows, output_rows = prepare_csv(args.input, args.output)
    print(f"Input rows: {input_rows}")
    print(f"Clean rows: {output_rows}")
    print(f"Rows removed: {input_rows - output_rows}")
    print(f"Saved cleaned data to: {args.output}")


if __name__ == "__main__":
    main()

# AQI Prediction System

A mini project to prepare environmental air quality data for an Air Quality Index (AQI) classification model using Python, `pandas`, and `scikit-learn` (with planned UI/integration in later weeks).

## Project Status

- **Week 1 — Problem Study & Literature Survey:** Defined required pollutant features and target AQI categories; gathered reference papers across focus cities (`Delhi`, `Mumbai`, `Jaipur`, `Chennai`, `Kolkata`, `Pune`).
- **Week 2 — Data Collection, Cleaning & Testing:** Prepared raw dataset at `data/raw/air_quality.csv`, implemented preprocessing in `prepare_data.py`, generated `data/processed/air_quality_clean.csv`, and added automated tests.
- **Weeks 3–6 (Upcoming):** Model training and evaluation (`scikit-learn`), application interface, and final project report.

## Dataset & Features

The dataset covers urban air quality records across **Delhi, Mumbai, Jaipur, Chennai, Kolkata, and Pune** with standardized pollutant fields and target labels:

| Field / Column | Description |
| --- | --- |
| `City`, `Date` | Location and observation date metadata |
| `pm25` (`PM2.5`) | Fine particulate matter |
| `pm10` (`PM10`) | Coarse particulate matter |
| `no2` (`NO2`) | Nitrogen dioxide |
| `so2` (`SO2`) | Sulfur dioxide |
| `co` (`CO`) | Carbon monoxide |
| `o3` (`O3`) | Ozone |
| `aqi` (`AQI`) | Numeric AQI value |
| `aqi_category` | Simplified target bands: **Good** (0–50), **Moderate** (51–100), **Unhealthy** (>100) |

Rows with missing, non-numeric, or invalid/negative values in required numeric fields are filtered out during preprocessing rather than imputed.

## Setup

In the project folder:

```powershell
py -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install -r requirements.txt
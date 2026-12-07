# AQI Prediction System

A mini project to prepare environmental air quality data for an Air Quality Index (AQI) classification model using Python, `pandas`, and `scikit-learn`.

## Project Status

- **Week 1 — Problem Study & Literature Survey:** Defined required pollutant features and target AQI categories; gathered reference papers across focus cities (`Delhi`, `Mumbai`, `Jaipur`, `Chennai`, `Kolkata`, `Pune`).
- **Week 2 — Data Collection, Cleaning & Testing:** Prepared raw dataset at `data/raw/air_quality.csv`, implemented preprocessing in `prepare_data.py`, generated `data/processed/air_quality_clean.csv`, and added automated tests.
- **Project:** Data preparation, model training/evaluation, command-line prediction, and a Streamlit interface are implemented. The final project report remains upcoming.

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

The local raw CSV contains synthetic example measurements for development and
model-training demonstrations; it is not authoritative monitoring data. Rows
with missing, non-numeric, or invalid/negative values in required numeric
fields are filtered out during preprocessing rather than imputed.

## Setup

In the project folder:

```powershell
py -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install -r requirements.txt
```

## Prepare Data and Train

Prepare the cleaned dataset and train/evaluate the classifiers:

```bash
python prepare_data.py
python train_model.py
```

The script evaluates Logistic Regression, Decision Tree, and Random Forest
classifiers and saves the best-performing model to `models/aqi_model.joblib`.
On the current synthetic sample, the best model achieves approximately 0.94
held-out accuracy. This score is a development result, not a guarantee of
performance on real monitoring data.

## Predict AQI from the Command Line

Run a prediction using the built-in sample pollutant values, or override any
of them from the command line:

```bash
python predict.py
python predict.py --pm25 65 --pm10 140 --co 1.4 --no2 45 --so2 12 --o3 40
```

The backend prediction function can also be called directly:

```python
from predict import predict_aqi

category = predict_aqi(
    pm25=65, pm10=140, co=1.4, no2=45, so2=12, o3=40
)
```

## Run the Web App

Train the model first if `models/aqi_model.joblib` is missing, then start the
Streamlit interface:

```bash
streamlit run app.py
```

Open the local URL printed by Streamlit (usually `http://localhost:8501`).
Enter all six pollutant readings, select **Predict AQI category**, and view
the predicted category alongside the submitted measurements.

## Run Tests

Run the unit and frontend integration tests with:

```bash
python -m pytest
```
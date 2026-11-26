# AQI Prediction System

A college mini project to prepare environmental data for an AQI-level prediction model. The planned application uses Python, scikit-learn, and Streamlit.

## Project status

- **Week 1 — Problem study and data collection:** Defined the prediction inputs and target; collect a CSV dataset and place it at `data/raw/air_quality.csv`.
- **Week 2 — Data cleaning and processing:** A preparation script standardizes pollutant column names, removes duplicate or unusable records, and creates the three requested AQI classes.
- **Weeks 3–6:** Model training/testing, Streamlit UI, integration, and final report are not implemented yet.

## Dataset

For a starter dataset, download **Air Quality Data in India (2015–2020)** from Kaggle and place its CSV at `data/raw/air_quality.csv`. The source file should contain the following columns (common spelling variations are accepted):

| Required field | Example header |
| --- | --- |
| Fine particulate matter | `PM2.5` |
| Coarse particulate matter | `PM10` |
| Nitrogen dioxide | `NO2` |
| Sulfur dioxide | `SO2` |
| Carbon monoxide | `CO` |
| Ozone | `O3` |
| Air Quality Index | `AQI` |

Use one dataset and consistent measurement units throughout. The preparation step removes rows with missing, non-numeric, or negative values in required fields; it does not invent or impute measurements. Other source columns, such as city and date, are retained for later analysis.

The project creates a simplified three-class target from the numeric AQI: **Good** (0–50), **Moderate** (51–100), and **Unhealthy** (above 100). These are project-specific bands to match the requested labels, not a complete official AQI scale. Confirm the applicable AQI standard and thresholds with your instructor before presenting results.

## Setup

In the VS Code terminal, from the project folder:

```powershell
py -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install -r requirements.txt
```

If PowerShell blocks activation, run `python -m pip install -r requirements.txt` using the `.venv` interpreter selected in VS Code.

## Prepare the dataset (Week 2)

After adding the source CSV:

```powershell
python prepare_data.py
```

The cleaned output is written to `data/processed/air_quality_clean.csv`. To use different file paths:

```powershell
python prepare_data.py --input path\to\source.csv --output path\to\clean.csv
```

The script prints the input row count, output row count, and number of rows removed. It reports an error if the source file is missing or required columns are absent.

## Run tests

```powershell
python -m unittest discover -s tests -v
```

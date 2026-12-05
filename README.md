# Karachi Air Quality Forecasting & Spike Detection

An end-to-end data science project for forecasting PM2.5 concentrations, detecting unusual pollution spikes, and exploring air quality trends in Karachi through an interactive Streamlit dashboard.

![Python](https://img.shields.io/badge/Python-3776AB?logo=python&logoColor=white)
![Scikit-learn](https://img.shields.io/badge/Scikit--learn-F7931E?logo=scikitlearn&logoColor=white)
![Pandas](https://img.shields.io/badge/Pandas-150458?logo=pandas&logoColor=white)
![Streamlit](https://img.shields.io/badge/Streamlit-FF4B4B?logo=streamlit&logoColor=white)
![GitHub Actions](https://img.shields.io/badge/GitHub_Actions-2088FF?logo=githubactions&logoColor=white)

## Overview

Air pollution is a significant environmental and public health concern in Karachi. Understanding pollution patterns and anticipating changes in air quality can support more informed decisions.

This project combines time-series forecasting, machine learning, statistical analysis, and automated data collection to predict PM2.5 concentrations up to 72 hours ahead.

The objective is not simply to generate forecasts, but to evaluate their reliability, identify unusual pollution events, and communicate results through an accessible dashboard.

## Key Features

- PM2.5 forecasting from 1 to 72 hours ahead.
- Automated hourly environmental data collection.
- Pollution spike detection using anomaly detection techniques.
- Comparison of statistical and machine learning models.
- Time-aware validation to prevent future data leakage.
- Forecast uncertainty and statistical performance evaluation.
- Interactive historical forecast replay.
- Downloadable forecast results.
- Reproducible data processing and modeling workflow.

## Data Sources

Environmental data is collected through the Open-Meteo APIs.

| Parameter | Description |
|---|---|
| PM2.5 | Fine particulate matter |
| PM10 | Particulate matter |
| NO2 | Nitrogen dioxide |
| O3 | Ozone |
| Temperature | Air temperature |
| Humidity | Relative humidity |
| Wind Speed | Wind speed at 10 meters |

### Dataset Characteristics

- Location: Karachi, Pakistan
- Coordinates: 24.86° N, 67.01° E
- Frequency: Hourly
- Historical coverage: 730 days by default
- Target variable: PM2.5

**Important:** Air quality values are CAMS model estimates obtained through Open-Meteo, rather than direct measurements from local ground sensors.

## Project Workflow

```mermaid
flowchart TD
    A[Open-Meteo APIs] --> B[Data Collection]
    B --> C[Data Quality Assessment]
    C --> D[Cleaning and Preprocessing]
    D --> E[Exploratory Data Analysis]
    E --> F[Feature Engineering]
    F --> G[Chronological Train-Test Split]
    G --> H[Forecasting Models]
    G --> I[Anomaly Detection]
    H --> J[Model Evaluation]
    I --> J
    J --> K[Streamlit Dashboard]
```

## Methodology

### 1. Data Collection and Preprocessing

Historical air quality and weather data are retrieved through the Open-Meteo APIs.

The preprocessing workflow includes:

- Missing value handling and interpolation.
- Data quality assessment.
- Temporal alignment of environmental variables.
- Exploratory data analysis.
- Seasonal pattern analysis.
- Stationarity assessment.

### 2. Feature Engineering

Temporal features are created to capture historical pollution behavior and environmental relationships.

These include:

- Lagged PM2.5 observations.
- Rolling-window statistics.
- Historical weather variables.
- Time-dependent features.
- Weather forecast information.

Features derived from historical observations use past values only.

### 3. Time-Series Forecasting

SARIMA is used as the primary statistical forecasting model to capture temporal dependencies and seasonal patterns.

Additional models are evaluated for comparison.

| Model | Purpose |
|---|---|
| Naive Baseline | Reference forecasting performance |
| SARIMA | Statistical time-series forecasting |
| Linear Regression | Regression baseline |
| Random Forest | Nonlinear machine learning |
| Gradient Boosting | Ensemble-based prediction |

Comparing multiple models helps identify which approaches perform better across different forecasting horizons.

### 4. Pollution Spike Detection

Anomaly detection techniques are used to identify unusual pollution events.

Methods explored include:

- Isolation Forest
- DBSCAN
- Rule-based spike detection

The objective is to distinguish unusual pollution behavior from ordinary fluctuations.

### 5. Model Validation

A chronological train-test split is used instead of random shuffling.

- Training data: Earlier 80%
- Testing data: Most recent 20%

This preserves the temporal structure of the dataset and reduces the risk of future information influencing model training.

## Model Evaluation

Forecasting models are evaluated at the following prediction horizons:

- 1 hour
- 6 hours
- 24 hours
- 48 hours
- 72 hours

### Evaluation Metrics

| Metric | Purpose |
|---|---|
| MAE | Average absolute prediction error |
| RMSE | Prediction error with greater penalty for large errors |
| R² | Explained variation in the target variable |
| Diebold-Mariano Test | Statistical comparison of forecast accuracy |
| Interval Coverage | Reliability of the 95% forecast interval |

The evaluation also explores residual behavior, model sensitivity, learning curves, and opportunities to improve forecasting accuracy.

Generated evaluation outputs are available in the `results/` directory.

## Interactive Dashboard

The Streamlit dashboard provides an accessible interface for exploring air quality conditions, forecasts, anomalies, and model performance.

| Section | Functionality |
|---|---|
| Right Now | Current air quality estimates, weather, and pollution trends |
| Forecast | Future PM2.5 predictions and uncertainty ranges |
| Past Predictions | Historical forecasts compared with reference values |
| Spikes | Detected pollution anomalies |
| Model Scores | Forecasting performance across prediction horizons |
| About | Data sources, methodology, and terminology |

The dashboard supports historical replay, allowing users to examine previous forecasts against subsequently available air quality estimates.

## Automated Data Collection

GitHub Actions is used to automate hourly data collection.

The collection workflow retrieves updated environmental observations and maintains historical records for subsequent analysis.

A local collector is also available for continuous hourly collection.

## Technology Stack

| Category | Technologies |
|---|---|
| Programming | Python |
| Data Processing | pandas, NumPy |
| Machine Learning | scikit-learn |
| Statistical Modeling | SARIMA |
| Visualization | Matplotlib, Streamlit |
| Data Acquisition | Open-Meteo APIs |
| Automation | GitHub Actions |
| Development | Jupyter Notebook, Git, GitHub |

## Repository Structure

```text
Air_Quality_Forcasating-/
├── .github/
│   └── workflows/
├── app/
│   └── app.py
├── archive/
├── data/
│   ├── raw/
│   └── processed/
├── docs/
├── notebooks/
│   ├── karachi_air_quality_full.ipynb
│   └── executed/
├── results/
├── src/
│   ├── paths.py
│   ├── data_download.py
│   ├── backfill.py
│   ├── refresh.py
│   ├── collector.py
│   ├── collect_once.py
│   └── run_all.py
├── requirements.txt
└── README.md
```

## Getting Started

### 1. Clone the Repository

```bash
git clone https://github.com/Naresh-Kumar17/Air_Quality_Forcasating-.git
cd Air_Quality_Forcasating-
```

### 2. Create a Virtual Environment

```bash
python -m venv .venv
```

Windows:

```bash
.venv\Scripts\activate
```

Linux/macOS:

```bash
source .venv/bin/activate
```

### 3. Install Dependencies

```bash
python -m pip install -r requirements.txt
```

### 4. Run the Complete Pipeline

```bash
python src/run_all.py
```

This downloads historical data and executes the analysis notebook. The completed notebook is saved in `notebooks/executed/`.

The process may take several minutes.

### 5. Launch the Dashboard

```bash
python -m streamlit run app/app.py
```

## Additional Commands

| Task | Command |
|---|---|
| Download historical data | `python src/backfill.py` |
| Refresh dashboard data | `python src/refresh.py` |
| Start hourly collection | `python src/collector.py` |
| Collect a single reading | `python src/collect_once.py` |
| Open Jupyter Notebook | `python -m jupyter notebook` |

## Limitations

- Air quality data represents CAMS model estimates rather than direct ground sensor measurements.
- Forecast reliability depends on data quality and prediction horizon.
- Unexpected environmental events may reduce forecasting accuracy.
- Hourly health categories should be interpreted cautiously because standard health thresholds are generally based on longer averaging periods.
- Results may change when the historical dataset is refreshed.

This project is intended for educational and analytical purposes, not medical advice or official environmental monitoring.

## Future Improvements

- Validate predictions against independent ground sensor measurements.
- Explore additional forecasting architectures.
- Expand coverage to other cities in Pakistan.
- Improve forecast uncertainty calibration.
- Introduce automated model retraining and monitoring.
- Deploy the dashboard for public access.

## Contributors

Developed as an Introduction to Data Science course project at FAST-NUCES Karachi.

- [Naresh Kumar](https://github.com/Naresh-Kumar17)
- Syed Zaid Khalid

## Acknowledgments

- [Open-Meteo](https://open-meteo.com/) — Air quality and weather data.
- [Copernicus Atmosphere Monitoring Service](https://atmosphere.copernicus.eu/) — Atmospheric model data.
- [Scikit-learn](https://scikit-learn.org/) — Machine learning tools.
- [Streamlit](https://streamlit.io/) — Interactive dashboard framework.

---

Built to explore the intersection of data science, environmental analytics, statistical modeling, and practical machine learning.

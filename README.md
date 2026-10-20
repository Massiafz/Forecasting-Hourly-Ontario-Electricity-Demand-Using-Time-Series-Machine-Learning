# Ontario Energy Grid Demand Forecasting

This project focuses on forecasting hourly electricity demand across Ontario using historical electricity demand, weather data, and seasonal patterns.

## Goal

The goal is to predict hourly Ontario electricity demand using:

* Historical electricity demand
* Weather conditions
* Hour of the day
* Day of the week
* Seasonal patterns

## Models

The project will compare:

* Seasonal baseline model
* Linear Regression
* Autoregressive model
* XGBoost

## Data Sources

* Independent Electricity System Operator (IESO)
* Open-Meteo Historical Weather API

## Evaluation

Models will be evaluated using:

* MAE
* RMSE
* MAPE

## Project Focus

The main focus is time-series feature engineering, including lag features, rolling averages, weather variables, and calendar-based features.


## Environment Setup and Reproduction

### Requirements

- Python 3.13.1 (tested on Windows 11)
- pip
- Internet connection for downloading source data

### 1. Create a Virtual Environment

From the project root directory, run:

```powershell
python -m venv .venv
```

### 2. Install Dependencies

Install the required Python packages using the pinned versions in `requirements.txt`:

```powershell
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
```

Verify the installation:

```powershell
.\.venv\Scripts\python.exe -m pip check
```

### 3. Prepare the Dataset

If `ml_ready_demand_and_weather.csv` is not already available, generate it using:

```powershell
.\.venv\Scripts\python.exe PowerDataAndMerge.py
```

This downloads Ontario electricity demand data from IESO and weather data from Open-Meteo.

Generate the chronological training, validation, and test datasets using:

```powershell
.\.venv\Scripts\python.exe prepare_features.py
```

The processed files are saved in `processed/` with a 70/15/15 chronological split.

### 4. Train and Evaluate the Models

Run the model training script:

```powershell
.\.venv\Scripts\python.exe setup_and_train_model.py
```

This script evaluates a seasonal naive benchmark, Ridge Regression, and XGBoost using MAE, RMSE, and MAPE.

When prompted, enter `y` to save the trained XGBoost model as `model.joblib`.

**Implementation note:** The current training script performs its own feature engineering and splitting from the merged dataset. Integration with the `prepare_features.py` outputs is still under review.

### 5. Run a Prediction

After generating or obtaining the saved model, run:

```powershell
.\.venv\Scripts\python.exe main.py
```

Enter the requested weather and historical demand values to generate a single electricity-demand prediction.


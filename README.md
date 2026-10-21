# Forecasting Hourly Ontario Electricity Demand

Reproducible **one-hour-ahead** electricity-demand forecasting using Independent Electricity System Operator (IESO) demand data and regional Open-Meteo historical observations. The target is Ontario demand at UTC hour **t**, using the known calendar plus demand at **t−1, t−24 and t−168** hours and temperature/humidity measurements at **t−1** for twelve Ontario cities.

The project has one authoritative preparation function in `prepare_features.py`; both model training and the prediction command use it. This replaces the older training script's inconsistent target/lag alignment.

## Deliverable checklist

| Requirement | Location |
|---|---|
| Working data pipeline | `PowerDataAndMerge.py` (download/merge); `prepare_features.py` (validation, lags and split) |
| Naive benchmark | `setup_and_train_model.py`, three appropriately aligned previous-hour/day/week rules |
| Course-level baseline | StandardScaler + Ridge regression trained only on the training split |
| Reproducible environment | UTF-8 pinned `requirements.txt`, fixed random seed, instructions below, `tests/` |
| Baseline table | `results/baseline_table.csv`, created by the training command |
| Discrepancy analysis | `results/discrepancy_analysis.md`, residual tables and two graphs |
| Start/Stop/Continue | `docs/START_STOP_CONTINUE.md` |

## Data provenance and forecasting assumptions

- IESO: [Public Demand report](https://reports-public.ieso.ca/public/Demand/). Its Hour values are treated as 1–24 and converted to hour-start fixed **EST (UTC−5)**, including during summer. Timestamp joins use UTC.
- Open-Meteo: [Historical weather archive](https://open-meteo.com/en/docs/historical-weather-api). `PowerDataAndMerge.py` requests UTC Unix timestamps for 12 Ontario regions.
- `ml_ready_demand_and_weather.csv` contains one record per `(TimestampUTC, Region)`; the demand value repeats across regions for the same hour. Its exact contents are the **frozen data snapshot** used for the included results. A new upstream download can legitimately change coverage and results.
- The source has one absent demand hour. `prepare_features.py` reconstructs the complete hourly timeline before making lags, preventing a missing row from shifting their meaning.
- Features use **past observed weather**, not target-hour observed weather. Whether last-hour weather and demand are available in real time depends on publication latency; that operational question has not yet been validated. Thus these are historical one-hour-ahead experiments rather than certified real-time predictions.
- Since validation and test splits are chronological, a lag in the validation/test period can refer to an earlier actual observation from another split. This is intentional for **rolling one-step-ahead** evaluation, in which the immediately preceding actual load is known at issue time. It is not a 24-hour or multi-step forecast.
- Data are reindexed before shifting and the same target-hour features are used for all methods. The train/validation/test proportions are 70/15/15 in chronological order; no random shuffle is used.

## Set up

**Tested:** Python 3.13 with the installed dependencies shown in `requirements.txt`. A clean installation using the exact pinned versions on a different operating system has not been independently verified.

Windows PowerShell:

```powershell
py -3.13 -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
.\.venv\Scripts\python.exe -m pip check
```

macOS/Linux:

```bash
python3.13 -m venv .venv
.venv/bin/python -m pip install -r requirements.txt
.venv/bin/python -m pip check
```

## Reproduce using the included data snapshot

Execute all commands from the repository root after activating your environment:

```bash
python prepare_features.py
python setup_and_train_model.py
python -m pytest -q
python main.py
```

`prepare_features.py` writes `processed/hourly_features.csv`, `train.csv`, `validation.csv`, and `test.csv`. `setup_and_train_model.py` automatically trains the three naïve rules, Ridge, and XGBoost on those same splits; saves a reproducible **validation-and-test baseline table**, residual diagnostics, plots and a selected model artifact; it does not request interactive input. XGBoost uses 200 estimators, learning rate 0.05, depth 5, seed 42, and 4 threads. Ridge uses alpha 1.0 and a training-fitted StandardScaler. The model is selected by smallest **validation MAE among Ridge and XGBoost**, then reported on the untouched held-out test split. Benchmarks are reference methods and not eligible for saving. No test labels are used for training or model selection.

The generated artifacts are:

```text
model.joblib
processed/
  hourly_features.csv
  train.csv
  validation.csv
  test.csv
results/
  baseline_table.csv
  predictions_validation.csv
  predictions_test.csv
  test_residuals.csv
  error_by_hour.csv
  error_by_month.csv
  error_by_demand_band.csv
  discrepancy_analysis.md
  error_by_hour.png
  actual_vs_predicted.png
```

You can verify the table by recalculating MAE, RMSE and MAPE from `predictions_validation.csv` and `predictions_test.csv` (one row per target hour). Signed bias is prediction minus actual demand.

## Verified results from the included data snapshot

On the pinned environment described above, the current dataset contains 59,568 observed UTC demand hours, **one absent timestamp**, and 59,397 usable labelled one-hour-ahead records (41,577 training / 8,910 validation / 8,910 test). The snapshot's SHA-256 hash is `9f2bf64f59decedc7cc1695f0bc265b84195cb3f0caef22d6a44da7415e37efc`.

| Model | Validation MAE (MW) | Test MAE (MW) |
|---|---:|---:|
| Naive previous hour | 451.78 | 428.36 |
| Naive previous day | 747.47 | 786.38 |
| Naive previous week | 1,180.72 | 1,116.63 |
| Ridge | 365.20 | 356.74 |
| XGBoost | **185.63** | **206.61** |

The saved XGBoost test RMSE is 268.90 MW, test MAPE is 1.23% and average signed error is −55.42 MW. Re-run `setup_and_train_model.py` to obtain the full, unrounded baseline table. Metrics may differ across package versions or when using new upstream data.

## Run the prediction interface

```bash
python main.py
python main.py --timestamp-utc 2026-09-25T17:00:00Z
```

Without a timestamp, it generates the **next hour after the latest observation in the frozen input CSV**. This is not necessarily the current hour in real time. With `--timestamp-utc`, it can also show a historical example, including the observed value for comparison. The command reconstructs the exact same engineered features as training; it no longer asks the user to invent raw inputs. If required lags are unavailable, it fails explicitly.

## Optional: update the data snapshot

```bash
python PowerDataAndMerge.py
python prepare_features.py
python setup_and_train_model.py
```

The data acquisition step calls public Internet APIs and may fail or change in coverage depending on IESO/Open-Meteo availability. **Do not** use the retired `WeatherDataSetCreation.py` path: its previous local-time weather method could silently misalign daylight-saving timestamps. `PowerDataAndMerge.py` is the authoritative data collector. No network requests are required to reproduce results with the included snapshot.

## Interpret the baseline and discrepancy findings

- Last-hour naive is a meaningful strong benchmark for one-hour-ahead forecasting, in addition to the previous-day and previous-week seasonal naives.
- The consolidated table compares MAE (MW), RMSE (MW), MAPE (%) and average signed bias (MW) across both validation and test.
- The discrepancy report stratifies the selected model's *held-out test* errors by fixed-EST hour, calendar month and demand quartile, lists worst residuals and plots a seven-day sample.
- Changes suggested by final test-set findings should be evaluated on a **new future holdout** to avoid selecting new models against the same test data.

See `docs/START_STOP_CONTINUE.md` for next actions. The lightweight `eda.ipynb` loads the current processed data/results rather than storing outputs from an obsolete snapshot.

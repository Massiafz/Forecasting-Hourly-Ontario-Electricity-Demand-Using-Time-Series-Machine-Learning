# Technical Memorandum

**Hourly Ontario Electricity Demand Forecasting — Milestone 3**

## 1. Objective and Scope

Develop a reproducible one-hour-ahead forecast of Ontario-wide electricity demand, measured in megawatts (MW). The prediction target is demand at UTC hour $t$. Inputs include calendar information (hour of day, day of week, and season), previously observed demand at $t-1$, $t-24$, and $t-168$ hours, and previous-hour temperature and humidity observations across 12 Ontario locations. The model is evaluated using historical data to predict electricity demand one hour ahead, repeating this process across the test period.

## 2. Data Pipeline and Split

Demand comes from IESO public reports and historical weather from Open-Meteo. The pipeline merges timestamps in UTC: IESO reporting hours are fixed EST (UTC−5), while Open-Meteo returns UTC directly, so IESO hours are converted to UTC before joining.

`PowerDataAndMerge.py` performs the merge, while `prepare_features.py` validates required columns, duplicates, value ranges, and demand consistency; rebuilds a continuous hourly index (one hourly timestamp is missing from the source) before creating lags; and excludes rows with unavailable inputs.

Same-hour observed weather is not used as a predictor, which prevents target-hour leakage; we take the reasonable position that weather does not change materially between consecutive hours.

The frozen dataset has 59,568 observed demand hours, one missing hourly timestamp, and 59,397 usable model examples.

Chronological train/validation/test splits (70%/15%/15%) comprise:

- **Training:** 41,577 hours (Jan. 2020–Oct. 2024)
- **Validation:** 8,910 hours (Oct. 2024–Oct. 2025)
- **Testing:** 8,910 hours (Oct. 2025–Oct. 2026)

The series is not randomly shuffled, which prevents look-ahead leakage.

## 3. Models and Evaluation

Three naive benchmarks copy observed demand from the preceding hour, day, or week.

The course-level statistical baseline is `StandardScaler` followed by Ridge regression ($\alpha = 1$).

The learned baseline model is fit on the training partition. Validation mean absolute error (MAE) guides model selection.

Validation was used for selection; the test set was evaluated once after selection for this milestone and was not used for tuning.

Additional reported metrics include:

- Root Mean Squared Error (RMSE)
- Mean Absolute Percentage Error (MAPE)
- Signed Bias (predicted minus actual)

## 4. Baseline Results

**Table 1: Model comparison in MW; lower MAE is better.**

| Model | Validation MAE (MW) | Test MAE (MW) |
|---|---:|---:|
| Naive: Previous Hour | 451.78 | 428.36 |
| Naive: Previous Day | 747.47 | 786.38 |
| Naive: Previous Week | 1180.72 | 1116.63 |
| Ridge Regression | 365.20 | 356.74 |

Ridge regression achieves a held-out test MAE of **356.74 MW**, representing a **16.7% improvement** over the strongest naive benchmark (previous hour: 428.36 MW).

Its validation MAE is 365.20 MW.

Model performance is assessed on the validation set, while the test set is reserved for final evaluation.

## 5. Discrepancy Analysis

Ridge regression has a mean signed error of **+73.72 MW**, indicating modest overprediction.

The 90th-percentile absolute error is **738.08 MW**, and the largest absolute error is **1,726.45 MW** (16 July 2026 UTC).

The worst hour by MAE is **00:00 fixed EST (727.39 MW)**, while July has the highest monthly MAE (**485.40 MW**).

Prediction errors are similar across low-demand (**343.79 MW**) and high-demand (**345.72 MW**) hours, suggesting that demand magnitude alone does not explain forecasting inaccuracies.

## 6. Start / Stop / Continue

### Start

- An append-only experiment log recording commit hash, data checksum, seed, hyperparameters, and metrics.
- Repeated-seed evaluation for XGBoost (seeds 42, 43, 44), reported as mean ± standard deviation, with Ridge noted as deterministic.
- A pre-registered hyperparameter grid applied on validation only.
- One ablation experiment, such as removing `DemandLag_168`.

### Stop

- Maintaining two divergent pipelines. Only `prepare_features.py` will remain authoritative.
- Interactive prompts and live-API dependence in the demonstration.
- Any test-set evaluation before final model selection.

### Continue

- Past-only leakage controls and pipeline assertions.
- The pinned environment.
- The pre-registered primary metric.
- The non-literature framing of the discrepancy analysis.

## 7. Reproducibility

The project uses **Python 3.13**, pinned dependencies in `requirements.txt`, and random seed 42.

From the repository root, run:

```bash
python prepare_features.py
python setup_and_train_model.py
python -m pytest -q
python main.py
```

Hyperparameters, seeds and feature switches are read from `config.yaml`. By default, training
scores the validation split only. `python setup_and_train_model.py --final` also scores the test
split and refreshes `results/`. Every run is appended to `experiments/log.csv`. See
[experiments/README.md](experiments/README.md) for the Milestone 5 tuning workflow and the recorded
starting settings.

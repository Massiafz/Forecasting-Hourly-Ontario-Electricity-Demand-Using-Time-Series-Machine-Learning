# Forecasting Hourly Ontario Electricity Demand Using Time-Series Machine Learning

CSCI 3052U final project: Massi Afzal, Mohammed Ayaan, Jayden Barber, Jacob Mendler, Riley Singfield.

## Project Summary

We forecast Ontario's total electricity demand (MW) one hour ahead, using calendar features, demand lags (1 h, 24 h, 168 h) and previous-hour temperature and humidity from 12 Ontario cities. We compare three naive benchmarks, Ridge regression and XGBoost on a chronological 70/15/15 split. The selected model, XGBoost (max depth 7), reaches a test MAE of 204.88 MW (95% CI 193.44–218.80). That is 52% lower than the previous-hour persistence benchmark (428.36 MW) and 43% lower than Ridge (356.74 MW).

## Environment Setup

- **Python:** 3.13 (tested with 3.13.15). The committed results were first produced with Python 3.12.3 on Linux.
- **OS / hardware tested:** Windows 10 (x86-64, 16 logical CPUs) and Ubuntu Linux (x86-64, 12 logical CPUs). CPU only; no GPU needed.
- **Dependencies:** pinned in `requirements.txt` (NumPy 2.3.5, pandas 2.2.3, scikit-learn 1.8.0, XGBoost 3.1.3, matplotlib 3.10.8, pytest 9.0.2).

```bash
git clone https://github.com/Massiafz/Forecasting-Hourly-Ontario-Electricity-Demand-Using-Time-Series-Machine-Learning.git
cd Forecasting-Hourly-Ontario-Electricity-Demand-Using-Time-Series-Machine-Learning
python -m venv .venv
# Windows:      .venv\Scripts\activate
# macOS/Linux:  source .venv/bin/activate
pip install -r requirements.txt
```

## Data Setup

**No download is needed.** The frozen dataset used for every reported result is committed as `ml_ready_demand_and_weather.csv`. It covers 59,568 hourly demand records, 2020-01-01 to 2026-10-18, with one missing hour in the source.

- **Demand:** IESO Public Reports, hourly Ontario Demand (`reports-public.ieso.ca/public/Demand/`). Public data, used under the IESO's terms of use.
- **Weather:** Open-Meteo Historical Weather API (hourly 2 m temperature and relative humidity for 12 Ontario cities). Licensed under CC BY 4.0.

`PowerDataAndMerge.py` is the script that originally built this file. **Do not rerun it to reproduce our results.** It downloads the *current* IESO year, so running it later pulls in newer hours and changes every split. Run it only to build an updated dataset (`python PowerDataAndMerge.py`, which needs internet access).

## Main Result Regeneration

```bash
python reproduce.py          # add --tests to run the unit tests first
```

This runs the full pipeline in order and stops at the first failure:

| Step                                                                                                            | Script                       | Outputs                                                                                                                                                                                                                                                       |
| --------------------------------------------------------------------------------------------------------------- | ---------------------------- | ------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------- |
| 1. Features, splits, benchmarks, Ridge, 10 XGBoost configurations, selection on validation MAE, test evaluation | `setup_and_train_model.py` | `processed/`, `model.joblib`, `results/baseline_table.csv`, `results/final_model_test_results.csv`, `results/hyperparameter_experiment_results.csv`, `results/predictions_*.csv`, `results/discrepancy_analysis.md`, `results/error_by_*.csv` |
| 2. Moving-block bootstrap 95% CIs (24 h and 168 h blocks, 2,000 resamples)                                      | `analyze_uncertainty.py`   | `results/uncertainty/`                                                                                                                                                                                                                                      |
| 3. Main-result and hyperparameter-sensitivity figures                                                           | `plot_results_figures.py`  | `results/figures/main_results.{png,pdf}`, `results/figures/hyperparameter_sensitivity.{png,pdf}`                                                                                                                                                          |
| 4. Feature-group ablation (validation only)                                                                     | `run_ablation.py`          | `results/ablation/`                                                                                                                                                                                                                                         |
| 5. Robustness to missing demand inputs (validation only)                                                        | `run_robustness.py`        | `results/robustness/`                                                                                                                                                                                                                                       |

- **Seeds:** fixed at 42 for all models, bootstrap resampling and missing-input masks.
- **Expected runtime:** about 30–60 s on a laptop CPU.

To produce a single forecast with the saved model:

```bash
python main.py --timestamp-utc 2026-07-14T22:00:00Z
```

## Expected Output

`python reproduce.py` should finish with this table (test split, 8,910 hours):

```
Main result (test split, MAE in MW, 95% block-bootstrap CI with 168 h blocks)
Model                       MAE    CI low   CI high     RMSE  MAPE %
Naive_previous_hour      428.36    405.97    454.08   538.04    2.56
Naive_previous_day       786.38    712.61    869.77  1037.61    4.67
Naive_previous_week     1116.63    958.79   1294.45  1495.35    6.58
Ridge                    356.74    337.18    377.72   447.49    2.15
XGB_Depth_7              204.88    193.44    218.80   267.70    1.21
```

The selected model's validation MAE is 177.03 MW, against 451.78 MW for persistence. It therefore clears the success criterion of being at least 5% below persistence.

**Known small variation:** `XGB_Subsample_08` is the only configuration that uses random row sampling, and its scores can differ slightly across machines and thread counts. Every other model, including the selected one, reproduces exactly.

## Repository Layout

```
reproduce.py               one-command regeneration (above)
PowerDataAndMerge.py       original data download + merge (not needed to reproduce)
prepare_features.py        validation, hourly reindexing, leakage-safe features, 70/15/15 split
setup_and_train_model.py   benchmarks, Ridge, XGBoost tuning, evaluation, error analysis
analyze_uncertainty.py     block-bootstrap confidence intervals
plot_results_figures.py    report figures
run_ablation.py            feature-group ablation
run_robustness.py          missing-input stress test, training-history check
model.py, main.py          load the saved model and forecast one hour
tests/test_pipeline.py     unit tests (pytest)
results/                   all generated tables, figures and logs
```

## License

MIT. See `LICENSE`.

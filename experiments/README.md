# Milestone 5 experiments: how to tune, and where we start from

## Starting point (recorded 2026-11-17, run `20261117-203806`)

These are the settings every Milestone 5 change should be compared against. They are the
defaults in `config.yaml` and reproduce the Milestone 3/4 numbers exactly.

| Model | Setting | Value |
|---|---|---|
| Ridge | `alpha` | 1.0 (inputs standardized with `StandardScaler`) |
| XGBoost | `n_estimators` / `learning_rate` / `max_depth` | 200 / 0.05 / 5 |
| XGBoost | `min_child_weight`, `subsample`, `colsample_bytree` | 1, 1.0, 1.0 (library defaults) |
| XGBoost | `reg_lambda`, `reg_alpha`, `gamma` | 1.0, 0.0, 0.0 (library defaults) |
| XGBoost | objective, seed | `reg:squarederror`, 42 |
| Both | sample weights | none: every training hour counts equally |
| Both | features | 31: `DemandLag_1/24/168`, hour, day of week, month, weekend flag, temperature and humidity at t-1 for 12 regions |

Validation MAE (MW): Naive previous hour 451.78 · Ridge 365.20 · **XGBoost 185.63**.
Test MAE (scored once at M3/M4; not rescored): Ridge 356.74 · XGBoost 206.61.

**No sample or feature weights are used.** The model learns its own feature importance. In the
baseline, XGBoost gets about 90% of its split gain from `DemandLag_1`. The next most important are
`DemandLag_24` (2%) and `HourOfDay` (2%). See `runs/20261117-203806/feature_importance.csv`.

## What "t" means

Each row is labelled with the **hour being predicted, t**. `DemandLag_1` and every `*_lag1`
weather column are observed at t-1, which is "now" when the forecast is made. If you think of
"now = t and we predict t+1", the model already uses current demand and current weather.
The only thing it doesn't use is weather *during* the predicted hour, which would require a
weather forecast.

`features.target_hour_weather: true` adds that weather (observed values standing in for a perfect
forecast). It is optimistic and is only an ablation. In run `20261117-203832` it improved XGBoost
validation MAE only from 185.63 to 183.56 MW.

## Important: seeds alone give zero variance right now

Run `20261117-203822` trained XGBoost with seeds 42, 43 and 44 and got **identical** results
(SD 0.00). With `subsample: 1.0` and `colsample_bytree: 1.0`, XGBoost has no randomness, so the
seed does nothing. For the uncertainty analysis, either
- set `subsample` and/or `colsample_bytree` below 1 (e.g. 0.8) so seeds matter, or
- use a bootstrap or time-series CV folds on the validation period.

## How to run an experiment

```bash
# 1. Copy the config and change ONE thing
cp config.yaml configs/xgb_depth8.yaml

# 2. Run it (validation only; the test split is not scored)
python setup_and_train_model.py --config configs/xgb_depth8.yaml --note "max_depth 5 -> 8"

# Several seeds at once
python setup_and_train_model.py --config configs/xgb_depth8.yaml --seeds 42 43 44 45 46 --note "..."
```

Each run:
- appends one row per model per seed to `experiments/log.csv` (run ID, date, commit, settings,
  validation metrics, training time, your note)
- writes `experiments/runs/<run_id>/` with the exact `config.yaml` used, `metrics.csv`,
  `summary.csv` (mean ± SD over seeds) and `feature_importance.csv`
- overwrites `model.joblib` and `processed/`, which are not tracked by git

Knobs in `config.yaml`:
- `models.ridge` / `models.xgboost`: any `Ridge` / `XGBRegressor` argument
- `features.drop`: ablations, e.g. `[DemandLag_168]`, `[Month]`, `[Humidity_Pct_*]`
- `features.target_hour_weather`: see above
- `training.recency_half_life_years`: weight recent years more heavily (`null` = off)

## Rules (from the course spec)

- Tune on **validation only**. Don't run `--final` until the team agrees on the final config.
  Run it once. It rescores the test split and refreshes `results/`.
- Don't delete log rows, including bad runs. Negative results count as evidence.
- Commit your config file and log rows so every number in the Results section traces to a run ID.
- Give every model a comparable tuning budget (similar number of configs for Ridge and XGBoost).
- If two people log runs on different branches, keep both sets of rows when merging `log.csv`.

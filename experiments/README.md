# Experiments

## Baseline settings (run `20261117-203806`)

These are the `config.yaml` defaults. Compare every change against them.

| Model | Settings | Validation MAE (MW) |
|---|---|---:|
| Naive previous hour | — | 451.78 |
| Ridge | `alpha` 1.0, standardized inputs | 365.20 |
| XGBoost | 200 trees, `learning_rate` 0.05, `max_depth` 5, seed 42, other settings at library defaults | 185.63 |

The models use 31 features and no sample weights.

## Running

```bash
python setup_and_train_model.py --config configs/<name>.yaml --note "what changed"
```

- `--seeds 42 43 44` overrides the seeds in the config.
- `--final` also scores the test set. Use it once, on the agreed final config.
- Each run appends to `log.csv` and writes `runs/<run_id>/`: the config used, metrics, mean ± SD over seeds, and feature importances.

## Rules

- Change one thing per run. Commit your config and log rows.
- Never delete log rows, including bad runs.
- Give Ridge and XGBoost a similar number of tuning runs.
- When merging `log.csv` from different branches, keep both sets of rows.

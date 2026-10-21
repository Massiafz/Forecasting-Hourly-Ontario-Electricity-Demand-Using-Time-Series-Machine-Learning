# Held-out test discrepancy analysis

Model: **XGBoost** (selected using validation MAE, before examining test errors).

- Test MAE: **206.61 MW**; test MAPE: **1.23%**.
- Mean signed error (prediction minus actual): **-55.42 MW**; negative means underprediction.
- Median / 90th / 95th percentile absolute error: **168.81 / 421.83 / 515.73 MW**.
- Worst fixed-EST hour by MAE: **07:00** (273.29 MW).
- Worst month by MAE (among months present): **7** (260.06 MW).
- Highest-demand quartile MAE: **230.29 MW** versus **193.65 MW** for the lowest quartile.

## Five largest absolute errors

| Timestamp (UTC) | Actual MW | Predicted MW | Absolute error MW |
|---|---:|---:|---:|
| 2026-07-02 23:00:00+00:00 | 24612 | 22600.8 | 2011.2 |
| 2026-07-14 22:00:00+00:00 | 25517 | 23582.9 | 1934.1 |
| 2026-07-02 22:00:00+00:00 | 24734 | 22863.0 | 1871.0 |
| 2026-07-03 00:00:00+00:00 | 24353 | 22504.3 | 1848.7 |
| 2026-07-14 21:00:00+00:00 | 25646 | 23803.1 | 1842.9 |

## Charts

![Mean absolute error by hour](error_by_hour.png)

![Actual versus predicted](actual_vs_predicted.png)

## Interpretation and next checks

Differences between groups describe correlations, not proven causes. Examine peak demand, holidays, weather changes and supply disruptions before explaining specific errors.
Lagged archived weather is assumed to be available at issue time. A real-time deployment would need to verify weather/reporting delays and data freshness.
Demand quartiles are calculated using test-set actuals **only for retrospective error analysis**, never as model input.
The held-out test split was not used to select or fit the model. If changes are driven by test-set findings, evaluate them on a new future holdout.

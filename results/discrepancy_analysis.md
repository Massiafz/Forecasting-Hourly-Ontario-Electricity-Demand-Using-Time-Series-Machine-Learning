# Held-out test discrepancy analysis

Model: **XGB_Depth_7** (selected using validation MAE, before examining test errors).

- Test MAE: **204.88 MW**; test MAPE: **1.21%**.
- Mean signed error (prediction minus actual): **-69.05 MW**; negative means underprediction.
- Median / 90th / 95th percentile absolute error: **165.43 / 418.21 / 512.21 MW**.
- Worst fixed-EST hour by MAE: **17:00** (256.13 MW).
- Worst month by MAE (among months present): **7** (274.68 MW).
- Highest-demand quartile MAE: **238.22 MW** versus **184.13 MW** for the lowest quartile.

## Five largest absolute errors

| Timestamp (UTC) | Actual MW | Predicted MW | Absolute error MW |
|---|---:|---:|---:|
| 2026-07-14 22:00:00+00:00 | 25517 | 23848.8 | 1668.2 |
| 2026-07-14 21:00:00+00:00 | 25646 | 24033.7 | 1612.3 |
| 2026-07-02 22:00:00+00:00 | 24734 | 23133.9 | 1600.1 |
| 2026-07-02 23:00:00+00:00 | 24612 | 23013.9 | 1598.1 |
| 2026-07-03 00:00:00+00:00 | 24353 | 22772.1 | 1580.9 |

## Charts

![Mean absolute error by hour](error_by_hour.png)

![Actual versus predicted](actual_vs_predicted.png)

## Interpretation and next checks

Differences between groups describe correlations, not proven causes. Examine peak demand, holidays, weather changes and supply disruptions before explaining specific errors.
Lagged archived weather is assumed to be available at issue time. A real-time deployment would need to verify weather/reporting delays and data freshness.
Demand quartiles are calculated using test-set actuals **only for retrospective error analysis**, never as model input.
The held-out test split was not used to select or fit the model. If changes are driven by test-set findings, evaluate them on a new future holdout.

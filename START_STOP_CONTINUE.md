# Start / Stop / Continue — Milestone 3 → Milestone 4

*Ontario Electricity Demand Forecasting — CSCI 3052U Group Project*
Date: 2026-10-21 | Baseline tag: `v1.0-baseline`

## Start

Things we are not doing yet but will do next.

- **Start an experiment log.** Every run records tag/commit hash, data checksum, seed, hyperparameters, and metrics in `experiments/log.csv` (append-only).
- **Start repeated-seed evaluation.** The baseline used a single chronological split, the spec requires reported variability. Run XGBoost with seeds 42/43/44 (only `random_state` varies) and report mean ± std MAE. Ridge is deterministic, so its single estimate stands, state that explicitly rather than leaving it unaddressed.
- **Start a tuning protocol.** Pre-register the search space for XGBoost depth and tune on validation only.
- **Start one sensitivity or ablation analysis.** Candidate: effect of removing lag_168; effect of mean-across-12-regions weather vs per-region; effect of including vs excluding `Month`.
- **Start repository governance.** `CONTRIBUTIONS.md`, `AI_USE.md`, `LICENSE`, project board with owners and deadlines, one meaningful PR + one code review per member.

## Stop

Things we are doing that are hurting us.

- **Stop interactive prompts in pipeline scripts.** Remove `input()` from the training script, saving the model is a CLI flag or config setting.
- **Stop live-API dependence for the demo.** `PowerDataAndMerge.py` pulls `current_year` at runtime and hits IESO/Open-Meteo live. Freeze the date range in config, record pull date + checksums, and ship a sample CSV so the lab demo works offline.
- **Stop using the test set for any further model selection or tuning.** Any test-set evaluation is deferred to Milestone 5 and reported once.
- **Stop hard-coding paths and constants.** Move file paths, seed, and hyperparameters into `config.yaml`.
- **Stop duplicating weather acquisition.** `WeatherDataSetCreation.py` uses a different timezone assumption than `PowerDataAndMerge.py`, archive it.

## Continue

Things that are working and should be protected.

- **Continue the leakage discipline in `prepare_features.py`.** Past-only lags, `*_lag1` weather, no same-hour weather, full hourly reindex before shifting, chronological 70/15/15 split, and explicit validation checks (`raise ValueError` on missing columns, duplicates, incomplete regional coverage, conflicting demand values).
- **Continue documenting validation decisions in comments.** The fixed-EST conversion and the missing-hour reindex are both non-obvious, keep the in-code rationale.
- **Continue the pinned, versioned environment.** Extend `requirements.txt` to full pins (`pandas==x.y.z`) and record the Python version in the README.
- **Continue pre-registering the primary metric.** MAE in MW stays primary, RMSE and MAPE are secondary and may not replace it after the fact.
- **Continue the honest framing of the discrepancy analysis.** No external published benchmark is reproduced, comparisons are against the seasonal naive and the pre-declared threshold.

"""Train and evaluate aligned naive, Ridge and XGBoost forecasting models.

Usage (from the repository root):
    python setup_and_train_model.py                          # tune mode: validation only
    python setup_and_train_model.py --config configs/x.yaml --note "why"
    python setup_and_train_model.py --seeds 42 43 44 45 46   # repeated seeds
    python setup_and_train_model.py --final                  # ALSO score the test set

Tune mode never scores the test set. Use --final once, after the team has
chosen the final configuration on validation results.
"""

import argparse
import fnmatch
import json
import subprocess
import time
from datetime import datetime, timezone
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
import yaml
from sklearn.linear_model import Ridge
from sklearn.metrics import mean_absolute_error, mean_squared_error
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from xgboost import XGBRegressor

from prepare_features import FIXED_EST, PROCESSED_DIR, ROOT, TARGET_COLUMN, TIMESTAMP_COLUMN, prepare

# Store model artifacts and evaluation outputs in consistent project locations.
# A fixed seed makes the XGBoost experiment repeatable.
RESULTS_DIR = ROOT / "results"
MODEL_PATH = ROOT / "model.joblib"
SEED = 42
# Hyperparameters, seeds and feature switches live in config.yaml so the
# team can tune without editing code. Each run is logged to experiments/.
CONFIG_PATH = ROOT / "config.yaml"
EXPERIMENTS_DIR = ROOT / "experiments"
LOG_COLUMNS = [
    "RunID", "DateUTC", "Commit", "UncommittedChanges", "Mode", "Model", "Seed",
    "Hyperparameters", "TargetHourWeather", "DroppedFeatures", "RecencyHalfLifeYears",
    "NFeatures", "Val_MAE_MW", "Val_RMSE_MW", "Val_MAPE_pct", "Val_Bias_MW",
    "Test_MAE_MW", "Test_RMSE_MW", "Test_MAPE_pct", "Test_Bias_MW", "TrainSeconds", "Note",
]
# Simple forecasts establish how much value the learned models add.
# Each benchmark predicts demand using its measured value 1, 24, or 168 hours ago.
BENCHMARKS = {"Naive_previous_hour": 1, "Naive_previous_day": 24, "Naive_previous_week": 168}


# Load the chronological datasets produced by prepare_features.py.
# Fail early if inputs are incomplete, misordered, or incompatible with training.
def load_splits(directory: Path = PROCESSED_DIR) -> dict[str, pd.DataFrame]:
    # Read each split with UTC timestamps as its index so time order can be verified.
    splits = {}
    for name in ("train", "validation", "test"):
        path = directory / f"{name}.csv"
        frame = pd.read_csv(path, parse_dates=[TIMESTAMP_COLUMN]).set_index(TIMESTAMP_COLUMN)
        # Each split needs observed demand and a complete feature row for every example.
        if frame.empty or frame.isna().any().any() or TARGET_COLUMN not in frame.columns:
            raise ValueError(f"Invalid {name} dataset: {path}")
        # Duplicated or shuffled times would undermine chronological evaluation.
        if not frame.index.is_monotonic_increasing or frame.index.has_duplicates:
            raise ValueError(f"Invalid time ordering in {name} dataset")
        if frame.index.tz is None:
            raise ValueError("Expected timezone-aware UTC timestamps")
        splits[name] = frame
    # The same features must appear in the same order in every split.
    if any(list(frame.columns) != list(splits["train"].columns) for frame in splits.values()):
        raise ValueError("Feature schemas differ across train/validation/test")
    # Train comes first, then validation, then test; their periods must not overlap.
    if not (splits["train"].index.max() < splits["validation"].index.min() < splits["test"].index.min()):
        raise ValueError("Training, validation and test periods overlap")
    # Confirm lag features exist for all three naive comparison methods.
    # All other predictors must be numeric before they can enter either model.
    features = [column for column in splits["train"].columns if column != TARGET_COLUMN]
    if not all(f"DemandLag_{lag}" in features for lag in (1, 24, 168)):
        raise ValueError("Required aligned naive lag features are missing")
    if not all(pd.api.types.is_numeric_dtype(splits["train"][col]) for col in features):
        raise ValueError("All model features must be numeric")
    return splits


# Evaluate every model with identical metrics and error sign conventions.
# Positive bias means overprediction; negative bias means underprediction.
def score(actual: pd.Series, predicted: np.ndarray) -> dict[str, float]:
    # Convert pandas/numpy inputs to comparable numeric arrays.
    actual_values = np.asarray(actual, dtype=float)
    predicted_values = np.asarray(predicted, dtype=float)
    # Reject malformed predictions rather than reporting misleading scores.
    if actual_values.shape != predicted_values.shape or not np.isfinite(predicted_values).all():
        raise ValueError("Predictions must be finite and match the target shape")
    if (actual_values <= 0).any():
        raise ValueError("MAPE requires strictly positive demand observations")
    # MAE/RMSE are reported in MW; MAPE is a percentage of actual demand.
    # Signed bias reveals consistent over- or underestimation that MAE hides.
    error = predicted_values - actual_values
    return {
        "MAE_MW": float(mean_absolute_error(actual_values, predicted_values)),
        "RMSE_MW": float(np.sqrt(mean_squared_error(actual_values, predicted_values))),
        "MAPE_pct": float(np.mean(np.abs(error / actual_values)) * 100),
        "Bias_MW": float(np.mean(error)),
        "N": int(len(actual_values)),
    }


# Save individual forecasts alongside actual demand, not just summary errors.
# These rows let us inspect mistakes and independently recalculate any metric.
def predictions_table(frame: pd.DataFrame, predictions: dict[str, np.ndarray]) -> pd.DataFrame:
    # Each prediction column shares the same target timestamp and actual demand.
    result = pd.DataFrame({TIMESTAMP_COLUMN: frame.index, "Actual_MW": frame[TARGET_COLUMN].to_numpy()})
    for name, values in predictions.items():
        result[f"Predicted_{name}"] = np.asarray(values)
    return result


# Examine where the selected model struggles on the untouched test period.
# Group comparisons describe error patterns; they do not establish their causes.
def discrepancy_analysis(test: pd.DataFrame, predicted: np.ndarray, model_name: str, results_dir: Path) -> None:
    # Use a non-interactive backend so plots can be saved on headless systems.
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    # Calculate signed errors (predicted - actual) and their magnitudes.
    actual = test[TARGET_COLUMN].to_numpy()
    result = pd.DataFrame({TIMESTAMP_COLUMN: test.index, "Actual_MW": actual, "Predicted_MW": predicted})
    result["Error_MW"] = result["Predicted_MW"] - result["Actual_MW"]
    result["AbsoluteError_MW"] = result["Error_MW"].abs()
    # Analyze hour/month in IESO's fixed EST clock, not a DST-adjusted local time.
    est = pd.DatetimeIndex(result[TIMESTAMP_COLUMN]).tz_convert(FIXED_EST)
    result["EST_Hour"] = est.hour
    result["EST_Month"] = est.month
    # Divide actual test demand into quartiles to compare low- and high-load errors.
    # Actual-demand quartiles are analysis labels, never predictive features.
    result["Demand_Band"] = pd.qcut(
        result["Actual_MW"], q=4, labels=["Q1 lowest", "Q2", "Q3", "Q4 highest"]
    )

    # Compute group size, average absolute error, and mean signed error,
    # then save each group-level summary for reports and further inspection.
    def grouped(column: str, filename: str) -> pd.DataFrame:
        table = (
            result.groupby(column, observed=True)
            .agg(N=("AbsoluteError_MW", "size"), MAE_MW=("AbsoluteError_MW", "mean"), Bias_MW=("Error_MW", "mean"))
            .reset_index()
        )
        table.to_csv(results_dir / filename, index=False)
        return table

    # Save separate breakdowns by time of day, month, and demand level.
    hour = grouped("EST_Hour", "error_by_hour.csv")
    month = grouped("EST_Month", "error_by_month.csv")
    band = grouped("Demand_Band", "error_by_demand_band.csv")
    result.to_csv(results_dir / "test_residuals.csv", index=False)

    # Visualize how prediction accuracy changes across hours of the day.
    fig, ax = plt.subplots(figsize=(9, 4))
    ax.plot(hour["EST_Hour"], hour["MAE_MW"], marker="o")
    ax.set(xlabel="Fixed EST hour", ylabel="Mean absolute error (MW)", title=f"{model_name}: test error by hour")
    ax.grid(alpha=0.2)
    fig.tight_layout()
    fig.savefig(results_dir / "error_by_hour.png", dpi=130)
    plt.close(fig)

    # Compare actual and predicted load over the first 168 test examples
    # (approximately one week) to show where the forecast tracks demand.
    fig, ax = plt.subplots(figsize=(9, 4))
    recent = result.iloc[:168]
    ax.plot(recent[TIMESTAMP_COLUMN], recent["Actual_MW"], label="Actual", linewidth=1.4)
    ax.plot(recent[TIMESTAMP_COLUMN], recent["Predicted_MW"], label="Predicted", linewidth=1.2)
    ax.set(xlabel="UTC timestamp", ylabel="Ontario demand (MW)", title="First seven test days: actual vs predicted")
    ax.legend()
    fig.autofmt_xdate()
    fig.tight_layout()
    fig.savefig(results_dir / "actual_vs_predicted.png", dpi=130)
    plt.close(fig)

    # Highlight the five largest misses, alongside overall and tail-error statistics.
    worst = result.nlargest(5, "AbsoluteError_MW")[[TIMESTAMP_COLUMN, "Actual_MW", "Predicted_MW", "AbsoluteError_MW"]]
    metrics = score(test[TARGET_COLUMN], predicted)
    worst_rows = [
        f"| {row.TimestampUTC} | {row.Actual_MW:.0f} | {row.Predicted_MW:.1f} | {row.AbsoluteError_MW:.1f} |"
        for row in worst.itertuples(index=False)
    ]
    # Build a readable Markdown report with metrics, extreme errors, charts,
    # and explicit cautions about causal interpretation and live data availability.
    lines = [
        "# Held-out test discrepancy analysis", "",
        f"Model: **{model_name}** (selected using validation MAE, before examining test errors).", "",
        f"- Test MAE: **{metrics['MAE_MW']:.2f} MW**; test MAPE: **{metrics['MAPE_pct']:.2f}%**.",
        f"- Mean signed error (prediction minus actual): **{metrics['Bias_MW']:+.2f} MW**; negative means underprediction.",
        f"- Median / 90th / 95th percentile absolute error: **{np.percentile(result['AbsoluteError_MW'], 50):.2f} / {np.percentile(result['AbsoluteError_MW'], 90):.2f} / {np.percentile(result['AbsoluteError_MW'], 95):.2f} MW**.",
        f"- Worst fixed-EST hour by MAE: **{int(hour.loc[hour['MAE_MW'].idxmax(), 'EST_Hour']):02d}:00** ({hour['MAE_MW'].max():.2f} MW).",
        f"- Worst month by MAE (among months present): **{int(month.loc[month['MAE_MW'].idxmax(), 'EST_Month'])}** ({month['MAE_MW'].max():.2f} MW).",
        f"- Highest-demand quartile MAE: **{band.iloc[-1]['MAE_MW']:.2f} MW** versus **{band.iloc[0]['MAE_MW']:.2f} MW** for the lowest quartile.",
        "", "## Five largest absolute errors", "",
        "| Timestamp (UTC) | Actual MW | Predicted MW | Absolute error MW |",
        "|---|---:|---:|---:|", *worst_rows,
        "", "## Charts", "", "![Mean absolute error by hour](error_by_hour.png)",
        "", "![Actual versus predicted](actual_vs_predicted.png)",
        "", "## Interpretation and next checks", "",
        "Differences between groups describe correlations, not proven causes. Examine peak demand, holidays, weather changes and supply disruptions before explaining specific errors.",
        "Lagged archived weather is assumed to be available at issue time. A real-time deployment would need to verify weather/reporting delays and data freshness.",
        "Demand quartiles are calculated using test-set actuals **only for retrospective error analysis**, never as model input.",
        "The held-out test split was not used to select or fit the model. If changes are driven by test-set findings, evaluate them on a new future holdout.", "",
    ]
    (results_dir / "discrepancy_analysis.md").write_text("\n".join(lines), encoding="utf-8")


# Read and sanity-check the experiment configuration so a typo fails
# immediately instead of silently training with a default value.
def load_config(path: Path = CONFIG_PATH) -> dict:
    with open(path, encoding="utf-8") as handle:
        config = yaml.safe_load(handle)
    for section in ("seeds", "features", "training", "models"):
        if section not in config:
            raise ValueError(f"{path}: missing '{section}' section")
    seeds = config["seeds"]
    if not isinstance(seeds, list) or not seeds or not all(isinstance(s, int) for s in seeds):
        raise ValueError(f"{path}: 'seeds' must be a non-empty list of integers")
    if not {"ridge", "xgboost"}.issubset(config["models"]):
        raise ValueError(f"{path}: 'models' needs 'ridge' and 'xgboost' entries")
    config["features"].setdefault("target_hour_weather", False)
    config["features"]["drop"] = list(config["features"].get("drop") or [])
    config["training"].setdefault("recency_half_life_years", None)
    return config


# Apply the ablation list: remove every feature matching a name or wildcard.
# A pattern that matches nothing is almost always a typo, so it is an error.
def select_features(columns: list[str], drop_patterns: list[str]) -> tuple[list[str], list[str]]:
    unmatched = [p for p in drop_patterns if not any(fnmatch.fnmatchcase(c, p) for c in columns)]
    if unmatched:
        raise ValueError(f"features.drop patterns match no feature: {unmatched}")
    dropped = [c for c in columns if any(fnmatch.fnmatchcase(c, p) for p in drop_patterns)]
    kept = [c for c in columns if c not in dropped]
    if not kept:
        raise ValueError("features.drop removed every feature")
    return kept, dropped


# Optional exponential recency weighting: an hour that is `half_life_years`
# older than the newest training hour counts half as much in the loss.
def recency_weights(index: pd.DatetimeIndex, half_life_years: float | None) -> np.ndarray | None:
    if half_life_years is None:
        return None
    if half_life_years <= 0:
        raise ValueError("training.recency_half_life_years must be positive or null")
    age_years = (index.max() - index).total_seconds().to_numpy() / (365.25 * 24 * 3600)
    return 0.5 ** (age_years / half_life_years)


# Record which code produced a run. "Uncommitted" means tracked files were
# edited after that commit, so the commit alone may not reproduce the run.
def git_state() -> tuple[str, bool | None]:
    try:
        commit = subprocess.run(
            ["git", "rev-parse", "--short", "HEAD"], cwd=ROOT, capture_output=True, text=True, check=True
        ).stdout.strip()
        dirty = subprocess.run(
            ["git", "status", "--porcelain", "--untracked-files=no"], cwd=ROOT,
            capture_output=True, text=True, check=True,
        ).stdout.strip()
        return commit, bool(dirty)
    except (OSError, subprocess.CalledProcessError):
        return "unknown", None


# Show which inputs each model relies on. Ridge coefficients are in MW per
# one standard deviation of the feature (inputs are standardized); XGBoost
# gain is the average loss reduction from splits that use the feature.
def importance_table(ridge: Pipeline, xgb: XGBRegressor, features: list[str]) -> pd.DataFrame:
    gain = xgb.get_booster().get_score(importance_type="gain")
    table = pd.DataFrame({
        "Feature": features,
        "Ridge_coef_MW_per_SD": ridge.named_steps["ridge"].coef_,
        "XGBoost_gain": [gain.get(feature, 0.0) for feature in features],
    })
    table["XGBoost_gain_share"] = table["XGBoost_gain"] / table["XGBoost_gain"].sum()
    return table.sort_values("XGBoost_gain", ascending=False).reset_index(drop=True)


# Run one experiment defined by a config file. Only training rows fit the
# models; validation MAE selects the winner. The test split is scored only
# with final=True, so tuning never looks at the test period.
def train_and_evaluate(
    config_path: Path = CONFIG_PATH,
    seeds: list[int] | None = None,
    final: bool = False,
    note: str = "",
    processed_dir: Path = PROCESSED_DIR,
    results_dir: Path = RESULTS_DIR,
    model_path: Path = MODEL_PATH,
    experiments_dir: Path = EXPERIMENTS_DIR,
) -> pd.DataFrame:
    config = load_config(config_path)
    if seeds:
        config["seeds"] = list(seeds)
    target_hour_weather = bool(config["features"]["target_hour_weather"])
    half_life = config["training"]["recency_half_life_years"]

    # Regenerate the default split files from the canonical preprocessing logic.
    # For a custom split directory, require all three prepared CSV files.
    if processed_dir == PROCESSED_DIR:
        prepare(target_hour_weather=target_hour_weather)
    elif not all((processed_dir / f"{name}.csv").exists() for name in ("train", "validation", "test")):
        raise FileNotFoundError(f"Missing prepared splits in {processed_dir}")
    data = load_splits(processed_dir)
    all_features = [column for column in data["train"].columns if column != TARGET_COLUMN]
    features, dropped = select_features(all_features, config["features"]["drop"])

    x_train, y_train = data["train"][features], data["train"][TARGET_COLUMN]
    weights = recency_weights(data["train"].index, half_life)
    splits = ["validation", "test"] if final else ["validation"]

    started = datetime.now(timezone.utc)
    run_id = started.strftime("%Y%m%d-%H%M%S")
    run_dir = experiments_dir / "runs" / run_id
    run_dir.mkdir(parents=True, exist_ok=False)
    with open(run_dir / "config.yaml", "w", encoding="utf-8") as handle:
        yaml.safe_dump(config, handle, sort_keys=False)

    rows = []
    predictions = {split: {} for split in splits}
    fitted = {}

    def evaluate(name: str, seed: int | None, predict, train_seconds: float | None) -> None:
        for split in splits:
            predicted = predict(data[split])
            if seed is None or seed == config["seeds"][0]:
                predictions[split][name] = predicted
            rows.append({"Split": split, "Model": name, "Seed": seed,
                         **score(data[split][TARGET_COLUMN], predicted), "TrainSeconds": train_seconds})

    # Naive benchmarks reuse past demand directly and need no fitting.
    # They always use the demand lags, even if an ablation drops them from the models.
    for name, lag in BENCHMARKS.items():
        evaluate(name, None, lambda frame, lag=lag: frame[f"DemandLag_{lag}"].to_numpy(), None)

    # Ridge is deterministic, so a single fit represents every seed.
    ridge = Pipeline([("scale", StandardScaler()), ("ridge", Ridge(**config["models"]["ridge"]))])
    start = time.perf_counter()
    ridge.fit(x_train, y_train, **({"ridge__sample_weight": weights} if weights is not None else {}))
    fitted["Ridge"] = ridge
    evaluate("Ridge", None, lambda frame: ridge.predict(frame[features]), time.perf_counter() - start)

    # XGBoost is refit for each seed so run-to-run variability can be reported.
    for seed in config["seeds"]:
        xgb = XGBRegressor(**config["models"]["xgboost"], random_state=seed)
        start = time.perf_counter()
        xgb.fit(x_train, y_train, sample_weight=weights)
        if seed == config["seeds"][0]:
            fitted["XGBoost"] = xgb
        evaluate("XGBoost", seed, lambda frame, xgb=xgb: xgb.predict(frame[features]),
                 time.perf_counter() - start)

    metrics = pd.DataFrame(rows)
    metrics.to_csv(run_dir / "metrics.csv", index=False)

    # Mean ± standard deviation across seeds (SD is blank for single fits).
    summary = (
        metrics.groupby(["Split", "Model"], sort=False)
        .agg(Runs=("MAE_MW", "size"), MAE_mean=("MAE_MW", "mean"), MAE_SD=("MAE_MW", "std"),
             RMSE_mean=("RMSE_MW", "mean"), MAPE_mean=("MAPE_pct", "mean"), Bias_mean=("Bias_MW", "mean"))
        .reset_index()
    )
    summary.to_csv(run_dir / "summary.csv", index=False)
    importance_table(fitted["Ridge"], fitted["XGBoost"], features).to_csv(
        run_dir / "feature_importance.csv", index=False
    )

    # Select Ridge or XGBoost using mean validation MAE only.
    validation = summary[summary["Split"] == "validation"].set_index("Model")
    selected = validation.loc[["Ridge", "XGBoost"], "MAE_mean"].idxmin()
    best_val = validation.loc[selected, "MAE_mean"]
    naive_val = validation.loc["Naive_previous_hour", "MAE_mean"]

    # Save the winning estimator (first seed) with everything prediction needs.
    model_path.parent.mkdir(parents=True, exist_ok=True)
    joblib.dump({
        "model": fitted[selected], "feature_columns": features, "model_name": selected,
        "forecast_horizon_hours": 1, "calendar_timezone": "fixed_EST_UTC-5",
        "target_hour_weather": target_hour_weather, "run_id": run_id, "config": config,
        "train_start_utc": data["train"].index.min().isoformat(),
        "train_end_utc": data["train"].index.max().isoformat(),
    }, model_path)

    # Final mode refreshes the report artifacts in results/ from the test split.
    if final:
        results_dir.mkdir(parents=True, exist_ok=True)
        metrics.to_csv(results_dir / "baseline_table.csv", index=False)
        for split in splits:
            predictions_table(data[split], predictions[split]).to_csv(
                results_dir / f"predictions_{split}.csv", index=False
            )
        discrepancy_analysis(data["test"], predictions["test"][selected], selected, results_dir)

    # Append one row per model and seed to the shared, append-only experiment log.
    commit, dirty = git_state()
    hyperparameters = {"Ridge": config["models"]["ridge"], "XGBoost": config["models"]["xgboost"]}
    log_rows = []
    for (model, seed), group in metrics.groupby(["Model", "Seed"], dropna=False, sort=False):
        by_split = group.set_index("Split")
        entry = {
            "RunID": run_id, "DateUTC": started.isoformat(timespec="seconds"), "Commit": commit, "UncommittedChanges": dirty,
            "Mode": "final" if final else "tune", "Model": model,
            "Seed": "" if pd.isna(seed) else int(seed),
            "Hyperparameters": json.dumps(hyperparameters.get(model, {}), sort_keys=True),
            "TargetHourWeather": target_hour_weather, "DroppedFeatures": ";".join(dropped),
            "RecencyHalfLifeYears": half_life, "NFeatures": len(features),
            "TrainSeconds": by_split["TrainSeconds"].iloc[0], "Note": note,
        }
        for split, prefix in (("validation", "Val"), ("test", "Test")):
            for metric in ("MAE_MW", "RMSE_MW", "MAPE_pct", "Bias_MW"):
                entry[f"{prefix}_{metric}"] = by_split.loc[split, metric] if split in by_split.index else ""
        log_rows.append(entry)
    log_path = experiments_dir / "log.csv"
    pd.DataFrame(log_rows, columns=LOG_COLUMNS).to_csv(
        log_path, mode="a", header=not log_path.exists(), index=False, float_format="%.4f"
    )

    # Display a concise run summary in the terminal.
    print(summary.to_string(index=False, float_format=lambda x: f"{x:.2f}"))
    print(f"\nRun {run_id}: features={len(features)}, dropped={dropped or 'none'}, "
          f"target_hour_weather={target_hour_weather}, recency_half_life_years={half_life}")
    print(f"Selected model: {selected} (smallest mean validation MAE)")
    print(f"5% improvement over last-hour naive achieved: {bool(best_val <= 0.95 * naive_val)}")
    if not final:
        print("Test split NOT scored (tune mode). Use --final only for the agreed final configuration.")
    print(f"Logged to {log_path}; run outputs in {run_dir}")
    return metrics


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--config", type=Path, default=CONFIG_PATH, help="experiment config (default: config.yaml)")
    parser.add_argument("--seeds", type=int, nargs="+", help="override the config's XGBoost seeds")
    parser.add_argument("--final", action="store_true", help="also score the test split and refresh results/")
    parser.add_argument("--note", default="", help="why this run was made; stored in the experiment log")
    return parser.parse_args()


# Only run training when this file is executed directly, not when imported.
if __name__ == "__main__":
    args = parse_args()
    train_and_evaluate(config_path=args.config, seeds=args.seeds, final=args.final, note=args.note)

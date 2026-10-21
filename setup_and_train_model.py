"""Train and evaluate aligned naive, Ridge and XGBoost forecasting models."""

from pathlib import Path

import joblib
import numpy as np
import pandas as pd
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


# Run the complete experiment using one feature set for every model.
# Only training rows fit models; validation MAE selects the winner, while
# the later test period supplies a separate final performance estimate.
def train_and_evaluate(
    processed_dir: Path = PROCESSED_DIR,
    results_dir: Path = RESULTS_DIR,
    model_path: Path = MODEL_PATH,
) -> pd.DataFrame:
    # Regenerate the default split files from the canonical preprocessing logic.
    # For a custom split directory, require all three prepared CSV files.
    if processed_dir == PROCESSED_DIR:
        prepare()
    elif not all((processed_dir / f"{name}.csv").exists() for name in ("train", "validation", "test")):
        raise FileNotFoundError(f"Missing prepared splits in {processed_dir}")
    data = load_splits(processed_dir)
    features = [column for column in data["train"].columns if column != TARGET_COLUMN]
    # Ridge is a regularized linear baseline; scaling puts its inputs
    # on comparable scales. XGBoost learns nonlinear feature interactions
    # and uses a fixed random seed for repeatable training.
    models = {
        "Ridge": Pipeline([("scale", StandardScaler()), ("ridge", Ridge(alpha=1.0))]),
        "XGBoost": XGBRegressor(
            n_estimators=200, learning_rate=0.05, max_depth=5, random_state=SEED,
            n_jobs=4, objective="reg:squarederror",
        ),
    }
    # Fit both learned models only on the earliest 70% training period.
    # Neither validation nor test observations are used to fit them.
    x_train, y_train = data["train"][features], data["train"][TARGET_COLUMN]
    for model in models.values():
        model.fit(x_train, y_train)

    # Create the output folder and gather predictions for the later periods.
    results_dir.mkdir(parents=True, exist_ok=True)
    rows = []
    split_predictions = {}
    # Evaluate simple lag-based forecasts and both learned models on the
    # same target hours, enabling a fair side-by-side comparison.
    for split in ("validation", "test"):
        frame = data[split]
        # A naive model simply reuses historical demand: no fitting needed.
        predictions = {name: frame[f"DemandLag_{lag}"].to_numpy() for name, lag in BENCHMARKS.items()}
        # Apply exactly the same training feature columns to each learned model.
        predictions.update({name: model.predict(frame[features]) for name, model in models.items()})
        split_predictions[split] = predictions
        predictions_table(frame, predictions).to_csv(results_dir / f"predictions_{split}.csv", index=False)
        for name, predicted in predictions.items():
            rows.append({"Split": split, "Model": name, **score(frame[TARGET_COLUMN], predicted)})

    # Save the complete metrics table, including baselines, for both splits.
    metrics = pd.DataFrame(rows)
    metrics.to_csv(results_dir / "baseline_table.csv", index=False)
    # Select Ridge or XGBoost using validation MAE only. Test results are
    # already recorded but are deliberately excluded from model selection.
    selected = (
        metrics[(metrics["Split"] == "validation") & metrics["Model"].isin(models)]
        .sort_values(["MAE_MW", "Model"]).iloc[0]["Model"]
    )
    # Check whether the selected model beats the strongest simple reference
    # (previous-hour naive) by at least 5% on validation MAE.
    best_val = metrics.loc[(metrics["Split"] == "validation") & (metrics["Model"] == selected), "MAE_MW"].iloc[0]
    naive_val = metrics.loc[(metrics["Split"] == "validation") & (metrics["Model"] == "Naive_previous_hour"), "MAE_MW"].iloc[0]
    # Save the winning estimator together with its exact feature order,
    # forecast horizon, and training period for compatible predictions.
    model_path.parent.mkdir(parents=True, exist_ok=True)
    joblib.dump({
        "model": models[selected], "feature_columns": features, "model_name": selected,
        "forecast_horizon_hours": 1, "calendar_timezone": "fixed_EST_UTC-5",
        "train_start_utc": data["train"].index.min().isoformat(),
        "train_end_utc": data["train"].index.max().isoformat(),
    }, model_path)
    # Diagnose the chosen model on test data and save plots and a report.
    discrepancy_analysis(data["test"], split_predictions["test"][selected], selected, results_dir)
    # Display a concise run summary in the terminal.
    print(metrics.to_string(index=False, float_format=lambda x: f"{x:.2f}"))
    print(f"\nSelected model: {selected} (smallest validation MAE)")
    print(f"5% improvement over last-hour naive achieved: {bool(best_val <= 0.95 * naive_val)}")
    print(f"Model: {model_path}; results: {results_dir}")
    return metrics


# Only run training when this file is executed directly, not when imported.
if __name__ == "__main__":
    train_and_evaluate()
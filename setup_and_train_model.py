"""Train, tune, and evaluate aligned naive, Ridge, and XGBoost forecasting models."""

from pathlib import Path
import time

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
RESULTS_DIR = ROOT / "results"
MODEL_PATH = ROOT / "model.joblib"
SEED = 42

# Simple forecasts establish how much value the learned models add.
# Each benchmark predicts demand using its measured value 1, 24, or 168 hours ago.
BENCHMARKS = {
    "Naive_previous_hour": 1,
    "Naive_previous_day": 24,
    "Naive_previous_week": 168,
}

# Each experiment changes ONE hyperparameter from the default setup to isolate its effect.
XGB_EXPERIMENTS = [
    {"name": "XGB_Default", "n_estimators": 200, "learning_rate": 0.05, "max_depth": 5, "subsample": 1.0, "colsample_bytree": 1.0},
    {"name": "XGB_Trees_50", "n_estimators": 50, "learning_rate": 0.05, "max_depth": 5, "subsample": 1.0, "colsample_bytree": 1.0},
    {"name": "XGB_Trees_100", "n_estimators": 100, "learning_rate": 0.05, "max_depth": 5, "subsample": 1.0, "colsample_bytree": 1.0},
    {"name": "XGB_Trees_400", "n_estimators": 400, "learning_rate": 0.05, "max_depth": 5, "subsample": 1.0, "colsample_bytree": 1.0},
    {"name": "XGB_LearningRate_001", "n_estimators": 200, "learning_rate": 0.01, "max_depth": 5, "subsample": 1.0, "colsample_bytree": 1.0},
    {"name": "XGB_LearningRate_010", "n_estimators": 200, "learning_rate": 0.10, "max_depth": 5, "subsample": 1.0, "colsample_bytree": 1.0},
    {"name": "XGB_Depth_3", "n_estimators": 200, "learning_rate": 0.05, "max_depth": 3, "subsample": 1.0, "colsample_bytree": 1.0},
    {"name": "XGB_Depth_7", "n_estimators": 200, "learning_rate": 0.05, "max_depth": 7, "subsample": 1.0, "colsample_bytree": 1.0},
    {"name": "XGB_Subsample_08", "n_estimators": 200, "learning_rate": 0.05, "max_depth": 5, "subsample": 0.8, "colsample_bytree": 1.0},
    {"name": "XGB_FeatureSample_08", "n_estimators": 200, "learning_rate": 0.05, "max_depth": 5, "subsample": 1.0, "colsample_bytree": 0.8},
]


def load_splits(directory: Path = PROCESSED_DIR) -> dict[str, pd.DataFrame]:
    """Load chronological datasets produced by prepare_features.py and validate integrity."""
    splits = {}
    for name in ("train", "validation", "test"):
        path = directory / f"{name}.csv"
        frame = pd.read_csv(path, parse_dates=[TIMESTAMP_COLUMN]).set_index(TIMESTAMP_COLUMN)
        if frame.empty or frame.isna().any().any() or TARGET_COLUMN not in frame.columns:
            raise ValueError(f"Invalid {name} dataset: {path}")
        if not frame.index.is_monotonic_increasing or frame.index.has_duplicates:
            raise ValueError(f"Invalid time ordering in {name} dataset")
        if frame.index.tz is None:
            raise ValueError("Expected timezone-aware UTC timestamps")
        splits[name] = frame

    if any(list(frame.columns) != list(splits["train"].columns) for frame in splits.values()):
        raise ValueError("Feature schemas differ across train/validation/test")
    if not (splits["train"].index.max() < splits["validation"].index.min() < splits["test"].index.min()):
        raise ValueError("Training, validation and test periods overlap")

    features = [column for column in splits["train"].columns if column != TARGET_COLUMN]
    if not all(f"DemandLag_{lag}" in features for lag in (1, 24, 168)):
        raise ValueError("Required aligned naive lag features are missing")
    if not all(pd.api.types.is_numeric_dtype(splits["train"][col]) for col in features):
        raise ValueError("All model features must be numeric")
    return splits


def score(actual: pd.Series, predicted: np.ndarray) -> dict[str, float]:
    """Evaluate predictions with identical metrics and error sign conventions."""
    actual_values = np.asarray(actual, dtype=float)
    predicted_values = np.asarray(predicted, dtype=float)

    if actual_values.shape != predicted_values.shape or not np.isfinite(predicted_values).all():
        raise ValueError("Predictions must be finite and match the target shape")
    if (actual_values <= 0).any():
        raise ValueError("MAPE requires strictly positive demand observations")

    error = predicted_values - actual_values
    return {
        "MAE_MW": float(mean_absolute_error(actual_values, predicted_values)),
        "RMSE_MW": float(np.sqrt(mean_squared_error(actual_values, predicted_values))),
        "MAPE_pct": float(np.mean(np.abs(error / actual_values)) * 100),
        "Bias_MW": float(np.mean(error)),
        "N": int(len(actual_values)),
    }


def predictions_table(frame: pd.DataFrame, predictions: dict[str, np.ndarray]) -> pd.DataFrame:
    """Save individual forecasts alongside actual demand."""
    result = pd.DataFrame({TIMESTAMP_COLUMN: frame.index, "Actual_MW": frame[TARGET_COLUMN].to_numpy()})
    for name, values in predictions.items():
        result[f"Predicted_{name}"] = np.asarray(values)
    return result


def save_feature_importance(model, features: list[str], model_name: str, results_dir: Path) -> None:
    """Export feature importances (or standardized coefficients for Ridge) for the winning model."""
    if hasattr(model, "feature_importances_"):
        importance_df = pd.DataFrame({
            "Feature": features,
            "Importance": model.feature_importances_,
        }).sort_values("Importance", ascending=False)
    elif hasattr(model, "named_steps") and "ridge" in model.named_steps:
        importance_df = pd.DataFrame({
            "Feature": features,
            "Abs_Coefficient": np.abs(model.named_steps["ridge"].coef_),
            "Coefficient": model.named_steps["ridge"].coef_,
        }).sort_values("Abs_Coefficient", ascending=False)
    else:
        return

    importance_df.to_csv(results_dir / "selected_model_feature_importance.csv", index=False)
    print(f"\n========== FEATURE IMPORTANCE ({model_name}) ==========")
    print(importance_df.to_string(index=False))


def discrepancy_analysis(test: pd.DataFrame, predicted: np.ndarray, model_name: str, results_dir: Path) -> None:
    """Examine where the selected model struggles on the untouched test period."""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    actual = test[TARGET_COLUMN].to_numpy()
    result = pd.DataFrame({TIMESTAMP_COLUMN: test.index, "Actual_MW": actual, "Predicted_MW": predicted})
    result["Error_MW"] = result["Predicted_MW"] - result["Actual_MW"]
    result["AbsoluteError_MW"] = result["Error_MW"].abs()

    est = pd.DatetimeIndex(result[TIMESTAMP_COLUMN]).tz_convert(FIXED_EST)
    result["EST_Hour"] = est.hour
    result["EST_Month"] = est.month
    result["Demand_Band"] = pd.qcut(
        result["Actual_MW"], q=4, labels=["Q1 lowest", "Q2", "Q3", "Q4 highest"]
    )

    def grouped(column: str, filename: str) -> pd.DataFrame:
        table = (
            result.groupby(column, observed=True)
            .agg(N=("AbsoluteError_MW", "size"), MAE_MW=("AbsoluteError_MW", "mean"), Bias_MW=("Error_MW", "mean"))
            .reset_index()
        )
        table.to_csv(results_dir / filename, index=False)
        return table

    hour = grouped("EST_Hour", "error_by_hour.csv")
    month = grouped("EST_Month", "error_by_month.csv")
    band = grouped("Demand_Band", "error_by_demand_band.csv")
    result.to_csv(results_dir / "test_residuals.csv", index=False)

    fig, ax = plt.subplots(figsize=(9, 4))
    ax.plot(hour["EST_Hour"], hour["MAE_MW"], marker="o")
    ax.set(xlabel="Fixed EST hour", ylabel="Mean absolute error (MW)", title=f"{model_name}: test error by hour")
    ax.grid(alpha=0.2)
    fig.tight_layout()
    fig.savefig(results_dir / "error_by_hour.png", dpi=130)
    plt.close(fig)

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

    worst = result.nlargest(5, "AbsoluteError_MW")[[TIMESTAMP_COLUMN, "Actual_MW", "Predicted_MW", "AbsoluteError_MW"]]
    metrics = score(test[TARGET_COLUMN], predicted)
    worst_rows = [
        f"| {row.TimestampUTC} | {row.Actual_MW:.0f} | {row.Predicted_MW:.1f} | {row.AbsoluteError_MW:.1f} |"
        for row in worst.itertuples(index=False)
    ]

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


def train_and_evaluate(
    processed_dir: Path = PROCESSED_DIR,
    results_dir: Path = RESULTS_DIR,
    model_path: Path = MODEL_PATH,
) -> pd.DataFrame:
    """Run baselines, Ridge, and XGBoost hyperparameter experiments; evaluate and save artifacts."""
    if processed_dir == PROCESSED_DIR:
        prepare()
    elif not all((processed_dir / f"{name}.csv").exists() for name in ("train", "validation", "test")):
        raise FileNotFoundError(f"Missing prepared splits in {processed_dir}")

    data = load_splits(processed_dir)
    features = [column for column in data["train"].columns if column != TARGET_COLUMN]
    x_train, y_train = data["train"][features], data["train"][TARGET_COLUMN]
    x_val, y_val = data["validation"][features], data["validation"][TARGET_COLUMN]

    results_dir.mkdir(parents=True, exist_ok=True)
    trained_models = {}
    training_times = {}
    xgb_experiment_rows = []

    # 1. Train Ridge Baseline
    print("\nTraining Ridge Regression...")
    start_time = time.time()
    ridge_model = Pipeline([("scale", StandardScaler()), ("ridge", Ridge(alpha=1.0))])
    ridge_model.fit(x_train, y_train)
    training_times["Ridge"] = time.time() - start_time
    trained_models["Ridge"] = ridge_model

    # 2. Run XGBoost Hyperparameter Experiments
    print("\nStarting XGBoost hyperparameter experiments...")
    for exp in XGB_EXPERIMENTS:
        exp_name = exp["name"]
        params = {k: v for k, v in exp.items() if k != "name"}

        print(f"Running {exp_name} | Params: {params}")
        model = XGBRegressor(
            **params,
            random_state=SEED,
            objective="reg:squarederror",
            n_jobs=-1,
        )

        start_time = time.time()
        model.fit(
            x_train,
            y_train,
            eval_set=[(x_val, y_val)],
            verbose=False,
        )
        elapsed = time.time() - start_time

        trained_models[exp_name] = model
        training_times[exp_name] = elapsed

        val_metrics = score(y_val, model.predict(x_val))
        xgb_experiment_rows.append({
            "Experiment": exp_name,
            **params,
            **val_metrics,
            "Training_Time_Seconds": elapsed,
        })

    # Save ranked XGBoost hyperparameter experiment log
    xgb_results_df = pd.DataFrame(xgb_experiment_rows).sort_values("MAE_MW").reset_index(drop=True)
    xgb_results_df.to_csv(results_dir / "hyperparameter_experiment_results.csv", index=False)

    print("\n========== XGBOOST HYPERPARAMETER RESULTS (RANKED BY VALIDATION MAE) ==========")
    print(xgb_results_df.to_string(index=False, float_format=lambda x: f"{x:.2f}"))

    # 3. Evaluate all baselines, Ridge, and all XGBoost models across Validation & Test
    rows = []
    split_predictions = {}
    for split in ("validation", "test"):
        frame = data[split]
        predictions = {name: frame[f"DemandLag_{lag}"].to_numpy() for name, lag in BENCHMARKS.items()}
        predictions.update({name: model.predict(frame[features]) for name, model in trained_models.items()})
        split_predictions[split] = predictions

        predictions_table(frame, predictions).to_csv(results_dir / f"predictions_{split}.csv", index=False)
        for name, predicted in predictions.items():
            rows.append({
                "Split": split,
                "Model": name,
                **score(frame[TARGET_COLUMN], predicted),
                "Training_Time_Seconds": training_times.get(name, 0.0),
            })

    metrics = pd.DataFrame(rows)
    metrics.to_csv(results_dir / "baseline_table.csv", index=False)

    # 4. Select best learned model strictly by Validation MAE
    selected = (
        metrics[(metrics["Split"] == "validation") & metrics["Model"].isin(trained_models)]
        .sort_values(["MAE_MW", "Model"])
        .iloc[0]["Model"]
    )
    selected_model = trained_models[selected]

    # Check 5% improvement target against strongest naive baseline (previous-hour)
    best_val_mae = metrics.loc[(metrics["Split"] == "validation") & (metrics["Model"] == selected), "MAE_MW"].iloc[0]
    naive_val_mae = metrics.loc[(metrics["Split"] == "validation") & (metrics["Model"] == "Naive_previous_hour"), "MAE_MW"].iloc[0]
    threshold = 0.95 * naive_val_mae
    passed_target = bool(best_val_mae <= threshold)

    # Save final selected model test metrics separately for reporting
    final_test_metrics = metrics[(metrics["Split"] == "test") & (metrics["Model"] == selected)].copy()
    final_test_metrics.insert(1, "Validation_MAE_MW", best_val_mae)
    final_test_metrics.to_csv(results_dir / "final_model_test_results.csv", index=False)

    # Save winning model artifact
    model_path.parent.mkdir(parents=True, exist_ok=True)
    joblib.dump({
        "model": selected_model,
        "feature_columns": features,
        "model_name": selected,
        "forecast_horizon_hours": 1,
        "calendar_timezone": "fixed_EST_UTC-5",
        "train_start_utc": data["train"].index.min().isoformat(),
        "train_end_utc": data["train"].index.max().isoformat(),
    }, model_path)

    # Export Feature Importance & Discrepancy Analysis for the winning model
    save_feature_importance(selected_model, features, selected, results_dir)
    discrepancy_analysis(data["test"], split_predictions["test"][selected], selected, results_dir)

    # Terminal Summary
    print("\n========== FULL VALIDATION & TEST METRICS ==========")
    print(metrics.to_string(index=False, float_format=lambda x: f"{x:.2f}"))
    print(f"\nSelected model: {selected} (Validation MAE: {best_val_mae:.2f} MW)")
    print(f"Target threshold (5% below Naive_previous_hour): <= {threshold:.2f} MW")
    print(f"5% improvement target achieved: {passed_target}")
    print(f"Model saved to: {model_path} | Results saved to: {results_dir}")

    return metrics


if __name__ == "__main__":
    train_and_evaluate()
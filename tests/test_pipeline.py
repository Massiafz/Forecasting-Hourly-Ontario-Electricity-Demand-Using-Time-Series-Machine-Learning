"""
Test the reliability of the Ontario electricity demand forecasting pipeline.

These tests verify that:
1. Historical demand and weather features are correctly aligned.
2. Future information does not leak into model inputs.
3. Missing hourly observations are handled correctly.
4. Predictions can be generated without knowing the target-hour demand.
5. Invalid source data is rejected.
6. Evaluation metrics are calculated correctly.
7. Training, validation, and test datasets are chronologically consistent.

Synthetic data is used to verify expected behavior without depending
on the complete historical Ontario electricity dataset.
"""

import numpy as np
import pandas as pd
import pytest

from prepare_features import (
    TARGET_COLUMN,
    TIMESTAMP_COLUMN,
    build_features,
    load_source
)

import yaml

from setup_and_train_model import (
    load_splits,
    recency_weights,
    score,
    select_features,
    train_and_evaluate,
)


# Create a small artificial dataset with predictable electricity demand
# and weather values. This allows us to calculate the expected feature
# values manually and verify that the preprocessing pipeline is correct.
#
# Two regions are sufficient for testing regional weather handling,
# without needing to generate data for all 12 Ontario locations.
def synthetic_source(n_hours: int = 240) -> pd.DataFrame:

    # Generate 240 consecutive hourly timestamps in UTC.
    # This provides enough historical observations to test the
    # longest demand lag of 168 hours (one week).
    timestamps = pd.date_range(
        "2025-01-01T05:00:00Z",
        periods=n_hours,
        freq="h"
    )

    # Assign distinct demand and temperature values to each hour.
    # Demand increases by 3 MW per hour, making the correct lag
    # values easy to calculate and verify.
    #
    # Temperature values also differ between regions, allowing
    # us to detect incorrect regional feature assignments.
    return pd.DataFrame(
        [
            {
                TIMESTAMP_COLUMN: stamp,
                "Region": region,
                TARGET_COLUMN: 12000 + hour * 3,
                "Temperature_C": float(hour + region_index * 1000),
                "Humidity_Pct": 50.0 + region_index,
            }
            for hour, stamp in enumerate(timestamps)
            for region_index, region in enumerate(("Toronto", "Ottawa"))
        ]
    )


# TEST 1: Verify that historical demand and weather features are
# correctly aligned with the hour being predicted.
#
# This test also checks for data leakage by ensuring the model uses
# previous-hour weather rather than weather from the target hour.
def test_lag_alignment_and_no_target_hour_weather():

    # Generate synthetic observations and construct the model features.
    raw = synthetic_source()
    frame = build_features(raw)

    # Select an hour with sufficient historical observations
    # for all three demand lags.
    timestamp = (
        raw[TIMESTAMP_COLUMN].min()
        + pd.Timedelta(hours=200)
    )

    row = frame.loc[timestamp]

    # Verify that the target represents demand at hour 200.
    assert row[TARGET_COLUMN] == 12000 + 200 * 3

    # Confirm that the lag features contain demand from exactly
    # 1, 24, and 168 hours before the target hour.
    #
    # Incorrect alignment could cause the model to learn from
    # observations belonging to the wrong prediction horizon.
    assert row["DemandLag_1"] == 12000 + 199 * 3
    assert row["DemandLag_24"] == 12000 + 176 * 3
    assert row["DemandLag_168"] == 12000 + 32 * 3

    # Verify that Toronto's temperature feature uses the
    # observation from hour 199 rather than hour 200.
    assert row["Temperature_C_Toronto_lag1"] == 199.0

    # Ensure that current-hour weather measurements are excluded.
    # Only lagged weather variables should be available to the model,
    # preventing direct use of weather observed during the target hour.
    assert "Temperature_C_Toronto" not in frame.columns
    assert "Humidity_Pct_Ottawa" not in frame.columns

    # Confirm that the processed timestamps retain timezone information.
    assert frame.index.tz is not None


# TEST 2: Verify that missing timestamps do not create incorrect lags.
#
# Pandas shift() normally moves values by a number of rows.
# Without reconstructing the complete hourly timeline, missing
# observations could cause a 24-row shift to represent 25 hours.
#
# This test ensures the feature pipeline accounts for missing hours
# before calculating historical demand and weather features.
def test_missing_hour_not_used_as_lag():

    # Create the synthetic dataset and deliberately remove
    # one complete hour of observations from both regions.
    raw = synthetic_source()

    missing = (
        raw[TIMESTAMP_COLUMN].min()
        + pd.Timedelta(hours=190)
    )

    raw = raw.loc[
        raw[TIMESTAMP_COLUMN] != missing
    ]

    # Generate features using the dataset with the missing timestamp.
    frame = build_features(raw)

    # The missing hour cannot produce a labelled training example.
    assert missing not in frame.index

    # The following hour must also be excluded because its
    # one-hour demand and weather lags are unavailable.
    assert missing + pd.Timedelta(hours=1) not in frame.index

    # The observation 24 hours later must be excluded because
    # its previous-day demand feature references the missing hour.
    assert missing + pd.Timedelta(hours=24) not in frame.index

    # The timestamp 168 hours later is outside this synthetic
    # dataset's available range and must not appear in the output.
    assert missing + pd.Timedelta(hours=168) not in frame.index

    # Verify that the next available observation after the
    # affected 24-hour lag can still produce valid features.
    #
    # This confirms that one missing hour does not permanently
    # invalidate subsequent observations.
    good = missing + pd.Timedelta(hours=25)

    assert good in frame.index

    # Confirm that its 24-hour lag references the correct
    # historical demand observation.
    assert frame.loc[good, "DemandLag_24"] == (
        12000 + (190 + 1) * 3
    )


# TEST 3: Verify that the pipeline can generate features for a future hour.
#
# During real forecasting, actual demand and weather measurements
# for the target hour are not yet available.
#
# The model must therefore construct its prediction using
# historical observations without requiring a known target value.
def test_next_hour_can_be_built_without_target():

    # Generate synthetic historical data and identify the hour
    # immediately following the last recorded observation.
    raw = synthetic_source()

    next_hour = (
        raw[TIMESTAMP_COLUMN].max()
        + pd.Timedelta(hours=1)
    )

    # Generate features for the unobserved hour.
    # include_unlabelled=True allows a row to be retained
    # even when its actual electricity demand is unknown.
    frame = build_features(
        raw,
        end_timestamp=next_hour,
        include_unlabelled=True
    )

    # Confirm that the future prediction hour exists
    # in the generated feature dataset.
    assert next_hour in frame.index

    # The actual demand for the future hour should be missing,
    # since that observation has not yet occurred.
    assert np.isnan(
        frame.loc[next_hour, TARGET_COLUMN]
    )

    # Verify that the demand lag uses the final available
    # historical electricity demand observation.
    assert frame.loc[next_hour, "DemandLag_1"] == (
        12000 + 239 * 3
    )

    # Verify that the weather lag also uses the most recent
    # historical temperature rather than future weather data.
    assert frame.loc[
        next_hour,
        "Temperature_C_Toronto_lag1"
    ] == 239.0

    # Confirm that timestamps without timezone information
    # are rejected to prevent incorrect temporal alignment.
    with pytest.raises(ValueError, match="timezone-aware"):
        build_features(
            raw,
            end_timestamp=pd.Timestamp("2025-01-11")
        )


# TEST 4: Verify that duplicate regional weather observations are rejected.
#
# Each region should contribute exactly one observation per hour.
# Duplicate records could distort feature generation or indicate
# errors in the original data collection and merging process.
def test_source_validation_rejects_duplicates(tmp_path):

    # Generate a valid synthetic dataset.
    raw = synthetic_source()

    # Deliberately duplicate the first observation to simulate
    # an error in the source dataset.
    doubled = pd.concat(
        [raw, raw.iloc[[0]]],
        ignore_index=True
    )

    # Save the invalid dataset to a temporary CSV file.
    # pytest automatically manages the temporary directory.
    csv = tmp_path / "duplicates.csv"

    doubled.to_csv(csv, index=False)

    # Confirm that load_source() detects the duplicate and
    # raises an error rather than silently processing it.
    #
    # We specify two expected regions because the synthetic
    # dataset contains Toronto and Ottawa only.
    with pytest.raises(ValueError, match="Duplicate"):
        load_source(
            csv,
            expected_regions=2
        )


# TEST 5: Verify that model evaluation metrics are calculated correctly.
#
# Accurate evaluation is essential for comparing naive benchmarks,
# Ridge regression, and XGBoost using the same performance measures.
#
# Known actual and predicted values allow us to manually calculate
# the expected MAE, RMSE, MAPE, and prediction bias.
def test_metrics():

    # Define two actual demand observations and their predictions.
    # The prediction errors are +10 MW and -20 MW.
    actual = pd.Series([100.0, 200.0])
    predicted = np.array([110.0, 180.0])

    # Calculate the metrics using the project's scoring function.
    metrics = score(actual, predicted)

    # MAE: Mean Absolute Error.
    # Average magnitude of prediction errors:
    # (|10| + |-20|) / 2 = 15 MW.
    assert metrics["MAE_MW"] == pytest.approx(15.0)

    # RMSE: Root Mean Squared Error.
    # Larger errors receive greater weight:
    # sqrt((10² + (-20)²) / 2) = sqrt(250).
    assert metrics["RMSE_MW"] == pytest.approx(
        np.sqrt(250.0)
    )

    # MAPE: Mean Absolute Percentage Error.
    # Each absolute error is divided by its corresponding
    # actual demand value before averaging:
    # ((10/100) + (20/200)) / 2 * 100 = 10%.
    assert metrics["MAPE_pct"] == pytest.approx(10.0)

    # Bias: Mean signed prediction error.
    # A negative value indicates average underprediction:
    # (10 + (-20)) / 2 = -5 MW.
    assert metrics["Bias_MW"] == pytest.approx(-5.0)


# TEST 6: Verify that saved training, validation, and test datasets
# can be loaded and maintain chronological consistency.
#
# Time-series forecasting requires observations to remain ordered
# so that model training uses earlier data than model evaluation.
#
# This test also ensures the saved datasets contain the required
# demand lag features and can be processed by the training pipeline.
def test_saved_splits(tmp_path):

    # Generate 30 consecutive hourly timestamps in UTC.
    # These timestamps simulate a small time-series dataset.
    idx = pd.date_range(
        "2025-01-01T05:00:00Z",
        periods=30,
        freq="h"
    )

    # Construct a synthetic feature table containing the target
    # variable and the three historical demand features expected
    # by the forecasting models.
    #
    # The numerical values are artificial because this test
    # focuses on dataset structure rather than feature calculation.
    cols = {
        TARGET_COLUMN: np.arange(30) + 100.0,
        "DemandLag_1": np.arange(30) + 99.0,
        "DemandLag_24": np.arange(30) + 76.0,
        "DemandLag_168": np.arange(30) - 68.0
    }

    frame = pd.DataFrame(
        cols,
        index=idx
    )

    # Name the timestamp index so it matches the CSV format
    # expected by the training pipeline.
    frame.index.name = TIMESTAMP_COLUMN

    # Simulate three chronological datasets:
    # 20 training observations, 5 validation observations,
    # and 5 test observations.
    frame.iloc[:20].to_csv(
        tmp_path / "train.csv"
    )

    frame.iloc[20:25].to_csv(
        tmp_path / "validation.csv"
    )

    frame.iloc[25:].to_csv(
        tmp_path / "test.csv"
    )

    # Load the saved datasets using the same function
    # used during model training and evaluation.
    split = load_splits(tmp_path)

    # Verify that all 20 training observations were loaded.
    assert len(split["train"]) == 20

    # Confirm that the training period ends before the validation
    # period begins, maintaining chronological separation.
    #
    # The load_splits() function also checks that the test
    # period follows validation and that schemas match.
    assert (
        split["train"].index.max()
        < split["validation"].index.min()
    )

    # Check that the target column name is distinct from
    # the names of historical demand lag features.
    assert TARGET_COLUMN not in [
        c
        for c in split["train"].columns
        if c.startswith("DemandLag_")
    ]

# TEST 7: Target-hour weather is opt-in and clearly labelled.
#
# By default the row for target hour t only contains weather from t-1.
# With target_hour_weather=True, weather observed during hour t is added
# under a "_targethour" suffix (a stand-in for a perfect weather forecast).
def test_target_hour_weather_is_opt_in():
    raw = synthetic_source()
    timestamp = raw[TIMESTAMP_COLUMN].min() + pd.Timedelta(hours=200)

    default = build_features(raw)
    assert not any(c.endswith("_targethour") for c in default.columns)

    frame = build_features(raw, target_hour_weather=True)
    assert frame.loc[timestamp, "Temperature_C_Toronto_targethour"] == 200.0
    assert frame.loc[timestamp, "Temperature_C_Toronto_lag1"] == 199.0
    # Demand lags are unaffected by the weather switch.
    assert frame.loc[timestamp, "DemandLag_1"] == 12000 + 199 * 3


# TEST 8: Ablation feature selection and recency weights.
def test_feature_drop_and_recency_weights():
    columns = ["DemandLag_1", "DemandLag_168", "Humidity_Pct_A_lag1", "Humidity_Pct_B_lag1"]
    kept, dropped = select_features(columns, ["DemandLag_168", "Humidity_Pct_*"])
    assert kept == ["DemandLag_1"]
    assert dropped == ["DemandLag_168", "Humidity_Pct_A_lag1", "Humidity_Pct_B_lag1"]
    # A pattern that matches nothing is treated as a typo.
    with pytest.raises(ValueError, match="match no feature"):
        select_features(columns, ["Demandlag_168"])

    index = pd.DatetimeIndex(["2022-01-01T00:00Z", "2024-01-01T00:00Z"])
    assert recency_weights(index, None) is None
    weights = recency_weights(index, 2.0)
    assert weights[-1] == pytest.approx(1.0)
    assert weights[0] == pytest.approx(0.5, rel=1e-3)


# TEST 9: Tune mode logs validation results and never scores the test split.
def test_tune_mode_does_not_score_test(tmp_path):
    idx = pd.date_range("2025-01-01T05:00:00Z", periods=60, freq="h")
    frame = pd.DataFrame({
        TARGET_COLUMN: np.arange(60) + 100.0,
        "DemandLag_1": np.arange(60) + 99.0,
        "DemandLag_24": np.arange(60) + 76.0,
        "DemandLag_168": np.arange(60) - 68.0,
        "HourOfDay": idx.hour,
    }, index=idx)
    frame.index.name = TIMESTAMP_COLUMN
    data_dir = tmp_path / "data"
    data_dir.mkdir()
    frame.iloc[:40].to_csv(data_dir / "train.csv")
    frame.iloc[40:50].to_csv(data_dir / "validation.csv")
    frame.iloc[50:].to_csv(data_dir / "test.csv")

    config = {
        "seeds": [1, 2],
        "features": {"target_hour_weather": False, "drop": ["HourOfDay"]},
        "training": {"recency_half_life_years": None},
        "models": {"ridge": {"alpha": 1.0},
                   "xgboost": {"n_estimators": 5, "max_depth": 2, "n_jobs": 1}},
    }
    config_path = tmp_path / "config.yaml"
    config_path.write_text(yaml.safe_dump(config))

    metrics = train_and_evaluate(
        config_path=config_path, processed_dir=data_dir, results_dir=tmp_path / "results",
        model_path=tmp_path / "model.joblib", experiments_dir=tmp_path / "experiments",
    )
    assert set(metrics["Split"]) == {"validation"}
    assert not (tmp_path / "results").exists()

    log = pd.read_csv(tmp_path / "experiments" / "log.csv")
    # Three naive benchmarks + Ridge (deterministic) + XGBoost for each of two seeds.
    assert len(log) == 6
    assert log["Mode"].eq("tune").all()
    assert log["Test_MAE_MW"].isna().all()
    assert log["DroppedFeatures"].fillna("").str.contains("HourOfDay").any()

"""
Prepare historical electricity demand and weather data for machine learning.

This script validates the merged IESO and Open-Meteo dataset, generates
features for one-hour-ahead electricity demand forecasting, and divides
the resulting dataset into chronological training, validation, and test sets.

Feature engineering is designed to prevent data leakage by using only
historical demand and weather observations when predicting a target hour.
"""

from datetime import timedelta, timezone
from pathlib import Path

import numpy as np
import pandas as pd


# Define the default locations of the source dataset and processed outputs.
# Paths are relative to this script so they work regardless of the
# directory from which the program is executed.
ROOT = Path(__file__).resolve().parent
SOURCE_FILE = ROOT / "ml_ready_demand_and_weather.csv"
PROCESSED_DIR = ROOT / "processed"

# Define the target variable, timestamp column, and expected regional coverage.
# The source dataset contains weather observations from 12 Ontario locations.
TARGET_COLUMN = "Ontario Demand"
TIMESTAMP_COLUMN = "TimestampUTC"
EXPECTED_REGIONS = 12

# Use demand from 1 hour, 24 hours, and 168 hours (one week) before
# the target hour to capture recent demand and daily/weekly patterns.
DEMAND_LAGS = (1, 24, 168)

# IESO electricity demand data uses fixed Eastern Standard Time (UTC-5)
# throughout the year, including during daylight saving time.
FIXED_EST = timezone(timedelta(hours=-5))


def load_source(
    path: Path = SOURCE_FILE,
    expected_regions: int = EXPECTED_REGIONS
) -> pd.DataFrame:
    """
    Load and validate the merged electricity demand and weather dataset.

    Verify that required columns exist, timestamps are valid, each
    observed hour has complete regional coverage, and numerical
    measurements contain no invalid values.
    """

    # Load the merged dataset containing Ontario electricity demand
    # and hourly weather observations for each Ontario region.
    raw = pd.read_csv(path)

    # Check that all columns required for feature engineering are present.
    # If any are missing, identify them before continuing.
    required = {
        TIMESTAMP_COLUMN,
        "Region",
        TARGET_COLUMN,
        "Temperature_C",
        "Humidity_Pct"
    }

    missing = required.difference(raw.columns)

    if missing:
        raise ValueError(
            f"Missing source columns: {sorted(missing)}"
        )

    # Convert all timestamps to UTC to ensure demand and weather
    # observations use the same timezone.
    raw[TIMESTAMP_COLUMN] = pd.to_datetime(
        raw[TIMESTAMP_COLUMN],
        utc=True,
        errors="raise"
    )

    # Reject missing values in required columns.
    # Missing measurements could produce incomplete feature vectors
    # or cause errors during model training.
    if raw[list(required)].isna().any().any():
        raise ValueError(
            "Source contains missing values in required columns"
        )

    # Ensure each Ontario region has at most one weather observation
    # per timestamp, preventing duplicate records from affecting the merge.
    if raw.duplicated([TIMESTAMP_COLUMN, "Region"]).any():
        raise ValueError(
            "Duplicate (TimestampUTC, Region) observations"
        )

    # Verify that every recorded hour contains observations from
    # all 12 regions and that the dataset contains exactly 12 regions.
    # Missing hours in the overall timeline are handled later.
    coverage = raw.groupby(TIMESTAMP_COLUMN)["Region"].nunique()

    if (
        not coverage.eq(expected_regions).all()
        or raw["Region"].nunique() != expected_regions
    ):
        raise ValueError(
            f"Every observed hour must contain exactly {expected_regions} regions"
        )

    # Ontario demand is a province-wide measurement repeated across
    # regional weather records. Verify that all regions have the same
    # electricity demand value for a given hour.
    if not raw.groupby(TIMESTAMP_COLUMN)[TARGET_COLUMN].nunique().eq(1).all():
        raise ValueError(
            "Inconsistent Ontario demand across regions at the same hour"
        )

    # Relative humidity is expressed as a percentage and must fall
    # between 0 and 100.
    if not raw["Humidity_Pct"].between(0, 100).all():
        raise ValueError(
            "Humidity outside the 0–100% range"
        )

    # Check that electricity demand, temperature, and humidity contain
    # finite numerical values rather than infinity or other invalid values.
    if not np.isfinite(
        raw[
            [TARGET_COLUMN, "Temperature_C", "Humidity_Pct"]
        ].to_numpy(dtype=float)
    ).all():
        raise ValueError(
            "Non-finite demand or weather measurements"
        )

    # Ontario-wide electricity demand should always be positive.
    # Zero or negative values would indicate invalid source data.
    if not raw[TARGET_COLUMN].gt(0).all():
        raise ValueError(
            "Ontario demand must be positive"
        )

    # Return the validated dataset for feature engineering.
    return raw


def build_features(
    raw: pd.DataFrame,
    end_timestamp: pd.Timestamp | None = None,
    include_unlabelled: bool = False,
    target_hour_weather: bool = False,
) -> pd.DataFrame:
    """
    Generate historical demand, weather, and calendar features.

    Each row is indexed by the TARGET hour t (the hour being predicted).
    Features ending in "_lag1" are observed at t-1, i.e. the latest hour
    that has actually happened when the forecast is issued ("now").
    Reconstruct the complete hourly timeline before generating lags to
    ensure they represent actual elapsed hours.

    When include_unlabelled=True, retain rows without known target demand
    so the same feature pipeline can be used for future predictions.

    When target_hour_weather=True, also keep weather observed DURING the
    target hour (columns ending in "_targethour"). That weather has not
    happened yet at forecast time, so this treats observed weather as a
    stand-in for a perfect weather forecast. It is an optimistic, opt-in
    experiment, and such a model cannot forecast a truly unseen hour.
    """

    # Electricity demand is repeated once for every weather region.
    # Keep only one province-wide demand measurement per timestamp.
    demand = (
        raw.drop_duplicates(TIMESTAMP_COLUMN)
        .set_index(TIMESTAMP_COLUMN)[[TARGET_COLUMN]]
    )

    # Convert regional weather observations from long format to wide format.
    # Each hour now contains separate temperature and humidity columns
    # for all 12 Ontario locations.
    weather = raw.pivot(
        index=TIMESTAMP_COLUMN,
        columns="Region",
        values=["Temperature_C", "Humidity_Pct"]
    )

    # Replace the multi-level weather column names with descriptive
    # feature names such as Temperature_C_Toronto.
    weather.columns = [
        f"{variable}_{region.replace(' ', '_')}"
        for variable, region in weather.columns
    ]

    # Combine province-wide electricity demand and regional weather
    # into one hourly dataset, ordered chronologically.
    hourly = demand.join(weather).sort_index()

    # Identify the latest timestamp for which source observations exist.
    latest_observation = hourly.index.max()

    # If a prediction timestamp is specified, verify that it is valid.
    # Historical predictions are allowed, but future predictions are
    # restricted to one hour after the latest available observation.
    if end_timestamp is not None:
        end_timestamp = pd.Timestamp(end_timestamp)

        # Require explicit timezone information to avoid ambiguity
        # between UTC, EST, and EDT.
        if end_timestamp.tzinfo is None:
            raise ValueError(
                "Prediction timestamp must be timezone-aware "
                "(e.g. 2026-10-01T18:00:00Z)"
            )

        # Standardize the prediction timestamp to UTC.
        end_timestamp = end_timestamp.tz_convert("UTC")

        # Prevent forecasting beyond the model's one-hour horizon
        # or requesting timestamps before the dataset begins.
        if (
            end_timestamp < hourly.index.min()
            or end_timestamp > latest_observation + pd.Timedelta(hours=1)
        ):
            raise ValueError(
                "Prediction hour must be historical or exactly one hour "
                "after the latest observation"
            )

        # Ensure the prediction timestamp corresponds to the start
        # of an hourly interval rather than an arbitrary minute.
        if end_timestamp != end_timestamp.floor("h"):
            raise ValueError(
                "Prediction timestamp must begin on an exact hour"
            )

    # Determine the final timestamp of the feature dataset.
    # Extend the timeline by one hour when forecasting the next
    # unobserved hour.
    timeline_end = (
        max(latest_observation, end_timestamp)
        if end_timestamp is not None
        else latest_observation
    )

    # Reconstruct the complete hourly timeline before calculating lags.
    # This ensures that shifting by 24 rows represents exactly 24 hours,
    # even when some timestamps are missing from the source data.
    hourly = hourly.reindex(
        pd.date_range(
            hourly.index.min(),
            timeline_end,
            freq="h",
            tz="UTC"
        )
    )

    hourly.index.name = TIMESTAMP_COLUMN

    # Save the original weather column names before creating lagged
    # versions of those measurements.
    weather_columns = list(weather.columns)

    # Convert timestamps to fixed EST to match IESO's reporting convention.
    # Extract calendar information that helps the model capture
    # daily, weekly, and seasonal electricity demand patterns.
    est = hourly.index.tz_convert(FIXED_EST)

    hourly["HourOfDay"] = est.hour
    hourly["DayOfWeek"] = est.dayofweek
    hourly["Month"] = est.month
    hourly["IsWeekend"] = (est.dayofweek >= 5).astype(int)

    # Generate historical electricity demand features.
    # The model uses demand from one hour, one day, and one week before
    # the target hour to identify short-term and recurring patterns.
    for lag in DEMAND_LAGS:
        hourly[f"DemandLag_{lag}"] = hourly[TARGET_COLUMN].shift(lag)

    # Shift all regional weather measurements back by one hour.
    # This prevents the model from using observed weather from the
    # hour it is attempting to predict, reducing the risk of data leakage.
    for column in weather_columns:
        hourly[f"{column}_lag1"] = hourly[column].shift(1)

    # By default, remove the original target-hour weather measurements so
    # only historical weather is used. The opt-in experiment keeps them,
    # renamed so they are never confused with the "_lag1" columns.
    if target_hour_weather:
        hourly = hourly.rename(
            columns={column: f"{column}_targethour" for column in weather_columns}
        )
    else:
        hourly = hourly.drop(columns=weather_columns)

    # Identify the input features by excluding the electricity demand target.
    feature_columns = [
        column
        for column in hourly
        if column != TARGET_COLUMN
    ]

    # During training, require both the input features and actual demand.
    # During prediction, require only the input features because demand
    # for the forecast hour may not yet be known.
    required_columns = (
        feature_columns
        if include_unlabelled
        else [TARGET_COLUMN, *feature_columns]
    )

    # Remove rows with missing required values.
    # This excludes observations without sufficient historical data
    # while preserving unlabelled forecast hours when requested.
    return hourly.dropna(subset=required_columns).copy()


def prepare(
    input_path: Path = SOURCE_FILE,
    output_dir: Path = PROCESSED_DIR,
    target_hour_weather: bool = False,
) -> dict[str, Path]:
    """
    Prepare and export datasets for machine-learning model development.

    Load and validate the source data, generate leakage-safe features,
    and divide observations chronologically into 70% training,
    15% validation, and 15% testing datasets.

    Save all processed datasets as CSV files and return their paths.
    """

    # Load the merged dataset and generate the complete feature table
    # using the same feature-engineering logic as the prediction pipeline.
    raw = load_source(input_path)
    features = build_features(raw, target_hour_weather=target_hour_weather)

    # Determine the number of usable hourly observations.
    # Ensure enough examples exist to create nonempty datasets.
    n = len(features)

    if n < 7:
        raise ValueError(
            "Insufficient usable observations for the chronological split"
        )

    # Calculate the boundaries for a chronological 70/15/15 split.
    # Unlike random splitting, chronological splitting ensures that
    # training observations occur before validation and test observations.
    train_end = int(n * 0.70)
    validation_end = int(n * 0.85)

    # Create the complete feature dataset and three nonoverlapping
    # chronological subsets for model training and evaluation.
    splits = {
        "hourly_features": features,
        "train": features.iloc[:train_end],
        "validation": features.iloc[train_end:validation_end],
        "test": features.iloc[validation_end:],
    }

    # Create the output directory if it does not already exist.
    # Existing directories are reused without raising an error.
    output_dir.mkdir(parents=True, exist_ok=True)

    # Save each dataset as a CSV file and record its location.
    # The complete feature table is also saved for future analysis.
    outputs = {}

    for name, frame in splits.items():

        # Prevent accidentally exporting an empty dataset.
        if frame.empty:
            raise ValueError(
                f"Empty {name} split"
            )

        outputs[name] = output_dir / f"{name}.csv"
        frame.to_csv(outputs[name])

    # Reconstruct the expected hourly timeline to identify timestamps
    # missing from the original electricity demand and weather dataset.
    full_timeline = pd.date_range(
        raw[TIMESTAMP_COLUMN].min(),
        raw[TIMESTAMP_COLUMN].max(),
        freq="h",
        tz="UTC"
    )

    # Count the number of expected hours without source observations.
    # These gaps can affect lagged features and the number of usable rows.
    missing_count = (
        len(full_timeline)
        - raw[TIMESTAMP_COLUMN].nunique()
    )

    # Display a summary of data completeness, available observations,
    # and the number of examples in each chronological subset.
    print(
        f"Available source hours: "
        f"{raw[TIMESTAMP_COLUMN].nunique():,}; "
        f"absent timestamps: {missing_count}"
    )

    print(
        f"Usable one-hour-ahead examples: {n:,}"
    )

    print(
        f"Train / validation / test: "
        f"{len(splits['train']):,} / "
        f"{len(splits['validation']):,} / "
        f"{len(splits['test']):,}"
    )

    print(
        f"Saved feature datasets in: {output_dir}"
    )

    # Return the saved dataset paths so other scripts can
    # locate the files without hardcoding their locations.
    return outputs


# Execute the complete preprocessing pipeline only when this script
# is run directly. Importing its functions from another script will
# not automatically regenerate the processed datasets.
if __name__ == "__main__":
    prepare()
"""
Generate one-hour-ahead Ontario electricity demand forecasts.

This module loads a previously trained machine learning model and uses
historical demand and weather observations to predict electricity demand.

Features are generated using the same preprocessing functions used
during training to ensure consistency between training and prediction.
"""

from pathlib import Path

import joblib
import pandas as pd

from prepare_features import (
    DEMAND_LAGS,
    SOURCE_FILE,
    TARGET_COLUMN,
    TIMESTAMP_COLUMN,
    build_features,
    load_source,
)

# Define the default location of the saved model.
# Using an absolute path relative to this file ensures the model can be
# located regardless of which directory the program is executed from.
MODEL_PATH = Path(__file__).resolve().parent / "model.joblib"


def load_model(model_path: Path = MODEL_PATH) -> dict:
    """
    Load the trained model and verify that it is compatible
    with the current forecasting pipeline.
    """

    # Load the saved model and its associated training information.
    # The bundle includes the trained model, feature names, forecast
    # horizon, and model type.
    bundle = joblib.load(model_path)

    # Verify that the saved file contains everything required to
    # generate predictions using the same features as training.
    required = {
        "model",
        "feature_columns",
        "forecast_horizon_hours",
        "model_name",
    }

    if not isinstance(bundle, dict) or not required.issubset(bundle):
        raise ValueError(
            "Incompatible model file: retrain with setup_and_train_model.py"
        )

    # Ensure the loaded model was trained to forecast exactly one hour ahead.
    # Other forecasting horizons may require different features and lag values.
    if bundle["forecast_horizon_hours"] != 1:
        raise ValueError(
            "This prediction interface only supports one-hour-ahead models"
        )

    return bundle


def predict(
    timestamp_utc: str | None = None,
    data_path: Path = SOURCE_FILE,
    model_path: Path = MODEL_PATH,
) -> dict:
    """
    Predict Ontario electricity demand for a specified UTC hour.

    If no timestamp is provided, forecast the hour immediately after
    the latest available observation in the dataset.

    Historical timestamps can also be supplied to compare predictions
    against recorded electricity demand.
    """

    # Load the trained model and the historical electricity/weather dataset.
    # Identify the most recent observation available for forecasting.
    bundle = load_model(model_path)
    raw = load_source(data_path)
    latest = raw[TIMESTAMP_COLUMN].max()

    # Determine which hour the model should predict.
    # By default, forecast one hour beyond the latest available observation.
    if timestamp_utc is None:
        target_hour = latest + pd.Timedelta(hours=1)

    else:
        # Convert the user-provided timestamp into a pandas Timestamp.
        target_hour = pd.Timestamp(timestamp_utc)

        # Require timezone information to avoid ambiguity between
        # EST, EDT, and UTC when selecting historical observations.
        if target_hour.tzinfo is None:
            raise ValueError(
                "The target timestamp must specify a timezone, such as Z or +00:00"
            )

        # Standardize the requested timestamp to UTC, matching the dataset.
        target_hour = target_hour.tz_convert("UTC")

    # Identify the earliest historical observation needed for prediction.
    # The model uses electricity demand from 1, 24, and 168 hours earlier,
    # so up to one week of historical data must be available.
    earliest_needed = target_hour - pd.Timedelta(
        hours=max(DEMAND_LAGS)
    )

    # Select only the observations needed to construct the target hour's
    # features, avoiding unnecessary processing of the entire dataset.
    # The selected range also includes the target hour when historical
    # demand is available for comparison.
    raw = raw.loc[
        raw[TIMESTAMP_COLUMN].between(
            earliest_needed,
            min(target_hour, latest)
        )
    ]

    # Generate demand lags, weather variables, and calendar features
    # using the same feature-engineering function used during training.
    # Unlabelled rows are allowed so future hours can be predicted
    # even though their actual electricity demand is not yet known.
    # Models trained with target-hour weather (an optimistic experiment
    # that treats observed weather as a perfect forecast) need weather for
    # the hour being predicted, which does not exist for an unseen hour.
    target_hour_weather = bundle.get("target_hour_weather", False)

    if target_hour_weather and target_hour > latest:
        raise ValueError(
            "This model uses target-hour weather and can only evaluate "
            "historical hours; retrain with target_hour_weather: false "
            "to forecast an unseen hour"
        )

    features = build_features(
        raw,
        end_timestamp=target_hour,
        include_unlabelled=True,
        target_hour_weather=target_hour_weather,
    )

    # Check that the requested target hour has sufficient historical
    # observations to generate all required features.
    # Missing lag values would make the prediction unreliable.
    if target_hour not in features.index:
        raise ValueError(
            "Cannot forecast this hour: one or more required historic lags are missing"
        )

    # Check that the generated dataset contains every feature
    # expected by the trained model.
    missing = sorted(
        set(bundle["feature_columns"]).difference(features.columns)
    )

    if missing:
        raise ValueError(
            f"Dataset is missing features required by the model: {missing}"
        )

    # Select the target hour's features in the exact order used during
    # training. This prevents incorrect predictions caused by mismatched
    # feature names or column ordering.
    row = features.loc[
        [target_hour],
        bundle["feature_columns"]
    ]

    # Pass the feature vector into the trained machine learning model
    # and convert its prediction into a standard Python float.
    prediction = float(
        bundle["model"].predict(row)[0]
    )

    # Retrieve the recorded electricity demand if the target hour is
    # historical. For future forecasts, the actual demand is unavailable.
    observed = features.loc[
        target_hour,
        TARGET_COLUMN
    ]

    # Return the forecast along with useful information about the model,
    # target timestamp, observed demand, and prediction type.
    # This information is used by main.py to display the final results.
    return {
        "target_timestamp_utc": target_hour.isoformat(),
        "prediction_mw": prediction,
        "observed_mw": None if pd.isna(observed) else float(observed),
        "model": bundle["model_name"],
        "type": "next_hour" if target_hour > latest else "historical_example",
        "latest_observation_utc": latest.isoformat(),
    }
"""
Main entry point for the Ontario Electricity Demand Forecasting project.

This script loads a trained machine learning model and predicts Ontario's
electricity demand for a specified hour using historical demand and weather data.

All input features are generated automatically to ensure consistency
between model training and prediction.
"""

import argparse
from pathlib import Path

from model import MODEL_PATH, predict
from prepare_features import SOURCE_FILE


def main() -> None:

    # Set up command-line arguments so users can specify a forecast hour,
    # dataset, or trained model without modifying the source code.
    parser = argparse.ArgumentParser(
        description="Forecast Ontario demand one hour ahead from historical demand and weather"
    )

    # Specify the UTC hour to predict.
    # If omitted, the model forecasts one hour after the latest available observation.
    parser.add_argument(
        "--timestamp-utc",
        help="Optional target hour including timezone, e.g. 2026-10-01T17:00:00Z"
    )

    # Specify the dataset containing historical electricity demand and weather.
    # By default, use the merged dataset defined in prepare_features.py.
    parser.add_argument(
        "--data",
        type=Path,
        default=SOURCE_FILE,
        help="Merged IESO/weather CSV with complete historical records"
    )

    # Specify the location of the trained machine learning model.
    # By default, use the saved model defined in model.py.
    parser.add_argument(
        "--model",
        type=Path,
        default=MODEL_PATH,
        help="Trained model.joblib bundle"
    )

    # Read the command-line arguments provided by the user.
    arguments = parser.parse_args()

    # Generate the required features from historical data, load the trained
    # model, and predict electricity demand for the selected hour.
    # This ensures that prediction uses the same feature engineering as training.
    result = predict(
        timestamp_utc=arguments.timestamp_utc,
        data_path=arguments.data,
        model_path=arguments.model
    )

    # Display the model information, prediction type, forecast timestamp,
    # and predicted electricity demand in megawatts (MW).
    print(f"Model: {result['model']}")
    print(f"Prediction type: {result['type']}")
    print(f"Target hour (UTC): {result['target_timestamp_utc']}")
    print(f"Predicted Ontario demand: {result['prediction_mw']:,.2f} MW")

    # If the predicted hour is included in the historical dataset,
    # display the actual demand so it can be compared with the prediction.
    if result["observed_mw"] is not None:
        print(f"Historical actual demand: {result['observed_mw']:,.2f} MW")

    # Explain an important limitation of the current forecasting approach:
    # weather measurements must already be available when making a prediction.
    print(
        "Data limitation: historical weather observations must be "
        "available at prediction issue time."
    )


# Run the forecasting program only when this file is executed directly.
# This prevents the main() function from running when imported by another script.
if __name__ == "__main__":
    main()
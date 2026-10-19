# This will be the file containing the content needed for the machine learning model

import joblib
import numpy as np
import pandas as pd

# test code for inputting data to model
def predict(timestamp, current_temp, temp_rolling_24h_mean, current_humidity, demand_lag_1, demand_lag_24, demand_lag_168, model_path="model.joblib",):
    model = joblib.load(model_path)

    time = pd.to_datetime(timestamp)
    hour = time.hour
    DOW = time.dayofweek
    is_weekend = int(DOW in [5, 6])

    hour_sin = np.sin(2 * np.pi * hour / 24.0)
    hour_cos = np.cos(2 * np.pi * hour / 24.0)

    feature_dict = {
        "Hour_sin": hour_sin,
        "Hour_cos": hour_cos,
        "DayOfWeek": DOW,
        "Is_Weekend": is_weekend,
        "Temperature_C": current_temp,
        "Temp_squared": current_temp**2,
        "Humidity_Pct": current_humidity,
        "Temp_rolling_24h_mean": temp_rolling_24h_mean,
        "Demand_lag_1": demand_lag_1,
        "Demand_lag_24": demand_lag_24,
        "Demand_lag_168": demand_lag_168,
    }

    X_single = pd.DataFrame([feature_dict])
    predicted_demand = model.predict(X_single)[0]

    return predicted_demand
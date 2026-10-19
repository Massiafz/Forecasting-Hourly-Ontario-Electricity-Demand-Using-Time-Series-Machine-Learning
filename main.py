# User front for predictions
# Allows users to input data to receive predicted outputs

from model import predict


print("=== Ontario Electricity Demand Predictor ===")
print("Please enter the required current and historical values:\n")

try:
    timestamp = input("Timestamp (YYYY-MM-DD HH:MM:SS) [Press Enter for '2026-10-18 20:00:00']: ").strip()
    if not timestamp:
        timestamp = "2026-10-18 20:00:00"

    current_temp = float(input("Current Temperature (C) [ex. 12.5]: "))
    temp_rolling_24h_mean = float(input("24-Hour Mean Temperature (C) [ex. 14.1]: "))
    current_humidity = float(input("Current Humidity (%) [ex. 68.0]: "))
    demand_lag_1 = float(input("Demand 1 hour ago (MW) [ex. 16400]: "))
    demand_lag_24 = float(input("Demand 24 hours ago (MW) [ex. 15800]: "))
    demand_lag_168 = float(input("Demand 168 hours ago (MW) [ex. 16100]: "))

    prediction = predict(
        timestamp=timestamp,
        current_temp=current_temp,
        temp_rolling_24h_mean=temp_rolling_24h_mean,
        current_humidity=current_humidity,
        demand_lag_1=demand_lag_1,
        demand_lag_24=demand_lag_24,
        demand_lag_168=demand_lag_168,
    )

    print("\n" + "==============================================")
    print(f"PREDICTED DEMAND IN AN HOUR: {prediction:,.2f} MW")
    print("==============================================")

except ValueError:
    print(
        "\nInput Error: Please ensure temperature, humidity, and demand values are entered as numbers."
    )
except FileNotFoundError:
    print(
        "\nModel Error: 'model.joblib' was not found in the current directory."
    )

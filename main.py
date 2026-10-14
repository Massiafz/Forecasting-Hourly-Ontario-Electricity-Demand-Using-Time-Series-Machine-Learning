# This is the main file for the pipeline will include the functions to input and output the data the model requests
from datetime import datetime, timedelta
from model import predict
import pandas as pd

def getData(df, date, hour, region):
    d0 = datetime.strptime(date, "%Y-%m-%d")

    def demand_at(date_obj, hour):
        date_str = date_obj.strftime("%Y-%m-%d")
        row = df[(df["Date"] == date_str) & (df["Hour"] == hour) & (df["Region"] == region)]
        if row.empty:
            return None
        return row["Ontario Demand"].values[0]
    
    tDemand = demand_at(d0, hour)

    if hour - 1 >= 0:
        prevDemand = demand_at(d0, hour - 1)
    else:
        prev_day = d0 - timedelta(days=1)
        prevDemand = demand_at(prev_day, 23)

    prev_day_24 = d0 - timedelta(days=1)
    yestDemand = demand_at(prev_day_24, hour)
    return tDemand, prevDemand, yestDemand

print("Loading Data")
df = pd.read_csv(
    "ml_ready_demand_and_weather.csv",
    dtype={
        "Date": str,
        "Hour": int,
        "Market Demand": int,
        "Ontario Demand": int,
        "Region": str,
        "Temperature_C": float,
        "Humidity_Pct": float
    }
)
print("Data Loaded")


date = str(input("Input date (2020-01-01) or 0 for default values: "))
if date == "0":
    predict(df, "2023-04-05", 12, "Toronto", -0.5, 83, 12345, 12483, 12908)
else:
    hour = int(input("Input hour: "))
    region = str(input("Input Location: "))
    temperature = int(input("Input temperature: "))
    humidity = int(input("Input humidity: "))
    tDemand, prevDemand, yestDemand = getData(df,date, hour, region)
    predict(df,date, hour, region, temperature, humidity, tDemand, prevDemand, yestDemand)

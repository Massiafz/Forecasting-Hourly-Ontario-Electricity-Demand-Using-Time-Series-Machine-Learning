import time
import pandas as pd
import requests

locations = {
    # Greater Toronto & Hamilton Area (GTHA)
    "Toronto": {"lat": 43.6532, "lon": -79.3832},
    "Hamilton": {"lat": 43.2557, "lon": -79.8711},
    "Mississauga": {"lat": 43.5890, "lon": -79.6441},
    "Oshawa": {"lat": 43.8971, "lon": -78.8658},
    # Southwestern Ontario
    "Windsor": {"lat": 42.3149, "lon": -83.0364},
    "London": {"lat": 42.9849, "lon": -81.2453},
    "Kitchener": {"lat": 43.4516, "lon": -80.4925},
    # Eastern Ontario
    "Ottawa": {"lat": 45.4215, "lon": -75.6972},
    "Kingston": {"lat": 44.2312, "lon": -76.4860},
    # Central & Northern Ontario
    "Barrie": {"lat": 44.3894, "lon": -79.6903},
    "Sudbury": {"lat": 46.4900, "lon": -80.9900},
    "Thunder Bay": {"lat": 48.3809, "lon": -89.2477},
}

start_date = "2020-01-01"
end_date = "2026-01-01"  # Adjust as needed

all_data = []

print("Starting weather data collection...")

for region, coords in locations.items():
    print(f"Fetching data for {region}...")
    url = (
        f"https://archive-api.open-meteo.com/v1/archive?"
        f"latitude={coords['lat']}&longitude={coords['lon']}&"
        f"start_date={start_date}&end_date={end_date}&"
        f"hourly=temperature_2m,relative_humidity_2m&"
        f"timezone=America%2FToronto"
    )

    try:
        res = requests.get(url)
        res.raise_for_status()  # Check for API errors
        data = res.json()

        df_region = pd.DataFrame(
            {
                "Timestamp": pd.to_datetime(data["hourly"]["time"]),
                "Region": region,
                "Temperature_C": data["hourly"]["temperature_2m"],
                "Humidity_Pct": data["hourly"]["relative_humidity_2m"],
            }
        )

        # Extract Date and Hour
        df_region["Date"] = df_region["Timestamp"].dt.strftime("%Y-%m-%d")
        df_region["Hour"] = df_region["Timestamp"].dt.hour

        # Reorder columns
        df_region = df_region[
            ["Date", "Hour", "Region", "Temperature_C", "Humidity_Pct"]
        ]
        all_data.append(df_region)

        # Brief pause to prevent hitting API rate limits
        time.sleep(0.5)

    except Exception as e:
        print(f"Error fetching data for {region}: {e}")

print("Combining data for all regions...")
final_df = pd.concat(all_data, ignore_index=True)

output_filename = "ontario_weather_2020_present.csv"
print(
    f"Saving {len(final_df):,} rows to '{output_filename}'... (This may take a few seconds)"
)
final_df.to_csv(output_filename, index=False)
print("Data download complete!")
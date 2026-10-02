import datetime
import time
import pandas as pd
import requests

START_DATE = "2020-01-01"
# Automatically sets end date to today
END_DATE = datetime.date.today().strftime("%Y-%m-%d")

# Target Ontario regions with coordinates
LOCATIONS = {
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

# -------------------------------------------------------------------
# STEP 1: FETCH & PROCESS IESO DEMAND DATA
# -------------------------------------------------------------------
print("=== STEP 1: Downloading IESO Hourly Demand Data ===")

current_year = datetime.datetime.now().year
years = range(2020, current_year + 1)
all_demand_data = []

for year in years:
    # URL patterns used by IESO Public Reports
    if year == current_year:
        url = "https://reports-public.ieso.ca/public/Demand/PUB_Demand.csv"
    else:
        url = (
            f"https://reports-public.ieso.ca/public/Demand/PUB_Demand_{year}.csv"
        )

    try:
        print(f"  Fetching IESO demand for {year}...")
        # Skip the 3 metadata lines at the top of IESO CSVs
        df_year = pd.read_csv(url, skiprows=3)

        # Strip whitespace from column headers
        df_year.columns = df_year.columns.str.strip()

        # Keep relevant columns
        df_year = df_year[["Date", "Hour", "Market Demand", "Ontario Demand"]]
        all_demand_data.append(df_year)

    except Exception as e:
        print(f"  Failed to fetch IESO data for {year}: {e}")

df_demand = pd.concat(all_demand_data, ignore_index=True)

# Convert IESO 1-24 hour index to 0-23 to match standard weather timestamps
df_demand["Hour"] = df_demand["Hour"] - 1

# Clean Date format (Ensure YYYY-MM-DD string)
df_demand["Date"] = pd.to_datetime(df_demand["Date"]).dt.strftime("%Y-%m-%d")

print(
    f"Completed IESO Ingestion: {len(df_demand):,} total demand records loaded.\n"
)

# -------------------------------------------------------------------
# STEP 2: FETCH & PROCESS ONTARIO REGIONAL WEATHER DATA
# -------------------------------------------------------------------
print("=== STEP 2: Downloading Open-Meteo Weather Data ===")

all_weather_data = []

for region, coords in LOCATIONS.items():
    print(f"  Fetching weather data for {region}...")
    url = (
        f"https://archive-api.open-meteo.com/v1/archive?"
        f"latitude={coords['lat']}&longitude={coords['lon']}&"
        f"start_date={START_DATE}&end_date={END_DATE}&"
        f"hourly=temperature_2m,relative_humidity_2m&"
        f"timezone=America%2FToronto"
    )

    try:
        res = requests.get(url)
        res.raise_for_status()
        data = res.json()

        df_region = pd.DataFrame(
            {
                "Timestamp": pd.to_datetime(data["hourly"]["time"]),
                "Region": region,
                "Temperature_C": data["hourly"]["temperature_2m"],
                "Humidity_Pct": data["hourly"]["relative_humidity_2m"],
            }
        )

        # Separate into Date and Hour columns
        df_region["Date"] = df_region["Timestamp"].dt.strftime("%Y-%m-%d")
        df_region["Hour"] = df_region["Timestamp"].dt.hour

        # Reorder columns
        df_region = df_region[
            ["Date", "Hour", "Region", "Temperature_C", "Humidity_Pct"]
        ]
        all_weather_data.append(df_region)

        # Brief pause between calls to respect API limits
        time.sleep(0.3)

    except Exception as e:
        print(f"  Failed to fetch weather for {region}: {e}")

df_weather = pd.concat(all_weather_data, ignore_index=True)
print(
    f"Completed Weather Ingestion: {len(df_weather):,} total weather records loaded.\n"
)

# -------------------------------------------------------------------
# STEP 3: MERGE DATASETS & SAVE TO CSV
# -------------------------------------------------------------------
print("=== STEP 3: Merging Demand and Weather Datasets ===")

# Inner merge matches demand records with regional weather records for each Date and Hour
final_df = pd.merge(df_demand, df_weather, on=["Date", "Hour"], how="inner")

output_filename = "ml_ready_demand_and_weather.csv"
print(f"Saving merged dataset to '{output_filename}'...")
final_df.to_csv(output_filename, index=False)

print(
    f"\nSUCCESS! Created '{output_filename}' with {len(final_df):,} total rows."
)
print("\nSample Preview:")
print(final_df.head(10))
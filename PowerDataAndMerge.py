import datetime
import time
import pandas as pd
import requests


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
        raise RuntimeError(
        f"Failed to fetch IESO data for {year}"
    ) from e

df_demand = pd.concat(all_demand_data, ignore_index=True)

# Convert IESO 1-24 hour index to 0-23 (hour-start, fixed EST year-round)
df_demand["Hour"] = df_demand["Hour"] - 1

# Clean Date format (Ensure YYYY-MM-DD string)
df_demand["Date"] = pd.to_datetime(df_demand["Date"]).dt.strftime("%Y-%m-%d")

# IESO hours are fixed EST (UTC-5), even during daylight saving time.
# Convert each hour-start to an unambiguous UTC timestamp for the weather merge.
fixed_est = datetime.timezone(datetime.timedelta(hours=-5))
df_demand["TimestampUTC"] = (
    pd.to_datetime(df_demand["Date"])
    + pd.to_timedelta(df_demand["Hour"], unit="h")
).dt.tz_localize(fixed_est).dt.tz_convert("UTC")

# Check for duplicate demand timestamps
if df_demand["TimestampUTC"].duplicated().any():
    raise ValueError("Duplicate electricity-demand timestamps found!")

# Create the expected hourly timeline
expected_hours = pd.date_range(
    start=df_demand["TimestampUTC"].min(),
    end=df_demand["TimestampUTC"].max(),
    freq="h",
    tz="UTC"
)

# Identify missing hours
missing_hours = expected_hours.difference(
    pd.DatetimeIndex(df_demand["TimestampUTC"])
)

if len(missing_hours) > 0:
    print("WARNING: Missing electricity-demand hours:")
    print(missing_hours)

print(
    f"Completed IESO Ingestion: {len(df_demand):,} total demand records loaded.\n"
)

# -------------------------------------------------------------------
# STEP 2: FETCH & PROCESS ONTARIO REGIONAL WEATHER DATA
# -------------------------------------------------------------------
print("=== STEP 2: Downloading Open-Meteo Weather Data ===")

all_weather_data = []

# Include the UTC date containing the final IESO hour (which may be the next day).
weather_start_date = df_demand["TimestampUTC"].min().strftime("%Y-%m-%d")
weather_end_date = df_demand["TimestampUTC"].max().strftime("%Y-%m-%d")

for region, coords in LOCATIONS.items():
    print(f"  Fetching weather data for {region}...")
    url = (
        f"https://archive-api.open-meteo.com/v1/archive?"
        f"latitude={coords['lat']}&longitude={coords['lon']}&"
        f"start_date={weather_start_date}&end_date={weather_end_date}&"
        f"hourly=temperature_2m,relative_humidity_2m&"
        f"timezone=UTC&timeformat=unixtime"
    )

    try:
        res = requests.get(url)
        res.raise_for_status()
        data = res.json()

        df_region = pd.DataFrame(
            {
                "TimestampUTC": pd.to_datetime(
                    data["hourly"]["time"], unit="s", utc=True
                ),
                "Region": region,
                "Temperature_C": data["hourly"]["temperature_2m"],
                "Humidity_Pct": data["hourly"]["relative_humidity_2m"],
            }
        )

        # Keep UTC timestamps so the merge cannot confuse EST and EDT hours.

        # Reorder columns
        df_region = df_region[
            ["TimestampUTC", "Region", "Temperature_C", "Humidity_Pct"]
        ]
        all_weather_data.append(df_region)
        

        # Brief pause between calls to respect API limits
        time.sleep(0.3)
        
    except Exception as e:
        print(f"  Failed to fetch weather data for {region}: {e}")
        

if len(all_weather_data) != len(LOCATIONS):
    raise ValueError("Weather data is missing for one or more regions.")
    
df_weather = pd.concat(all_weather_data, ignore_index=True)
# Check for duplicate weather observations
if df_weather.duplicated(
    subset=["TimestampUTC", "Region"]
).any():
    raise ValueError("Duplicate weather observations found!")
    
# Check for invalid humidity values
if not df_weather["Humidity_Pct"].between(0, 100).all():
    raise ValueError("Invalid humidity measurements found!")
# Merge electricity and weather data
final_df = pd.merge(
    df_demand,
    df_weather,
    on="TimestampUTC",
    how="inner",
    validate="one_to_many"
)
# Check that every demand hour survived the merge
original_hours = df_demand["TimestampUTC"].nunique()
merged_hours = final_df["TimestampUTC"].nunique()

if original_hours != merged_hours:
    raise ValueError("Demand hours were lost during merging.")

# Check regional coverage
regions_per_hour = final_df.groupby("TimestampUTC")["Region"].nunique()

if not (regions_per_hour == len(LOCATIONS)).all():
    raise ValueError("Some hours have incomplete weather coverage.")

# Check missing values
if final_df.isna().any().any():
    raise ValueError("Missing values detected in merged dataset.")

# Save dataset
final_df.to_csv("ml_ready_demand_and_weather.csv", index=False)

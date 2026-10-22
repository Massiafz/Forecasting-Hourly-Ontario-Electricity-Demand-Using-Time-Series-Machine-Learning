import pandas as pd

# Load predictions
df = pd.read_csv("results/predictions_test.csv")

# Calculate errors
df["Error"] = df["Predicted_Ridge"] - df["Actual_MW"]
df["Absolute_Error"] = df["Error"].abs()

# Convert timestamps to UTC and fixed EST
df["TimestampUTC"] = pd.to_datetime(df["TimestampUTC"], utc=True)
df["EST_Time"] = df["TimestampUTC"].dt.tz_convert("Etc/GMT+5")

# =====================================
# 1. OVERALL ERROR STATISTICS
# =====================================

print("\n=== OVERALL RIDGE REGRESSION ERRORS ===")

print(f"Test MAE: {df['Absolute_Error'].mean():.2f} MW")
print(f"Mean signed error: {df['Error'].mean():.2f} MW")
print(f"90th percentile error: {df['Absolute_Error'].quantile(0.90):.2f} MW")

worst = df.loc[df["Absolute_Error"].idxmax()]

print(f"Largest absolute error: {worst['Absolute_Error']:.2f} MW")
print(f"Date of largest error: {worst['TimestampUTC']}")

# =====================================
# 2. ERRORS BY HOUR
# =====================================

print("\n=== ERRORS BY HOUR (FIXED EST) ===")

df["Hour"] = df["EST_Time"].dt.hour

hourly = df.groupby("Hour")["Absolute_Error"].mean()

print(hourly.round(2).to_string())

print(f"\nWorst hour: {hourly.idxmax():02d}:00 EST")
print(f"Highest hourly MAE: {hourly.max():.2f} MW")

# =====================================
# 3. ERRORS BY MONTH
# =====================================

print("\n=== ERRORS BY MONTH ===")

df["Month"] = df["EST_Time"].dt.month

monthly = df.groupby("Month")["Absolute_Error"].mean()

print(monthly.round(2).to_string())

worst_month = monthly.idxmax()

print(f"\nWorst month: {pd.Timestamp(2026, worst_month, 1).strftime('%B')}")
print(f"Highest monthly MAE: {monthly.max():.2f} MW")

# =====================================
# 4. ERRORS BY DEMAND QUARTILE
# =====================================

print("\n=== ERRORS BY DEMAND QUARTILE ===")

df["Demand_Band"] = pd.qcut(
    df["Actual_MW"],
    q=4,
    labels=[
        "Q1 - Lowest Demand",
        "Q2",
        "Q3",
        "Q4 - Highest Demand"
    ]
)

quartiles = df.groupby(
    "Demand_Band", observed=True
)["Absolute_Error"].mean()

print(quartiles.round(2).to_string())

# =====================================
# 5. SUMMARY
# =====================================

print("\n=== SUMMARY ===")

print(f"Average signed error: {df['Error'].mean():.2f} MW")
print(f"90th percentile error: {df['Absolute_Error'].quantile(0.90):.2f} MW")
print(f"Maximum error: {df['Absolute_Error'].max():.2f} MW")
print(f"Worst hour: {hourly.idxmax():02d}:00 EST")
print(f"Worst month: {pd.Timestamp(2026, worst_month, 1).strftime('%B')}")
print(f"Low-demand MAE: {quartiles.iloc[0]:.2f} MW")
print(f"High-demand MAE: {quartiles.iloc[-1]:.2f} MW")
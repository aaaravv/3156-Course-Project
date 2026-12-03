import os
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns

BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
os.chdir(BASE_DIR)
os.makedirs("figures", exist_ok=True)

print("Loading dataset...")
df = pd.read_csv("data/flights_sample_3m.csv")
print(f"Dataset shape: {df.shape[0]:,} rows, {df.shape[1]} columns\n")

print("Columns & Missing Values:")
missing = df.isnull().sum()
print(missing[missing > 0])

# Exclude cancelled/diverted flights for arrival delay analysis
df_valid = df[(df["CANCELLED"] == 0) & (df["DIVERTED"] == 0)].dropna(subset=["ARR_DELAY"]).copy()
df_valid["IS_DELAYED"] = (df_valid["ARR_DELAY"] > 15).astype(int)

print(f"\nValid (non-cancelled, non-diverted) flights: {len(df_valid):,}")
delay_counts = df_valid["IS_DELAYED"].value_counts(normalize=True) * 100
print(f"On-Time (<= 15 min): {delay_counts[0]:.2f}%")
print(f"Delayed (> 15 min):  {delay_counts[1]:.2f}%")

# 1. Delay Rate by Airline Code
airline_delay = df_valid.groupby("AIRLINE_CODE")["IS_DELAYED"].mean().sort_values(ascending=False) * 100
plt.figure(figsize=(8, 5))
sns.barplot(x=airline_delay.values, y=airline_delay.index, color="#2196F3")
plt.title("Flight Delay Rate (%) by Airline Code")
plt.xlabel("Delay Rate (%)")
plt.ylabel("Airline Code")
plt.tight_layout()
plt.savefig("figures/delay_by_airline_code.png", dpi=150)
plt.close()

# Parse FL_DATE once for date-based features
fl_dates = pd.to_datetime(df_valid["FL_DATE"])

# 2. Delay Rate by Origin (Top 20 highest delay airports with >= 5,000 flights)
origin_counts = df_valid["ORIGIN"].value_counts()
eligible_origins = origin_counts[origin_counts >= 5000].index
origin_delay = (
    df_valid[df_valid["ORIGIN"].isin(eligible_origins)]
    .groupby("ORIGIN")["IS_DELAYED"]
    .mean()
    .nlargest(20)
    * 100
)
plt.figure(figsize=(8, 6))
sns.barplot(x=origin_delay.values, y=origin_delay.index, color="#3F51B5")
plt.title("Top 20 Highest Delay Origin Airports (>= 5,000 Flights)")
plt.xlabel("Delay Rate (%)")
plt.ylabel("Origin Airport")
plt.tight_layout()
plt.savefig("figures/delay_by_origin.png", dpi=150)
plt.close()

# 3. Delay Rate by Scheduled Departure Hour
df_valid["DEP_HOUR"] = (df_valid["CRS_DEP_TIME"] // 100).clip(0, 23)
hour_delay = df_valid.groupby("DEP_HOUR")["IS_DELAYED"].mean() * 100
plt.figure(figsize=(9, 4))
sns.barplot(x=hour_delay.index, y=hour_delay.values, color="#FF9800")
plt.title("Flight Delay Rate (%) by Scheduled Departure Hour")
plt.xlabel("Scheduled Departure Hour (0-23)")
plt.ylabel("Delay Rate (%)")
plt.tight_layout()
plt.savefig("figures/delay_by_departure_hour.png", dpi=150)
plt.close()

# 4. Delay Rate by Day of Week
df_valid["DAY_OF_WEEK"] = fl_dates.dt.dayofweek
day_names = ["Mon", "Tue", "Wed", "Thu", "Fri", "Sat", "Sun"]
dow_delay = df_valid.groupby("DAY_OF_WEEK")["IS_DELAYED"].mean().reindex(range(7)) * 100
plt.figure(figsize=(8, 4))
sns.barplot(x=day_names, y=dow_delay.values, color="#4CAF50")
plt.title("Flight Delay Rate (%) by Day of Week")
plt.xlabel("Day of Week")
plt.ylabel("Delay Rate (%)")
plt.tight_layout()
plt.savefig("figures/delay_by_day_of_week.png", dpi=150)
plt.close()

# 5. Delay Rate by Month
df_valid["MONTH"] = fl_dates.dt.month
month_names = ["Jan", "Feb", "Mar", "Apr", "May", "Jun", "Jul", "Aug", "Sep", "Oct", "Nov", "Dec"]
month_delay = df_valid.groupby("MONTH")["IS_DELAYED"].mean() * 100
plt.figure(figsize=(9, 4))
sns.barplot(x=month_names, y=month_delay.reindex(range(1, 13)).values, color="#009688")
plt.title("Flight Delay Rate (%) by Month")
plt.xlabel("Month")
plt.ylabel("Delay Rate (%)")
plt.tight_layout()
plt.savefig("figures/delay_by_month.png", dpi=150)
plt.close()

# 6. Delay Rate by Destination Airport (Top 20 highest delay airports with >= 5,000 flights)
dest_counts = df_valid["DEST"].value_counts()
eligible_dests = dest_counts[dest_counts >= 5000].index
dest_delay = (
    df_valid[df_valid["DEST"].isin(eligible_dests)]
    .groupby("DEST")["IS_DELAYED"]
    .mean()
    .nlargest(20)
    * 100
)
plt.figure(figsize=(8, 6))
sns.barplot(x=dest_delay.values, y=dest_delay.index, color="#9C27B0")
plt.title("Top 20 Highest Delay Destination Airports (>= 5,000 Flights)")
plt.xlabel("Delay Rate (%)")
plt.ylabel("Destination Airport")
plt.tight_layout()
plt.savefig("figures/delay_by_destination.png", dpi=150)
plt.close()

# 7. Delay Rate by Distance
dist_bins = [0, 250, 500, 1000, 1500, 2000, 2500, float("inf")]
dist_labels = ["<250", "250-500", "500-1000", "1000-1500", "1500-2000", "2000-2500", "2500+"]
df_valid["DIST_BIN"] = pd.cut(df_valid["DISTANCE"], bins=dist_bins, labels=dist_labels, right=False)
dist_delay = df_valid.groupby("DIST_BIN", observed=False)["IS_DELAYED"].mean() * 100
plt.figure(figsize=(8, 4))
sns.barplot(x=dist_delay.index, y=dist_delay.values, color="#F44336")
plt.title("Flight Delay Rate (%) by Distance (miles)")
plt.xlabel("Distance (miles)")
plt.ylabel("Delay Rate (%)")
plt.tight_layout()
plt.savefig("figures/delay_by_distance.png", dpi=150)
plt.close()

print("\nSaved 7 plots to figures/:")
print(" - figures/delay_by_airline_code.png")
print(" - figures/delay_by_origin.png")
print(" - figures/delay_by_departure_hour.png")
print(" - figures/delay_by_day_of_week.png")
print(" - figures/delay_by_month.png")
print(" - figures/delay_by_destination.png")
print(" - figures/delay_by_distance.png")

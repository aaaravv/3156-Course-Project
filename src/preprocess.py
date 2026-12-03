import os
import pandas as pd
from sklearn.model_selection import train_test_split

BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
os.chdir(BASE_DIR)

print("Loading dataset...")
df = pd.read_csv("data/flights_sample_3m.csv")
print(f"Raw shape: {df.shape[0]:,} rows, {df.shape[1]} columns")

# 1. Filter to completed flights
df = df[(df["CANCELLED"] == 0) & (df["DIVERTED"] == 0)].copy()

# 2. Create binary target (arrival delay > 15 minutes)
df = df.dropna(subset=["ARR_DELAY"])
df["IS_DELAYED"] = (df["ARR_DELAY"] > 15).astype(int)

# 3. Engineer pre-flight features
fl_dates = pd.to_datetime(df["FL_DATE"])
df["DEP_HOUR"] = (df["CRS_DEP_TIME"] // 100).clip(0, 23)
df["DAY_OF_WEEK"] = fl_dates.dt.dayofweek
df["MONTH"] = fl_dates.dt.month

# 4. Keep only selected features + target, and drop rows with missing values
features = [
    "AIRLINE_CODE",
    "ORIGIN",
    "DEST",
    "DEP_HOUR",
    "DAY_OF_WEEK",
    "MONTH",
    "DISTANCE",
]
target = "IS_DELAYED"

df_clean = df[features + [target]].dropna().copy()
print(f"Cleaned shape: {df_clean.shape[0]:,} rows, {df_clean.shape[1]} columns")

# 5. Train/test split (80/20, stratified)
train_df, test_df = train_test_split(
    df_clean,
    test_size=0.2,
    random_state=42,
    stratify=df_clean[target],
)

train_df.to_csv("data/train.csv", index=False)
test_df.to_csv("data/test.csv", index=False)

print(f"Saved data/train.csv ({len(train_df):,} rows)")
print(f"Saved data/test.csv  ({len(test_df):,} rows)")

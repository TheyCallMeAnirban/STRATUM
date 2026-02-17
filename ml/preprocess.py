import pandas as pd
import os

RAW_PATH = "ml/data/raw/landslide.csv"
OUT_PATH = "ml/data/processed/landslide_cleaned.csv"

df = pd.read_csv(RAW_PATH)

print("Columns:", df.columns.tolist())
print("Original shape:", df.shape)

# -------------------------
# Drop useless columns
# -------------------------
drop_cols = [
    "source_name",
    "source_link",
    "location_description",
    "storm_name",
    "city/town"
]
df = df.drop(columns=[c for c in drop_cols if c in df.columns])

# -------------------------
# Parse date
# -------------------------
df["date"] = pd.to_datetime(df["date"], format="mixed", errors="coerce")
df = df.dropna(subset=["date"])

df["year"] = df["date"].dt.year
df["month"] = df["date"].dt.month

# -------------------------
# Coordinates
# -------------------------
df["lat"] = pd.to_numeric(df["latitude"], errors="coerce")
df["lon"] = pd.to_numeric(df["longitude"], errors="coerce")
df = df.dropna(subset=["lat","lon"])

# -------------------------
# Numeric cleanup
# -------------------------
df["injuries"] = pd.to_numeric(df["injuries"], errors="coerce").fillna(0)
df["fatalities"] = pd.to_numeric(df["fatalities"], errors="coerce").fillna(0)

# -------------------------
# Fill categorical
# -------------------------
df.fillna({
    "trigger": "unknown",
    "landslide_size": "unknown",
    "country_name": "unknown"
}, inplace=True)

# -------------------------
# Encode categories
# -------------------------
df["trigger_encoded"] = df["trigger"].astype("category").cat.codes
df["size_encoded"] = df["landslide_size"].astype("category").cat.codes

# -------------------------
# Keep final columns
# -------------------------
keep = [
    "year",
    "month",
    "lat",
    "lon",
    "trigger_encoded",
    "size_encoded",
    "injuries",
    "fatalities"
]

df = df[keep]

print("Cleaned shape:", df.shape)
print("Missing values:\n", df.isnull().sum())

# -------------------------
# Save
# -------------------------
os.makedirs("ml/data/processed", exist_ok=True)
df.to_csv(OUT_PATH, index=False)

print("Saved →", OUT_PATH)

import pandas as pd
import numpy as np
import os

CLEAN_PATH = "ml/data/processed/landslide_cleaned.csv"
OUT_PATH = "ml/data/processed/training_data.csv"

df = pd.read_csv(CLEAN_PATH)

print("Loaded cleaned data:", df.shape)

# ---------------------------
# Positive samples
# ---------------------------
df_pos = df.copy()
df_pos["target"] = 1

# ---------------------------
# Create synthetic negatives
# ---------------------------
n_neg = len(df_pos)

neg = df_pos.sample(n=n_neg, replace=True).copy()

# Slightly perturb coordinates
neg["lat"] = neg["lat"] + np.random.normal(0, 0.5, n_neg)
neg["lon"] = neg["lon"] + np.random.normal(0, 0.5, n_neg)

# Randomize month
neg["month"] = np.random.randint(1, 13, n_neg)

# Set injuries/fatalities to 0
neg["injuries"] = 0
neg["fatalities"] = 0

neg["target"] = 0

# ---------------------------
# Combine
# ---------------------------
df_train = pd.concat([df_pos, neg], ignore_index=True)

print("Training dataset shape:", df_train.shape)
print(df_train["target"].value_counts())

# ---------------------------
# Save
# ---------------------------
os.makedirs("ml/data/processed", exist_ok=True)
df_train.to_csv(OUT_PATH, index=False)

print("Saved training dataset →", OUT_PATH)

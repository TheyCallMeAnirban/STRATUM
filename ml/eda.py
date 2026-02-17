import pandas as pd
import matplotlib.pyplot as plt

# load dataset
df = pd.read_csv("ml/data/landslide.csv")

print("\n==== FIRST 5 ROWS ====\n")
print(df.head())

print("\n==== COLUMNS ====\n")
print(df.columns)

print("\n==== DATA INFO ====\n")
print(df.info())

print("\n==== MISSING VALUES ====\n")
print(df.isnull().sum())

print("\n==== BASIC STATS ====\n")
print(df.describe())

# simple plots
df.hist(figsize=(10,8))
plt.show()

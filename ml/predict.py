import joblib
import pandas as pd

MODEL_PATH = "ml/model.pkl"

model = joblib.load(MODEL_PATH)

# Example input (must match training feature order)
sample = pd.DataFrame([{
    "year": 2024,
    "month": 7,
    "lat": 27.5,
    "lon": 88.3,
    "trigger_encoded": 2,
    "size_encoded": 1,
    "injuries": 0,
    "fatalities": 0
}])

pred = model.predict(sample)[0]
prob = model.predict_proba(sample)[0][1]

print("Prediction:", pred)
print("Risk probability:", prob)

import json
import joblib
import pandas as pd

# Load saved models
qoe_model = joblib.load("models/qoe_random_forest_tuned.pkl")
battery_model = joblib.load("models/battery_linear_regression.pkl")

# Load feature column names
with open("models/deployment_metadata.json", "r", encoding="utf-8") as f:
    metadata = json.load(f)

feature_columns = metadata["feature_columns"]

# Read input data
df = pd.read_csv("data/processed/sample_input.csv")

# Keep only the training features
X = df[feature_columns]

# Make predictions
df["Predicted Video Streaming Quality"] = qoe_model.predict(X)
df["Predicted Battery Level (%)"] = battery_model.predict(X)

# Save results
df.to_csv("data/processed/predictions.csv", index=False)

print("Predictions saved to data/processed/predictions.csv")
print(df.head())
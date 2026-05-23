import pandas as pd
import joblib
import os

from sklearn.preprocessing import StandardScaler
from sklearn.ensemble import IsolationForest

os.makedirs(
    "models",
    exist_ok=True
)

data=pd.read_csv(
    "data/processed/features.csv"
)

scaler=StandardScaler()

scaled=scaler.fit_transform(
    data
)

model=IsolationForest(
    n_estimators=300,
    contamination=0.03,
    random_state=42
)

model.fit(
    scaled
)

joblib.dump(
    model,
    "models/insider_model.pkl"
)

joblib.dump(
    scaler,
    "models/scaler.pkl"
)

print("Training completed")
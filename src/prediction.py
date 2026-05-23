import pandas as pd
import joblib


model = joblib.load(
    "models/insider_model.pkl"
)

scaler = joblib.load(
    "models/scaler.pkl"
)


email = pd.read_csv(
    "data/processed/email_features.csv"
)

psycho = pd.read_csv(
    "data/processed/psychometric_features.csv"
)

data = pd.concat(
    [email, psycho],
    axis=1
)


scaled = scaler.transform(
    data
)

prediction = model.predict(
    scaled
)

data["Threat"] = prediction

data["Threat"] = data[
    "Threat"
].replace(
    {
        1:"Normal",
        -1:"Suspicious"
    }
)

print(
    data["Threat"].value_counts()
)
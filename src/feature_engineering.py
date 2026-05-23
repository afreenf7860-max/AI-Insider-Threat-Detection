import pandas as pd
import numpy as np
import os

os.makedirs(
    "data/processed",
    exist_ok=True
)

# Load cleaned datasets
email = pd.read_csv(
    "data/processed/cleaned_email.csv"
)

psycho = pd.read_csv(
    "data/processed/cleaned_psychometric.csv"
)

# Make both datasets same size
rows = min(
    len(email),
    len(psycho)
)

email = email.head(rows)
psycho = psycho.head(rows)

features = pd.DataFrame()


# -----------------------------------------
# 1. Login_Hour
# Detect unusual login times
# -----------------------------------------

email["date"] = pd.to_datetime(
    email["date"]
)

features["Login_Hour"] = (
    email["date"].dt.hour
)


# -----------------------------------------
# 2. File_Download_MB
# Estimate from content size
# Large content → large transfer
# -----------------------------------------

features["File_Download_MB"] = (
    email["content"]
    .astype(str)
    .apply(len)/10
).astype(int)


# -----------------------------------------
# 3. USB_Usage_Count
# Simulate based on attachment activity
# More attachments → higher chance
# -----------------------------------------

features["USB_Usage_Count"] = (
    email["attachments"]*2
    +
    np.random.randint(
        0,
        5,
        rows
    )
)


# -----------------------------------------
# 4. Restricted_Access
# Risk based on psychometric behavior
# -----------------------------------------

features["Restricted_Access"] = np.where(

    psycho["N"] > 35,
    1,
    0

)


# -----------------------------------------
# 5. Email_Count
# Simulate email bursts
# -----------------------------------------

features["Email_Count"] = np.random.randint(
    1,
    50,
    rows
)


# -----------------------------------------
# 6. Failed_Login_Count
# Night logins → higher probability
# -----------------------------------------

features["Failed_Login_Count"] = np.where(

    (features["Login_Hour"] < 6)
    |
    (features["Login_Hour"] > 22),

    np.random.randint(
        3,
        10,
        rows
    ),

    np.random.randint(
        0,
        3,
        rows
    )

)


# -----------------------------------------
# 7. Session_Duration
# Longer sessions = possible risk
# -----------------------------------------

features["Session_Duration"] = np.random.uniform(
    1,
    12,
    rows
)


# -----------------------------------------
# Personality scores
# -----------------------------------------

features["O"] = psycho["O"]
features["C"] = psycho["C"]
features["E"] = psycho["E"]
features["A"] = psycho["A"]
features["N"] = psycho["N"]


# -----------------------------------------
# 8. Risk Score
# Weighted behavior score
# -----------------------------------------

features["Risk_Score"] = (

    features["File_Download_MB"]*0.02
    +

    features["USB_Usage_Count"]*2
    +

    features["Restricted_Access"]*15
    +

    features["Failed_Login_Count"]*4
    +

    features["Session_Duration"]

)


features.to_csv(
    "data/processed/features.csv",
    index=False
)

print("Feature engineering completed")
print(features.head())
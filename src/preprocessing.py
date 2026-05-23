import pandas as pd
import os

os.makedirs("data/processed", exist_ok=True)

email_df = pd.read_csv("data/raw/email.csv")
psycho_df = pd.read_csv("data/raw/psychometric.csv")

email_df = email_df.drop_duplicates().dropna()
psycho_df = psycho_df.drop_duplicates().dropna()

email_df.to_csv(
    "data/processed/cleaned_email.csv",
    index=False
)

psycho_df.to_csv(
    "data/processed/cleaned_psychometric.csv",
    index=False
)

print("Preprocessing completed")
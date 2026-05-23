# AI-Powered Insider Threat Detection System

## Overview
An AI-driven system that analyzes employee behavior and detects suspicious activity using anomaly detection.

## Features

- Detect unusual login behavior
- Identify excessive USB activity
- Detect abnormal email patterns
- Identify large file download behavior
- Risk scoring and anomaly detection
- Interactive Streamlit dashboard

## Technologies Used

- Python
- Pandas
- NumPy
- Scikit-learn
- Streamlit
- Joblib

## Run Project

Install dependencies:

```bash
pip install -r requirements.txt
```

Run:

```bash
python src/preprocessing.py
python src/feature_engineering.py
python src/model_training.py
streamlit run app/streamlit_app.py
```
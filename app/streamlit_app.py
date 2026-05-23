import streamlit as st
import pandas as pd
import joblib

st.set_page_config(
    page_title="AI Insider Threat Detection",
    layout="wide"
)

st.title(
    "AI Insider Threat Detection Dashboard"
)

# Load model
model=joblib.load(
    "models/insider_model.pkl"
)

scaler=joblib.load(
    "models/scaler.pkl"
)

data=pd.read_csv(
    "data/processed/features.csv"
)

scaled=scaler.transform(
    data
)

pred=model.predict(
    scaled
)

data["Threat"]=pred

data["Threat"]=data[
    "Threat"
].replace({
    1:"Normal",
    -1:"Suspicious"
})


# Severity calculation

def severity(score):

    if score>=80:
        return "High"

    elif score>=50:
        return "Medium"

    return "Low"


data["Severity"]=data[
    "Risk_Score"
].apply(
    severity
)


# Metrics

c1,c2,c3,c4=st.columns(4)

with c1:

    st.metric(
        "Normal Users",
        (data["Threat"]=="Normal").sum()
    )

with c2:

    st.metric(
        "Suspicious Users",
        (data["Threat"]=="Suspicious").sum()
    )

with c3:

    st.metric(
        "High Risk Users",
        (data["Severity"]=="High").sum()
    )

with c4:

    st.metric(
        "Average Risk Score",
        round(
            data["Risk_Score"].mean(),
            2
        )
    )


st.subheader(
    "Threat Alerts"
)


alerts=data[
    data["Threat"]=="Suspicious"
]


for index,row in alerts.head(5).iterrows():

    reasons=[]

    if row["Login_Hour"]<6:
        reasons.append(
            "After-hours login"
        )

    if row["USB_Usage_Count"]>10:
        reasons.append(
            "High USB activity"
        )

    if row["File_Download_MB"]>1000:
        reasons.append(
            "Large file download"
        )

    if row["Restricted_Access"]==1:
        reasons.append(
            "Restricted access attempt"
        )

    if row["Failed_Login_Count"]>5:
        reasons.append(
            "Multiple failed logins"
        )

    st.warning(

        f"""
Employee {index}

Severity:
{row['Severity']}

Reasons:
{",".join(reasons)}
"""
    )


st.subheader(
    "Risk Score Trend"
)

st.line_chart(
    data["Risk_Score"]
)


st.subheader(
    "Threat Distribution"
)

st.bar_chart(
    data["Threat"].value_counts()
)


st.subheader(
    "Employee Analysis"
)

st.dataframe(
    data.head(50)
)
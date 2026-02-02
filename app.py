from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score
import streamlit as st
import pandas as pd
from sklearn.ensemble import IsolationForest

# --------------------------------------------------
# APP TITLE
# --------------------------------------------------
st.title("SmartPDS Dashboard")
st.write("AI-Enabled Intelligent Public Distribution System Monitoring")

# --------------------------------------------------
# LOAD DATA
# --------------------------------------------------
data = pd.read_csv("data/pds_data.csv")

st.subheader("📄 PDS Transaction Data")
st.dataframe(data)

# --------------------------------------------------
# RULE-BASED FRAUD DETECTION
# --------------------------------------------------
st.subheader("🚨 Rule-Based Fraud Detection")

# Create fraud flag
data["fraud_flag"] = data["quantity_kg"] > data["monthly_quota"]

fraud_cases = data[data["fraud_flag"] == True]
normal_cases = data[data["fraud_flag"] == False]

st.write("🚨 Suspicious Transactions:", len(fraud_cases))
st.write("✅ Normal Transactions:", len(normal_cases))

st.subheader("🚩 Flagged (Suspicious) Transactions")
st.dataframe(fraud_cases)


st.subheader("📊 Supervised ML Model Training & Accuracy")

# Features & labels
X = data[["quantity_kg", "monthly_quota", "family_size"]]
y = data["fraud_flag"].astype(int)

# Train-test split
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.3, random_state=42
)

# Train model
clf = RandomForestClassifier(n_estimators=100, random_state=42)
clf.fit(X_train, y_train)

# Predictions
y_pred = clf.predict(X_test)

# Accuracy
accuracy = accuracy_score(y_test, y_pred)

st.metric("Model Accuracy (Synthetic Labels)", f"{accuracy*100:.2f}%")


# --------------------------------------------------
# FRAUD SEVERITY SCORING (ADVANCED LOGIC)
# --------------------------------------------------
st.subheader("🚦 Fraud Severity Analysis")

data["fraud_severity"] = (
    (data["quantity_kg"] - data["monthly_quota"]) / data["monthly_quota"]
).clip(lower=0)

def severity_label(score):
    if score == 0:
        return "Normal"
    elif score <= 0.2:
        return "Low"
    elif score <= 0.5:
        return "Medium"
    else:
        return "High"

data["severity_level"] = data["fraud_severity"].apply(severity_label)

st.dataframe(
    data[[
        "ration_card_id",
        "fps_id",
        "quantity_kg",
        "monthly_quota",
        "severity_level"
    ]]
)

# --------------------------------------------------
# ML-BASED ANOMALY DETECTION (ISOLATION FOREST)
# --------------------------------------------------
st.subheader("🤖 AI-Based Anomaly Detection (Isolation Forest)")

features = data[["quantity_kg", "monthly_quota", "family_size"]]

model = IsolationForest(contamination=0.2, random_state=42)
data["ml_anomaly"] = model.fit_predict(features)

data["ml_anomaly"] = data["ml_anomaly"].map({1: "Normal", -1: "Anomaly"})

st.dataframe(
    data[[
        "ration_card_id",
        "fps_id",
        "quantity_kg",
        "monthly_quota",
        "family_size",
        "ml_anomaly"
    ]]
)

# --------------------------------------------------
# COMMODITY-WISE ANALYSIS
# --------------------------------------------------
st.subheader("📦 Commodity-wise Fraud Distribution")

commodity_risk = data.groupby("commodity")["fraud_flag"].sum().reset_index()
commodity_risk.columns = ["Commodity", "Fraud Cases"]

st.bar_chart(commodity_risk.set_index("Commodity"))

# --------------------------------------------------
# TIME-BASED TREND ANALYSIS
# --------------------------------------------------
st.subheader("📅 Fraud Trend Over Time")

data["transaction_date"] = pd.to_datetime(data["transaction_date"])
fraud_trend = data.groupby("transaction_date")["fraud_flag"].sum()

st.line_chart(fraud_trend)

# --------------------------------------------------
# FPS RISK ANALYSIS
# --------------------------------------------------
st.subheader("📍 Fair Price Shop (FPS) Risk Analysis")

fps_risk = data.groupby("fps_id")["fraud_flag"].sum().reset_index()
fps_risk.columns = ["FPS ID", "Suspicious Transactions"]

st.bar_chart(fps_risk.set_index("FPS ID"))

high_risk_fps = fps_risk[fps_risk["Suspicious Transactions"] > 1]

st.subheader("⚠️ High Risk FPS Locations")
st.dataframe(high_risk_fps)

# --------------------------------------------------
# DOWNLOAD REPORT
# --------------------------------------------------
st.download_button(
    "⬇️ Download Fraud Report",
    fraud_cases.to_csv(index=False),
    "fraud_report.csv",
    "text/csv"
)

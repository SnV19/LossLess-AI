import streamlit as st
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
from sklearn.ensemble import IsolationForest
from sklearn.preprocessing import StandardScaler

st.set_page_config(page_title="LossLess AI Dashboard", layout="wide")

st.title("⚡ LossLess AI – Intelligent Grid Monitoring Prototype")
st.markdown("AI-assisted feeder monitoring, transformer risk prediction, and anomaly detection.")

# -------------------------------
# LOAD DATA FROM CSV
# -------------------------------

@st.cache_data
def load_data():
    return pd.read_csv("lossless_ai_dataset.csv")

data = load_data()

# Separate Data
df = data[data["Data Type"] == "Feeder"].copy()
tf = data[data["Data Type"] == "Transformer"].copy()

# Convert numeric columns properly
numeric_cols_feeder = ["Input Energy (kWh)", "Output Energy (kWh)", "Loss %"]
numeric_cols_tf = ["Temperature (°C)", "Load (%)", "Health Score (%)"]

df[numeric_cols_feeder] = df[numeric_cols_feeder].apply(pd.to_numeric, errors='coerce')
tf[numeric_cols_tf] = tf[numeric_cols_tf].apply(pd.to_numeric, errors='coerce')

# -------------------------------
# SECTION 1 – FEEDER MONITORING
# -------------------------------

st.header("📊 Feeder-Level Energy Accounting")

st.dataframe(df[[
    "Feeder ID",
    "Region",
    "Input Energy (kWh)",
    "Output Energy (kWh)",
    "Loss %"
]])

# -------------------------------
# SECTION 2 – AI-BASED ANOMALY DETECTION
# -------------------------------

st.header("🚨 AI-Based Anomaly & Theft Detection")

if not df.empty:

    model = IsolationForest(contamination=0.2, random_state=42)
    df["Anomaly"] = model.fit_predict(df[["Loss %"]])
    df["Anomaly Label"] = df["Anomaly"].map({1: "Normal", -1: "High Risk"})

    st.dataframe(df[[
        "Feeder ID",
        "Region",
        "Loss %",
        "Anomaly Label"
    ]])

    for _, row in df.iterrows():
        if row["Anomaly"] == -1:
            st.error(
                f"⚠ AI Detected High-Risk Feeder – {row['Feeder ID']} "
                f"(Loss: {round(row['Loss %'],2)}%)"
            )

    st.markdown("""
    **AI Model:** Isolation Forest (Unsupervised Anomaly Detection)  
    Detects non-linear deviations in feeder loss distribution patterns.
    """)

# -------------------------------
# SECTION 3 – AI TRANSFORMER RISK PREDICTION
# -------------------------------

st.header("🔋 AI-Based Transformer Health Prediction")

if not tf.empty:

    features = tf[["Temperature (°C)", "Load (%)"]]

    scaler = StandardScaler()
    scaled_features = scaler.fit_transform(features)

    model_tf = IsolationForest(contamination=0.3, random_state=42)
    tf["Risk Flag"] = model_tf.fit_predict(scaled_features)
    tf["Health Status"] = tf["Risk Flag"].map({1: "Stable", -1: "At Risk"})

    st.dataframe(tf[[
        "Transformer ID",
        "Temperature (°C)",
        "Load (%)",
        "Health Status"
    ]])

    for _, row in tf.iterrows():
        if row["Risk Flag"] == -1:
            st.warning(
                f"⚠ AI Predicts Elevated Failure Risk – {row['Transformer ID']}"
            )

    st.markdown("""
    **AI Model:** Isolation Forest with feature scaling  
    Identifies abnormal thermal-load stress behavior.
    """)

# -------------------------------
# SECTION 4 – AI REGIONAL RISK HEATMAP
# -------------------------------

st.header("🌍 AI-Powered Regional Risk Heatmap")

col1, col2, col3 = st.columns([2,1,2])

with col2:
    show_heatmap = st.button("Show AI Risk Heatmap")

if show_heatmap:

    if not df.empty and len(df) >= 4:

        model_heat = IsolationForest(contamination=0.2, random_state=42)
        df["Anomaly_Score"] = model_heat.fit(df[["Loss %"]]).decision_function(df[["Loss %"]])

        # Normalize to 0–100 Risk Scale
        df["AI Risk Score"] = (
            100 * (df["Anomaly_Score"].max() - df["Anomaly_Score"]) /
            (df["Anomaly_Score"].max() - df["Anomaly_Score"].min())
        )

        heatmap_df = df.head(4)
        heatmap_data = heatmap_df["AI Risk Score"].values.reshape(2, 2)

        fig, ax = plt.subplots(figsize=(3.5, 3.5))
        im = ax.imshow(heatmap_data)

        ax.set_xticks([0, 1])
        ax.set_yticks([0, 1])

        ax.set_xticklabels(heatmap_df["Feeder ID"].values[:2])
        ax.set_yticklabels(["Zone 1", "Zone 2"])

        ax.set_xlabel("Feeder ID")
        ax.set_ylabel("Grid Zone")
        ax.set_title("AI Risk Intensity Map (%)", fontsize=10)

        for i in range(2):
            for j in range(2):
                ax.text(
                    j, i,
                    f"{round(heatmap_data[i, j],1)}%",
                    ha="center",
                    va="center",
                    color="white",
                    fontsize=9
                )

        plt.colorbar(im, fraction=0.04, pad=0.04)

        st.pyplot(fig, use_container_width=False)

        st.markdown("""
        Heatmap visualizes normalized AI-derived risk intensity 
        based on anomaly scoring across feeder loss behavior.
        """)

    else:
        st.warning("Not enough feeder data to generate heatmap.")
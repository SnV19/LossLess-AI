# ⚡ LossLess AI -- Intelligent Grid Monitoring Prototype

LossLess AI is designed to demonstrate AI-assisted electricity grid monitoring. The system analyzes feeder
losses and transformer health data to detect anomalies, predict risk, and visualize regional risk patterns using unsupervised machine
learning.

------------------------------------------------------------------------

## 🚀 Features

### 📊 Feeder-Level Energy Accounting

-   Displays input energy, output energy, and calculated loss
    percentage.
-   Helps identify abnormal energy discrepancies.
-   Structured visibility into feeder-level performance.

### 🚨 AI-Based Anomaly & Theft Detection

-   Uses Isolation Forest (Unsupervised ML).
-   Detects abnormal feeder loss patterns without predefined rules.
-   Flags high-risk feeders automatically.
-   Generates real-time alerts for anomalous feeders.

### 🔋 AI-Based Transformer Health Prediction

-   Evaluates transformers based on:
    -   Temperature (°C)
    -   Load (%)
-   Applies feature scaling using StandardScaler.
-   Detects abnormal thermal-load stress behavior.
-   Predicts transformers at elevated failure risk.

### 🌍 Regional Risk Heatmap

-   Converts anomaly scores into a normalized 0--100 AI Risk Scale.
-   Visualizes feeder risk intensity in a grid heatmap.
-   Enables quick identification of high-risk zones.

------------------------------------------------------------------------

## 🧠 AI Models Used

### 1️⃣ Isolation Forest

-   Unsupervised anomaly detection algorithm.
-   Learns normal data distribution.
-   Flags statistical outliers as anomalies.
-   Used for feeder anomaly detection and transformer risk prediction.

### 2️⃣ StandardScaler

-   Normalizes transformer temperature and load values.
-   Ensures balanced feature contribution.

------------------------------------------------------------------------

## 🏗️ Tech Stack

-   Python
-   Streamlit
-   Pandas
-   NumPy
-   Matplotlib
-   Scikit-learn

------------------------------------------------------------------------

## 📂 Dataset

File required: lossless_ai_dataset.csv

### Feeder Data Columns

-   Feeder ID
-   Region
-   Input Energy (kWh)
-   Output Energy (kWh)
-   Loss %

### Transformer Data Columns

-   Transformer ID
-   Temperature (°C)
-   Load (%)
-   Health Score (%)

------------------------------------------------------------------------

## ▶️ How to Run

1.  Install dependencies: pip install streamlit pandas numpy matplotlib
    scikit-learn

2.  Place the dataset file in the project directory.

3.  Run the app: streamlit run app.py

------------------------------------------------------------------------

## 🎯 Project Objective

LossLess AI demonstrates how unsupervised machine learning enhances: -
Energy loss detection - Electricity theft identification - Transformer
risk prediction - Predictive maintenance planning - Smart grid
monitoring

------------------------------------------------------------------------

## 🔮 Future Improvements

-   Multi-feature anomaly detection
-   Time-series forecasting
-   Real-time IoT data integration
-   Scalable smart grid deployment

------------------------------------------------------------------------

## 📌 Disclaimer

This is a prototype built for demonstration and hackathon purposes.
Production deployment would require large-scale historical datasets and
real-time infrastructure.

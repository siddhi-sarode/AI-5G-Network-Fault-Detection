# AI-Based 5G Network Fault Detection & Performance Prediction

An end-to-end Machine Learning system and interactive Streamlit dashboard for real-time 5G cell tower (gNodeB) health monitoring, fault classification, short-term throughput forecasting, and closed-loop automated remediation.

## Key Features
- **6 Core 5G KPIs Monitored:** RSRP (dBm), SINR (dB), Latency (ms), Throughput (Mbps), Packet Loss (%), and Active User Count.
- **Real-Time Fault Classification:** Uses **Random Forest** and **XGBoost** classifiers (benchmarked against SVM) to classify 4 operational states:
  - 🟢 **Normal Operation**
  - 🟡 **Tower Congestion**
  - 🟠 **Signal Interference**
  - 🔴 **Hardware Outage**
- **20-Minute Throughput Forecasting:** Uses a **Random Forest Regressor** with historical time-lag features (`lag_1`, `lag_2`, `lag_3`, `rolling_mean_5`) to project future bandwidth demand.
- **Closed-Loop Automated Remediation:** Triggers self-healing network actions (dynamic traffic steering, antenna electrical tilt adjustment, and adjacent cell failover) upon anomaly detection.

## How to Run Locally
```bash
pip install -r requirements.txt
python engine.py
streamlit run app.py
```

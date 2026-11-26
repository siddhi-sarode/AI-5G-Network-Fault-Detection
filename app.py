import os
import time
import joblib
import numpy as np
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st
from streamlit_autorefresh import st_autorefresh

st.set_page_config(
    page_title="5G Network Live Monitoring & AI Analytics",
    page_icon="📡",
    layout="wide",
)


@st.cache_data
def load_data():
  if os.path.exists("data/5g_telemetry.csv"):
    return pd.read_csv("data/5g_telemetry.csv")
  return None


@st.cache_resource
def load_models():
  classifier, forecaster, comparison = None, None, None
  if os.path.exists("models/fault_classifier.pkl"):
    classifier = joblib.load("models/fault_classifier.pkl")
  if os.path.exists("models/throughput_forecaster.pkl"):
    forecaster = joblib.load("models/throughput_forecaster.pkl")
  if os.path.exists("models/model_comparison.pkl"):
    comparison = joblib.load("models/model_comparison.pkl")
  return classifier, forecaster, comparison


df = load_data()
fault_model, forecast_model, model_comparison = load_models()

st.title("📡 AI-Based 5G Network Live Fault Detection & Forecasting")
st.markdown(
    "Real-time cell tower health monitoring, live anomaly detection, and"
    " predictive analytics."
)

if df is None or fault_model is None or forecast_model is None:
  st.error(
      "❌ Missing required files! Please run `generate_data.py` and `engine.py` first."
  )
  st.stop()

FAULT_LABELS = {
    0: ("Normal Operation", "🟢", "success"),
    1: ("Tower Congestion / Overload", "🟡", "warning"),
    2: ("Signal Degradation / Interference", "🟠", "warning"),
    3: ("Hardware Failure / Outage", "🔴", "error"),
}

# Sidebar Mode Selection
st.sidebar.header("⚙️ Execution Mode")
analysis_mode = st.sidebar.radio(
    "Select Mode:",
    ["🕹️ Manual Simulator", "⚡ Automated Live Stream (Every 2s)"],
)

if analysis_mode == "⚡ Automated Live Stream (Every 2s)":
  # Auto refresh page every 2000 milliseconds (2 seconds)
  count = st_autorefresh(interval=2000, limit=100, key="live_stream_refresh")

  # Generate dynamic live telemetry packet with random variations
  rsrp = round(float(np.random.uniform(-130.0, -75.0)), 2)
  sinr = round(float(np.random.uniform(-5.0, 25.0)), 2)
  latency = round(float(np.random.uniform(8.0, 180.0)), 2)
  throughput = round(float(np.random.uniform(2.0, 950.0)), 2)
  packet_loss = round(float(np.random.uniform(0.0, 15.0)), 2)
  user_count = int(np.random.randint(20, 700))

  st.sidebar.info(f"🔄 Live Telemetry Active | Stream Frame: #{count}")
else:
  st.sidebar.markdown("Adjust sliders to simulate custom telemetry conditions:")
  rsrp = st.sidebar.slider("RSRP Signal Power (dBm)", -140.0, -44.0, -85.0)
  sinr = st.sidebar.slider("SINR Noise Ratio (dB)", -10.0, 30.0, 18.0)
  latency = st.sidebar.slider("Latency (ms)", 5.0, 350.0, 22.0)
  throughput = st.sidebar.slider("Throughput (Mbps)", 0.1, 1000.0, 350.0)
  packet_loss = st.sidebar.slider("Packet Loss (%)", 0.0, 50.0, 0.2)
  user_count = st.sidebar.slider("Active Connected Users", 10, 800, 150)

# Real-Time AI Inference
input_features = np.array(
    [[rsrp, sinr, latency, throughput, packet_loss, user_count]]
)
predicted_class = fault_model.predict(input_features)[0]
status_text, icon, alert_type = FAULT_LABELS.get(
    predicted_class, ("Unknown", "❓", "info")
)

# System Overview Bar
st.subheader("⚡ Live System Overview")
c1, c2, c3, c4 = st.columns(4)
c1.metric("RSRP Signal", f"{rsrp} dBm")
c2.metric("Throughput", f"{throughput} Mbps")
c3.metric("Latency", f"{latency} ms")
c4.metric("Active Users", user_count)

st.write("")
if alert_type == "success":
  st.success(f"### Live Status: {icon} {status_text}")
elif alert_type == "warning":
  st.warning(f"### Live Status Alert: {icon} {status_text}")
else:
  st.error(f"### Critical Live Alert: {icon} {status_text}")

# Navigation Tabs
tab1, tab2, tab3, tab4 = st.tabs([
    "📊 Telemetry Trends",
    "🏢 Cell Tower Monitoring",
    "📈 Throughput Forecast",
    "⚖️ Model Comparison",
])

with tab1:
  st.subheader("Historical Network Telemetry")
  col_l, col_r = st.columns(2)
  with col_l:
    st.plotly_chart(
        px.line(
            df.head(150),
            x="timestamp",
            y="throughput_mbps",
            color="tower_id",
            title="Throughput (Mbps) over Time",
        ),
        use_container_width=True,
    )
  with col_r:
    st.plotly_chart(
        px.line(
            df.head(150),
            x="timestamp",
            y="latency_ms",
            color="tower_id",
            title="Latency (ms) over Time",
        ),
        use_container_width=True,
    )

with tab2:
  st.subheader("Base Station Status Feed")
  st.dataframe(
      df[[
          "timestamp",
          "tower_id",
          "rsrp_dbm",
          "throughput_mbps",
          "latency_ms",
          "fault_label",
      ]].head(20),
      use_container_width=True,
  )

with tab3:
  st.subheader("📈 Predictive Throughput Forecasting (Next 20 Mins)")
  selected_tower = st.selectbox(
      "Select Base Station (Tower):", df["tower_id"].unique()
  )
  tower_df = df[df["tower_id"] == selected_tower].copy()

  recent_history = tower_df.tail(30).reset_index(drop=True)
  forecast_steps = 10
  future_predictions = []
  last_lags = list(recent_history["throughput_mbps"].tail(3).values)

  for step in range(forecast_steps):
    lag1, lag2, lag3 = last_lags[-1], last_lags[-2], last_lags[-3]
    roll_mean = (
        np.mean(last_lags[-5:]) if len(last_lags) >= 5 else np.mean(last_lags)
    )
    feat_vector = np.array(
        [[lag1, lag2, lag3, roll_mean, user_count, rsrp, latency]]
    )
    next_pred = float(forecast_model.predict(feat_vector)[0])
    future_predictions.append(max(0.0, next_pred))
    last_lags.append(next_pred)

  last_time = pd.to_datetime(recent_history["timestamp"].iloc[-1])
  future_timestamps = [
      (last_time + pd.Timedelta(minutes=2 * (i + 1))).strftime("%H:%M:%S")
      for i in range(forecast_steps)
  ]
  hist_times = (
      pd.to_datetime(recent_history["timestamp"]).dt.strftime("%H:%M:%S").tolist()
  )

  fig_forecast = go.Figure()
  fig_forecast.add_trace(
      go.Scatter(
          x=hist_times,
          y=recent_history["throughput_mbps"],
          mode="lines+markers",
          name="Actual Historical Load",
          line=dict(color="#00CC96", width=2),
      )
  )
  fig_forecast.add_trace(
      go.Scatter(
          x=[hist_times[-1]] + future_timestamps,
          y=[recent_history["throughput_mbps"].iloc[-1]] + future_predictions,
          mode="lines+markers",
          name="AI Predicted Load (Future)",
          line=dict(color="#FF6600", width=3, dash="dash"),
      )
  )
  fig_forecast.update_layout(
      title=f"Throughput Load Forecast for {selected_tower}",
      xaxis_title="Time",
      yaxis_title="Throughput (Mbps)",
      legend=dict(x=0, y=1),
  )
  st.plotly_chart(fig_forecast, use_container_width=True)

with tab4:
  st.subheader("⚖️ Algorithm Performance Benchmark")
  if model_comparison:
    comp_df = pd.DataFrame(model_comparison)
    col_metric1, col_metric2 = st.columns([1, 1.5])

    with col_metric1:
      st.write("#### Performance Summary Table")
      st.dataframe(comp_df, hide_index=True, use_container_width=True)

    with col_metric2:
      st.write("#### Metric Comparison Chart")
      df_melted = comp_df.melt(
          id_vars=["Model"],
          value_vars=[
              "Accuracy (%)",
              "Precision (%)",
              "Recall (%)",
              "F1-Score (%)",
          ],
          var_name="Metric",
          value_name="Percentage",
      )
      fig_comp = px.bar(
          df_melted,
          x="Model",
          y="Percentage",
          color="Metric",
          barmode="group",
          text_auto=".1f",
          title="Accuracy, Precision, Recall & F1-Score Comparison",
      )
      fig_comp.update_layout(yaxis_range=[80, 100])
      st.plotly_chart(fig_comp, use_container_width=True)
import os
import joblib
import numpy as np
import pandas as pd
from sklearn.ensemble import (
    GradientBoostingClassifier,
    RandomForestClassifier,
    RandomForestRegressor,
)
from sklearn.metrics import (
    accuracy_score,
    f1_score,
    mean_absolute_error,
    precision_score,
    r2_score,
    recall_score,
)
from sklearn.model_selection import train_test_split
from sklearn.svm import SVC

# Graceful import handling for XGBoost on macOS environments
try:
  from xgboost import XGBClassifier

  HAS_XGBOOST = True
except Exception:
  HAS_XGBOOST = False


def train_and_compare_fault_models(df):
  """Trains Random Forest, XGBoost, and SVM models and saves comparison metrics."""
  feature_cols = [
      "rsrp_dbm",
      "sinr_db",
      "latency_ms",
      "throughput_mbps",
      "packet_loss_pct",
      "user_count",
  ]
  X = df[feature_cols]
  y = df["fault_label"]

  X_train, X_test, y_train, y_test = train_test_split(
      X, y, test_size=0.2, random_state=42, stratify=y
  )

  models = {
      "Random Forest": RandomForestClassifier(
          n_estimators=100, max_depth=10, random_state=42
      ),
      "Support Vector Machine (SVM)": SVC(
          kernel="rbf", C=1.0, probability=True, random_state=42
      ),
  }

  if HAS_XGBOOST:
    models["XGBoost"] = XGBClassifier(
        n_estimators=100,
        learning_rate=0.05,
        max_depth=5,
        random_state=42,
        eval_metric="mlogloss",
    )
  else:
    # High-performance Gradient Boosting fallback if OpenMP is unlinked
    models["XGBoost / Gradient Boosting"] = GradientBoostingClassifier(
        n_estimators=100, learning_rate=0.05, max_depth=5, random_state=42
    )

  results = []
  best_model = None
  best_f1 = -1
  best_model_name = ""

  print("\n--- Training & Evaluating Classifier Models ---")
  for name, model in models.items():
    model.fit(X_train, y_train)
    y_pred = model.predict(X_test)

    acc = accuracy_score(y_test, y_pred)
    prec = precision_score(y_test, y_pred, average="weighted", zero_division=0)
    rec = recall_score(y_test, y_pred, average="weighted", zero_division=0)
    f1 = f1_score(y_test, y_pred, average="weighted", zero_division=0)

    results.append({
        "Model": name,
        "Accuracy (%)": round(acc * 100, 2),
        "Precision (%)": round(prec * 100, 2),
        "Recall (%)": round(rec * 100, 2),
        "F1-Score (%)": round(f1 * 100, 2),
    })

    print(
        f"✓ {name:28s} | Accuracy: {acc * 100:6.2f}% | F1-Score:"
        f" {f1 * 100:6.2f}%"
    )

    if f1 > best_f1:
      best_f1 = f1
      best_model = model
      best_model_name = name

  os.makedirs("models", exist_ok=True)
  joblib.dump(results, "models/model_comparison.pkl")
  joblib.dump(best_model, "models/fault_classifier.pkl")
  print(
      f"\n✓ Saved best model ({best_model_name}) to 'models/fault_classifier.pkl'"
  )
  print("✓ Saved comparison metrics to 'models/model_comparison.pkl'")


def train_throughput_forecasting_model(df):
  """Trains time-series regression model for future throughput load."""
  df_sorted = df.sort_values("timestamp").copy()

  df_sorted["lag_1"] = df_sorted["throughput_mbps"].shift(1)
  df_sorted["lag_2"] = df_sorted["throughput_mbps"].shift(2)
  df_sorted["lag_3"] = df_sorted["throughput_mbps"].shift(3)
  df_sorted["rolling_mean_5"] = (
      df_sorted["throughput_mbps"].shift(1).rolling(5).mean()
  )

  df_forecasting = df_sorted.dropna().copy()

  feature_cols = [
      "lag_1",
      "lag_2",
      "lag_3",
      "rolling_mean_5",
      "user_count",
      "rsrp_dbm",
      "latency_ms",
  ]
  X = df_forecasting[feature_cols]
  y = df_forecasting["throughput_mbps"]

  X_train, X_test, y_train, y_test = train_test_split(
      X, y, test_size=0.2, shuffle=False
  )

  forecaster = RandomForestRegressor(
      n_estimators=100, max_depth=10, random_state=42
  )
  forecaster.fit(X_train, y_train)

  y_pred = forecaster.predict(X_test)
  mae = mean_absolute_error(y_test, y_pred)
  r2 = r2_score(y_test, y_pred)
  print(f"\n--- Forecasting Model Evaluation ---")
  print(f"✓ Throughput Regressor MAE: {mae:.2f} Mbps | R² Score: {r2:.2f}")

  joblib.dump(forecaster, "models/throughput_forecaster.pkl")
  print("✓ Saved 'models/throughput_forecaster.pkl'\n")


if __name__ == "__main__":
  data_path = "data/5g_telemetry.csv"
  if not os.path.exists(data_path):
    raise FileNotFoundError(
        f"Dataset not found at {data_path}. Run generate_data.py first!"
    )

  telemetry_df = pd.read_csv(data_path)
  train_and_compare_fault_models(telemetry_df)
  train_throughput_forecasting_model(telemetry_df)
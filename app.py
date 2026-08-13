import joblib
import numpy as np
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st

st.set_page_config(
    page_title="IoT Industrial Predictive Maintenance Portal",
    page_icon="⚙️",
    layout="wide",
)


@st.cache_data
def load_data():
  try:
    return pd.read_csv("maintenance_data.csv")
  except FileNotFoundError:
    return None


@st.cache_resource
def load_model_payload():
  try:
    return joblib.load("maintenance_model.pkl")
  except FileNotFoundError:
    return None


df = load_data()
payload = load_model_payload()

st.title("⚙️ IoT Industrial Predictive Maintenance & Telemetry Portal")
st.markdown(
    "Real-time equipment diagnostics, failure probability simulation, and"
    " fleet sensor analytics."
)
st.divider()

if df is None or payload is None:
  st.error(
    "⚠️ Missing data or model files. Please run `python train_and_export.py`"
    " to generate `maintenance_data.csv` and `maintenance_model.pkl`."
  )
  st.stop()

model = payload["model"]
feature_cols = payload["feature_columns"]

# Global Sidebar Filters
st.sidebar.header("🔍 Fleet Filters")
selected_types = st.sidebar.multiselect(
    "Select Equipment Type",
    options=df["Equipment_Type"].unique().tolist(),
    default=df["Equipment_Type"].unique().tolist(),
)

service_filter = st.sidebar.slider(
    "Days Since Last Service", 0, 365, (0, 365)
)

filtered_df = df[
    (df["Equipment_Type"].isin(selected_types))
    & (df["Days_Since_Last_Service"].between(service_filter[0], service_filter[1]))
]

# Top KPI Metric Cards
k1, k2, k3, k4 = st.columns(4)
total_units = len(filtered_df)
critical_units = len(filtered_df[filtered_df["Failure_Risk"] == 1])
avg_temp = filtered_df["Temperature_C"].mean() if total_units > 0 else 0
avg_vib = filtered_df["Vibration_MM_S"].mean() if total_units > 0 else 0

k1.metric("Monitored Units", f"{total_units:,}")
k2.metric(
    "High Risk Units", f"{critical_units:,}", delta=f"{critical_units} Flagged"
)
k3.metric("Avg Temperature", f"{avg_temp:.1f} °C")
k4.metric("Avg Vibration", f"{avg_vib:.2f} mm/s")

st.divider()

tab1, tab2, tab3 = st.tabs(
    ["📊 Fleet Health Overview", "🔧 Live Telemetry Simulator", "📁 Batch Analytics & Export"]
)

# TAB 1: FLEET HEALTH OVERVIEW
with tab1:
  col_chart1, col_chart2 = st.columns(2)

  with col_chart1:
    st.subheader("Equipment Failure Risk Distribution")
    risk_counts = (
        filtered_df["Failure_Risk"]
        .map({0: "Healthy", 1: "At Risk"})
        .value_counts()
        .reset_index()
    )
    risk_counts.columns = ["Status", "Count"]

    fig_pie = px.pie(
        risk_counts,
        names="Status",
        values="Count",
        color="Status",
        color_discrete_map={"Healthy": "#00CC96", "At Risk": "#EF553B"},
        hole=0.4,
    )
    fig_pie.update_layout(margin=dict(l=20, r=20, t=30, b=20))
    st.plotly_chart(fig_pie, use_container_width=True)

  with col_chart2:
    st.subheader("Temperature vs. Vibration Anomaly Scatter")
    fig_scatter = px.scatter(
        filtered_df,
        x="Temperature_C",
        y="Vibration_MM_S",
        color=filtered_df["Failure_Risk"].map({0: "Healthy", 1: "High Risk"}),
        size="Operating_Hours",
        hover_data=["Equipment_ID", "Equipment_Type", "RPM"],
        color_discrete_map={"Healthy": "#1F77B4", "High Risk": "#FF4136"},
        labels={
            "Temperature_C": "Temperature (°C)",
            "Vibration_MM_S": "Vibration (mm/s)",
        },
    )
    fig_scatter.update_layout(margin=dict(l=20, r=20, t=30, b=20))
    st.plotly_chart(fig_scatter, use_container_width=True)

  st.subheader("Operating Hours vs. Thermal Stress Profile")
  fig_box = px.box(
      filtered_df,
      x="Equipment_Type",
      y="Operating_Hours",
      color="Failure_Risk",
      points="outliers",
      labels={"Failure_Risk": "Risk Flag"},
  )
  st.plotly_chart(fig_box, use_container_width=True)

# TAB 2: LIVE TELEMETRY SIMULATOR
with tab2:
  sim_left, sim_right = st.columns([1, 2])

  with sim_left:
    st.subheader("Adjust Telemetry Gauges")
    eq_type = st.selectbox(
        "Equipment Category",
        ["CNC Router", "Hydraulic Press", "Conveyor Belt", "Turbine"],
    )
    op_hours = st.slider("Operating Hours", 100, 10000, 5000)
    temp = st.slider("Temperature (°C)", 30.0, 130.0, 85.0)
    vib = st.slider("Vibration (mm/s)", 0.1, 15.0, 4.5)
    press = st.slider("Pressure (PSI)", 50.0, 200.0, 130.0)
    rpm = st.slider("Rotational Speed (RPM)", 500, 5000, 2400)
    days_serv = st.slider("Days Since Service", 1, 365, 120)
    errors = st.slider("30-Day Error Logs", 0, 10, 2)

  with sim_right:
    st.subheader("Real-Time Predictive Risk Diagnostic")

    # Feature engineering for inference input
    input_dict = {col: 0 for col in feature_cols}
    input_dict["Operating_Hours"] = op_hours
    input_dict["Temperature_C"] = temp
    input_dict["Vibration_MM_S"] = vib
    input_dict["Pressure_PSI"] = press
    input_dict["RPM"] = rpm
    input_dict["Days_Since_Last_Service"] = days_serv
    input_dict["Error_Code_Logs_30D"] = errors

    input_dict["Thermal_Stress_Index"] = temp * (op_hours / 1000)
    input_dict["Vibration_Severity"] = vib / (rpm / 1000)
    input_dict["Overdue_Maintenance_Flag"] = 1 if days_serv > 180 else 0

    if f"Equipment_Type_{eq_type}" in input_dict:
      input_dict[f"Equipment_Type_{eq_type}"] = 1

    input_df = pd.DataFrame([input_dict])
    failure_proba = float(model.predict_proba(input_df)[0][1])
    failure_pct = failure_proba * 100

    # Plotly Radial Gauge Indicator
    fig_gauge = go.Figure(
        go.Indicator(
            mode="gauge+number",
            value=failure_pct,
            number={"suffix": "%"},
            title={"text": "Machinery Failure Probability"},
            gauge={
                "axis": {"range": [0, 100]},
                "bar": {
                    "color": (
                        "#FF4136"
                        if failure_pct >= 60
                        else ("#FF851B" if failure_pct >= 30 else "#2ECC40")
                    )
                },
                "steps": [
                    {"range": [0, 30], "color": "#E8F8F5"},
                    {"range": [30, 60], "color": "#FEF9E7"},
                    {"range": [60, 100], "color": "#FDEDEC"},
                ],
            },
        )
    )
    fig_gauge.update_layout(height=260, margin=dict(l=20, r=20, t=30, b=20))
    st.plotly_chart(fig_gauge, use_container_width=True)

    r1, r2, r3 = st.columns(3)
    r1.metric("Predicted Failure Risk", f"{failure_pct:.1f}%")
    r2.metric(
        "Equipment Status",
        (
            "CRITICAL"
            if failure_pct >= 60
            else ("WARNING" if failure_pct >= 30 else "NORMAL")
        ),
    )
    r3.metric(
        "Dispatch Protocol",
        (
            "Emergency Stop"
            if failure_pct >= 60
            else ("Schedule Service" if failure_pct >= 30 else "Routine Monitoring")
        ),
    )

    if failure_pct >= 60:
      st.error(
          "🚨 **CRITICAL ALERT**: High likelihood of mechanical breakdown."
          " Halt operation immediately."
      )
    elif failure_pct >= 30:
      st.warning(
          "⚡ **ELEVATED RISK**: Vibrational or thermal anomalies detected."
          " Schedule maintenance."
      )
    else:
      st.success(
          "✅ **OPERATIONAL**: Telemetry parameters within normal tolerance"
          " thresholds."
      )

# TAB 3: BATCH ANALYTICS & EXPORT
with tab3:
  st.subheader("Batch Fleet Scoring & Report Export")
  uploaded_file = st.file_uploader(
      "Upload Telemetry Batch CSV", type=["csv"], key="batch_uploader"
  )

  if uploaded_file is not None:
    batch_df = pd.read_csv(uploaded_file)
    st.write("Preview of Uploaded Telemetry Batch:")
    st.dataframe(batch_df.head(5), use_container_width=True)

    if st.button("Run Batch Inference", type="primary"):
      processed_rows = []
      for _, row in batch_df.iterrows():
        b_dict = {c: 0 for c in feature_cols}
        b_dict["Operating_Hours"] = row.get("Operating_Hours", 0)
        b_dict["Temperature_C"] = row.get("Temperature_C", 0)
        b_dict["Vibration_MM_S"] = row.get("Vibration_MM_S", 0)
        b_dict["Pressure_PSI"] = row.get("Pressure_PSI", 0)
        b_dict["RPM"] = row.get("RPM", 1000)
        b_dict["Days_Since_Last_Service"] = row.get("Days_Since_Last_Service", 0)
        b_dict["Error_Code_Logs_30D"] = row.get("Error_Code_Logs_30D", 0)

        b_dict["Thermal_Stress_Index"] = b_dict["Temperature_C"] * (
            b_dict["Operating_Hours"] / 1000
        )
        b_dict["Vibration_Severity"] = b_dict["Vibration_MM_S"] / (
            b_dict["RPM"] / 1000
        )
        b_dict["Overdue_Maintenance_Flag"] = (
            1 if b_dict["Days_Since_Last_Service"] > 180 else 0
        )

        eq = row.get("Equipment_Type", "")
        if f"Equipment_Type_{eq}" in b_dict:
          b_dict[f"Equipment_Type_{eq}"] = 1

        processed_rows.append(b_dict)

      b_features = pd.DataFrame(processed_rows)
      probs = model.predict_proba(b_features)[:, 1]

      batch_df["Predicted_Failure_Probability"] = np.round(probs * 100, 2)
      batch_df["Predicted_Risk_Level"] = np.where(
          probs >= 0.60,
          "Critical",
          np.where(probs >= 0.30, "Warning", "Normal"),
      )

      st.success("Batch Inference Complete!")
      st.dataframe(batch_df, use_container_width=True)

      csv_bytes = batch_df.to_csv(index=False).encode("utf-8")
      st.download_button(
          label="📥 Download Scored Fleet Telemetry CSV",
          data=csv_bytes,
          file_name="scored_maintenance_telemetry.csv",
          mime="text/csv",
      )
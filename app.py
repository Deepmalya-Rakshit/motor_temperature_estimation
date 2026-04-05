# import joblib
# import numpy as np
# import pandas as pd
# import plotly.graph_objects as go
# import streamlit as st

# # --- 1. Page Configuration ---
# st.set_page_config(page_title="Motor Thermal Dashboard", page_icon="⚡", layout="wide")


# # --- 2. Load Model ---
# @st.cache_resource
# def load_model():
#     # Ensure 'motor_model.pkl' is in the same folder as this script
#     return joblib.load("motor_model.pkl")


# try:
#     model = load_model()
# except Exception as e:
#     st.error(f"Error loading model: {e}")
#     st.info("Ensure 'motor_model.pkl' is in the same directory as this script.")
#     st.stop()


# # --- 3. Z-Score Based Risk Assessment ---
# # Since your model outputs standardized values (Z-scores):
# # 0.0 = Average, 2.0 = 2 Standard Deviations (High), 3.0 = Critical
# def get_risk_status(z_score):
#     if z_score < 1.0:
#         return "Normal", "success", 20
#     elif z_score < 2.0:
#         return "Caution", "warning", 50
#     elif z_score < 3.0:
#         return "Warning", "warning", 80
#     else:
#         return "Critical", "error", 100


# # --- 4. Sidebar: 14 Base Sensor Inputs ---
# st.sidebar.header("📥 Normalized Telemetry")
# st.sidebar.markdown("Inputs are Standardized (Z-scores, typically -3 to +3)")

# u_q = st.sidebar.slider("Voltage q (u_q)", -3.0, 3.0, 0.0)
# coolant = st.sidebar.slider("Coolant Temp", -3.0, 3.0, 0.0)
# u_d = st.sidebar.slider("Voltage d (u_d)", -3.0, 3.0, 0.0)
# motor_speed = st.sidebar.slider("Motor Speed", -3.0, 3.0, 0.0)
# i_d = st.sidebar.slider("Current d (i_d)", -3.0, 3.0, 0.0)
# i_q = st.sidebar.slider("Current q (i_q)", -3.0, 3.0, 0.0)
# ambient = st.sidebar.slider("Ambient Temp", -3.0, 3.0, 0.0)
# torque = st.sidebar.slider("Torque", -3.0, 3.0, 0.0)
# i_s = st.sidebar.slider("Current s (i_s)", -3.0, 3.0, 0.0)
# u_s = st.sidebar.slider("Voltage s (u_s)", -3.0, 3.0, 0.0)
# S_el = st.sidebar.slider("Apparent Power (S_el)", -3.0, 3.0, 0.0)
# P_el = st.sidebar.slider("Active Power (P_el)", -3.0, 3.0, 0.0)
# i_s_x_w = st.sidebar.slider("Current x Speed (i_s_x_w)", -3.0, 3.0, 0.0)
# S_x_w = st.sidebar.slider("Power x Speed (S_x_w)", -3.0, 3.0, 0.0)

# # --- 5. Main UI ---
# st.title("⚡ EV Motor Thermal Estimation")
# st.markdown("Monitoring internal temperature Z-scores across 70 feature dimensions.")

# # --- 6. Feature Engineering & Prediction ---
# # 1. Map the 14 raw inputs
# raw_features = [
#     u_q,
#     coolant,
#     u_d,
#     motor_speed,
#     i_d,
#     i_q,
#     ambient,
#     torque,
#     i_s,
#     u_s,
#     S_el,
#     P_el,
#     i_s_x_w,
#     S_x_w,
# ]

# # 2. Duplicate to create 70 inputs (14 base + 56 proxy-EWMA)
# full_input_vector = raw_features * 5

# # 3. Exact column names used during your model training
# feature_names = [
#     "u_q",
#     "coolant",
#     "u_d",
#     "motor_speed",
#     "i_d",
#     "i_q",
#     "ambient",
#     "torque",
#     "i_s",
#     "u_s",
#     "S_el",
#     "P_el",
#     "i_s_x_w",
#     "S_x_w",
#     "u_q_ewma_6360",
#     "coolant_ewma_6360",
#     "u_d_ewma_6360",
#     "motor_speed_ewma_6360",
#     "i_d_ewma_6360",
#     "i_q_ewma_6360",
#     "ambient_ewma_6360",
#     "torque_ewma_6360",
#     "i_s_ewma_6360",
#     "u_s_ewma_6360",
#     "S_el_ewma_6360",
#     "P_el_ewma_6360",
#     "i_s_x_w_ewma_6360",
#     "S_x_w_ewma_6360",
#     "u_q_ewma_3360",
#     "coolant_ewma_3360",
#     "u_d_ewma_3360",
#     "motor_speed_ewma_3360",
#     "i_d_ewma_3360",
#     "i_q_ewma_3360",
#     "ambient_ewma_3360",
#     "torque_ewma_3360",
#     "i_s_ewma_3360",
#     "u_s_ewma_3360",
#     "S_el_ewma_3360",
#     "P_el_ewma_3360",
#     "i_s_x_w_ewma_3360",
#     "S_x_w_ewma_3360",
#     "u_q_ewma_1320",
#     "coolant_ewma_1320",
#     "u_d_ewma_1320",
#     "motor_speed_ewma_1320",
#     "i_d_ewma_1320",
#     "i_q_ewma_1320",
#     "ambient_ewma_1320",
#     "torque_ewma_1320",
#     "i_s_ewma_1320",
#     "u_s_ewma_1320",
#     "S_el_ewma_1320",
#     "P_el_ewma_1320",
#     "i_s_x_w_ewma_1320",
#     "S_x_w_ewma_1320",
#     "u_q_ewma_9480",
#     "coolant_ewma_9480",
#     "u_d_ewma_9480",
#     "motor_speed_ewma_9480",
#     "i_d_ewma_9480",
#     "i_q_ewma_9480",
#     "ambient_ewma_9480",
#     "torque_ewma_9480",
#     "i_s_ewma_9480",
#     "u_s_ewma_9480",
#     "S_el_ewma_9480",
#     "P_el_ewma_9480",
#     "i_s_x_w_ewma_9480",
#     "S_x_w_ewma_9480",
# ]

# input_df = pd.DataFrame([full_input_vector], columns=feature_names)

# try:
#     prediction = model.predict(input_df)[0]
#     # Prediction[0] is typically PM temperature (Z-score)
#     pm_temp_z = prediction[0]
# except Exception as e:
#     st.error(f"Prediction Error: {e}")
#     st.stop()

# # --- 7. Layout: Metrics & Plotting ---
# col1, col2 = st.columns([1, 2])

# with col1:
#     st.subheader("Predictive Health")
#     status, level, risk_score = get_risk_status(pm_temp_z)

#     # Metric shows the actual output of your model (e.g., 0.3456)
#     st.metric(label="Normalized PM Temp (σ)", value=f"{pm_temp_z:.4f}")

#     if level == "success":
#         st.success(f"Status: {status}")
#     elif level == "warning":
#         st.warning(f"Status: {status}")
#     else:
#         st.error(f"Status: {status}")

#     st.write("**Thermal Risk Score**")
#     st.progress(risk_score / 100)

# with col2:
#     st.subheader("Live Trend Analysis")

#     # Maintain history in session state
#     if "history" not in st.session_state:
#         st.session_state.history = []

#     st.session_state.history.append(pm_temp_z)
#     if len(st.session_state.history) > 30:
#         st.session_state.history.pop(0)

#     # Plotly dynamic chart
#     fig = go.Figure()

#     # Add the prediction line
#     fig.add_trace(
#         go.Scatter(
#             y=st.session_state.history,
#             mode="lines+markers",
#             name="PM Temp (Z)",
#             line=dict(color="#1f77b4", width=2),
#         )
#     )

#     # Danger Line at 2.0 Standard Deviations
#     DANGER_LIMIT = 2.0
#     fig.add_shape(
#         type="line",
#         x0=0,
#         x1=len(st.session_state.history) - 1,
#         y0=DANGER_LIMIT,
#         y1=DANGER_LIMIT,
#         line=dict(color="Red", width=2, dash="dash"),
#     )

#     fig.update_layout(
#         yaxis_title="Standard Deviations (σ)",
#         xaxis_title="Time Steps",
#         height=400,
#         margin=dict(l=0, r=0, t=0, b=0),
#         template="plotly_white",
#         # Auto-range makes movement visible
#         yaxis=dict(autorange=True),
#     )

#     st.plotly_chart(fig, use_container_width=True)

# # --- 8. Batch Section ---
# st.divider()
# with st.expander("Advanced: Bulk Prediction"):
#     st.info("Upload a standardized CSV file with 70 columns to process a full dataset.")
#     uploaded_file = st.file_uploader("Upload CSV", type="csv")
#     if uploaded_file:
#         batch_df = pd.read_csv(uploaded_file)
#         if batch_df.shape[1] == 70:
#             res = model.predict(batch_df)
#             st.write("Batch Prediction Output:", res)
#         else:
#             st.error(f"Mismatch: Expected 70 columns, found {batch_df.shape[1]}.")


import joblib
import numpy as np
import pandas as pd
import plotly.graph_objects as go
import streamlit as st

# --- 1. Page Configuration ---
st.set_page_config(page_title="Motor Thermal Dashboard", page_icon="⚡", layout="wide")


# --- 2. Load Model ---
@st.cache_resource
def load_model():
    return joblib.load("motor_model.pkl")


try:
    model = load_model()
except Exception as e:
    st.error(f"Error loading model: {e}")
    st.stop()


# --- 3. RECTIFIED: Celsius Risk Logic ---
def get_optimized_risk(temp_celsius):
    """
    Categorizes risk based on Celsius values.
    Maps 20°C - 135°C to a 0-100% risk scale.
    """
    if temp_celsius < 80:
        status, level = "Normal", "success"
        # Sensitivity: Maps 20°C -> 10% and 80°C -> 50%
        risk_val = ((temp_celsius - 20) / 60) * 40 + 10
    elif temp_celsius < 110:
        status, level = "Caution", "warning"
        risk_val = ((temp_celsius - 80) / 30) * 30 + 50
    elif temp_celsius < 135:
        status, level = "Warning", "warning"
        risk_val = ((temp_celsius - 110) / 25) * 15 + 80
    else:
        status, level = "Critical", "error"
        risk_val = 100

    return status, level, max(0, min(100, risk_val))


# --- 4. Sidebar: Telemetry Inputs ---
st.sidebar.header("📥 Normalized Telemetry")
st.sidebar.markdown("Inputs are Z-scores (-3 to +3)")

u_q = st.sidebar.slider("Voltage q (u_q)", -3.0, 3.0, 0.0)
coolant = st.sidebar.slider("Coolant Temp", -3.0, 3.0, 0.0)
u_d = st.sidebar.slider("Voltage d (u_d)", -3.0, 3.0, 0.0)
motor_speed = st.sidebar.slider("Motor Speed", -3.0, 3.0, 0.0)
i_d = st.sidebar.slider("Current d (i_d)", -3.0, 3.0, 0.0)
i_q = st.sidebar.slider("Current q (i_q)", -3.0, 3.0, 0.0)
ambient = st.sidebar.slider("Ambient Temp", -3.0, 3.0, 0.0)
torque = st.sidebar.slider("Torque", -3.0, 3.0, 0.0)
i_s = st.sidebar.slider("Current s (i_s)", -3.0, 3.0, 0.0)
u_s = st.sidebar.slider("Voltage s (u_s)", -3.0, 3.0, 0.0)
S_el = st.sidebar.slider("Apparent Power (S_el)", -3.0, 3.0, 0.0)
P_el = st.sidebar.slider("Active Power (P_el)", -3.0, 3.0, 0.0)
i_s_x_w = st.sidebar.slider("Current x Speed", -3.0, 3.0, 0.0)
S_x_w = st.sidebar.slider("Power x Speed", -3.0, 3.0, 0.0)

# --- 5. Main UI ---
st.title("⚡ EV Motor Thermal Estimation")
st.markdown("Predicting internal component temperatures in Celsius.")

# --- 6. Feature Engineering & Prediction ---
raw_features = [
    u_q,
    coolant,
    u_d,
    motor_speed,
    i_d,
    i_q,
    ambient,
    torque,
    i_s,
    u_s,
    S_el,
    P_el,
    i_s_x_w,
    S_x_w,
]

full_input_vector = raw_features * 5

feature_names = [
    "u_q",
    "coolant",
    "u_d",
    "motor_speed",
    "i_d",
    "i_q",
    "ambient",
    "torque",
    "i_s",
    "u_s",
    "S_el",
    "P_el",
    "i_s_x_w",
    "S_x_w",
    "u_q_ewma_6360",
    "coolant_ewma_6360",
    "u_d_ewma_6360",
    "motor_speed_ewma_6360",
    "i_d_ewma_6360",
    "i_q_ewma_6360",
    "ambient_ewma_6360",
    "torque_ewma_6360",
    "i_s_ewma_6360",
    "u_s_ewma_6360",
    "S_el_ewma_6360",
    "P_el_ewma_6360",
    "i_s_x_w_ewma_6360",
    "S_x_w_ewma_6360",
    "u_q_ewma_3360",
    "coolant_ewma_3360",
    "u_d_ewma_3360",
    "motor_speed_ewma_3360",
    "i_d_ewma_3360",
    "i_q_ewma_3360",
    "ambient_ewma_3360",
    "torque_ewma_3360",
    "i_s_ewma_3360",
    "u_s_ewma_3360",
    "S_el_ewma_3360",
    "P_el_ewma_3360",
    "i_s_x_w_ewma_3360",
    "S_x_w_ewma_3360",
    "u_q_ewma_1320",
    "coolant_ewma_1320",
    "u_d_ewma_1320",
    "motor_speed_ewma_1320",
    "i_d_ewma_1320",
    "i_q_ewma_1320",
    "ambient_ewma_1320",
    "torque_ewma_1320",
    "i_s_ewma_1320",
    "u_s_ewma_1320",
    "S_el_ewma_1320",
    "P_el_ewma_1320",
    "i_s_x_w_ewma_1320",
    "S_x_w_ewma_1320",
    "u_q_ewma_9480",
    "coolant_ewma_9480",
    "u_d_ewma_9480",
    "motor_speed_ewma_9480",
    "i_d_ewma_9480",
    "i_q_ewma_9480",
    "ambient_ewma_9480",
    "torque_ewma_9480",
    "i_s_ewma_9480",
    "u_s_ewma_9480",
    "S_el_ewma_9480",
    "P_el_ewma_9480",
    "i_s_x_w_ewma_9480",
    "S_x_w_ewma_9480",
]

input_df = pd.DataFrame([full_input_vector], columns=feature_names)

try:
    prediction = model.predict(input_df)[0]
    pm_temp_c = prediction[0]
except Exception as e:
    st.error(f"Prediction Error: {e}")
    st.stop()

# --- 7. Metrics & Chart ---
col1, col2 = st.columns([1, 2])

with col1:
    st.subheader("System Health")
    status, level, risk_score = get_optimized_risk(pm_temp_c)

    st.metric(label="Estimated PM Temperature", value=f"{pm_temp_c:.2f} °C")

    if level == "success":
        st.success(f"Status: {status}")
    elif level == "warning":
        st.warning(f"Status: {status}")
    else:
        st.error(f"Status: {status}")

    st.write(f"**Thermal Risk Index:** {risk_score:.2f}%")
    st.progress(risk_score / 100)

with col2:
    st.subheader("Live Thermal Trend (°C)")

    if "history" not in st.session_state:
        st.session_state.history = []

    st.session_state.history.append(pm_temp_c)
    if len(st.session_state.history) > 30:
        st.session_state.history.pop(0)

    fig = go.Figure()
    fig.add_trace(
        go.Scatter(y=st.session_state.history, mode="lines+markers", name="PM Temp")
    )

    # Threshold Line at 135°C (Physical Limit)
    fig.add_shape(
        type="line",
        x0=0,
        x1=len(st.session_state.history) - 1,
        y0=135,
        y1=135,
        line=dict(color="Red", width=2, dash="dash"),
    )

    fig.update_layout(
        yaxis_title="Temperature (°C)",
        xaxis_title="Time Steps",
        height=400,
        template="plotly_white",
        yaxis=dict(autorange=True),
    )
    st.plotly_chart(fig, use_container_width=True)

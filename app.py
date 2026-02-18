import streamlit as st
import pandas as pd
import numpy as np
import joblib
import plotly.graph_objects as go
import time
from io import BytesIO
from reportlab.platypus import SimpleDocTemplate, Paragraph, Spacer
from reportlab.lib.styles import getSampleStyleSheet
from reportlab.lib.units import inch

# ---------------- PAGE CONFIG ----------------
st.set_page_config(page_title="EV AI Monitoring System", layout="wide")

# ---------------- PROFESSIONAL DARK UI DESIGN ----------------
st.markdown("""
<style>

/* Main background gradient */
.stApp {
    background: linear-gradient(135deg, #0f2027, #203a43, #2c5364);
}

/* Force ALL text to bright white */
html, body, p, span, label, div, h1, h2, h3, h4, h5, h6 {
    color: #ffffff !important;
}

/* Sidebar styling */
section[data-testid="stSidebar"] {
    background: linear-gradient(180deg, #141E30, #243B55);
}

/* Sidebar text */
section[data-testid="stSidebar"] * {
    color: #ffffff !important;
}

/* Radio buttons */
.stRadio label {
    color: #ffffff !important;
}

/* Slider labels */
.stSlider label {
    color: #ffffff !important;
}

/* Glass effect container */
.block-container {
    background: rgba(0, 0, 0, 0.35);
    padding: 2rem;
    border-radius: 20px;
    backdrop-filter: blur(12px);
}

/* Buttons */
.stButton>button {
    background-color: #00c6ff;
    color: black;
    border-radius: 10px;
    font-weight: bold;
}

/* Metric values */
[data-testid="metric-container"] {
    color: #ffffff !important;
}

</style>
""", unsafe_allow_html=True)


# ---------------- LOAD DATA ----------------
data = pd.read_csv("ev_fault_data.csv")
X = data.drop("fault", axis=1)
y = data["fault"]

model, scaler = joblib.load("model.pkl")

# ---------------- TITLE ----------------
st.title("🚗 AI-Based EV Powertrain Monitoring Dashboard")
st.markdown("### Real-Time Fault Diagnosis System")

# ---------------- MODE SELECTION ----------------
mode = st.sidebar.radio(
    "Select Operation Mode",
    ["Manual Input", "Dataset Streaming"]
)

# ---------------- SESSION STATES ----------------
if "stream_index" not in st.session_state:
    st.session_state.stream_index = 0

if "streaming" not in st.session_state:
    st.session_state.streaming = False

if "history" not in st.session_state:
    st.session_state.history = []

# ---------------- GAUGE FUNCTION ----------------
def create_gauge(value, title, max_val):
    fig = go.Figure(go.Indicator(
        mode="gauge+number",
        value=value,
        title={'text': title, 'font': {'color': "white"}},
        number={'font': {'color': "white"}},
        gauge={
            'axis': {'range': [0, max_val], 'tickcolor': "white"},
            'bar': {'color': "#00c6ff"},
            'bgcolor': "rgba(0,0,0,0)",
            'borderwidth': 2,
            'bordercolor': "#00c6ff"
        }
    ))

    fig.update_layout(
        height=260,
        paper_bgcolor="rgba(0,0,0,0)",
        font={'color': "white"}
    )
    return fig

# ==========================================================
# ===================== MANUAL MODE ========================
# ==========================================================
if mode == "Manual Input":

    st.sidebar.header("Manual Input Parameters")

    motor_temp = st.sidebar.slider("Motor Temp", 30.0, 150.0, 80.0)
    vibration = st.sidebar.slider("Vibration", 0.0, 20.0, 5.0)
    battery_voltage = st.sidebar.slider("Battery Voltage", 300.0, 500.0, 400.0)
    battery_current = st.sidebar.slider("Battery Current", 50.0, 250.0, 120.0)
    inverter_freq = st.sidebar.slider("Inverter Frequency", 8000.0, 13000.0, 10000.0)
    rpm = st.sidebar.slider("RPM", 1000.0, 6000.0, 3500.0)

    if st.sidebar.button("🚀 Predict"):

        input_data = np.array([[motor_temp, vibration,
                                battery_voltage, battery_current,
                                inverter_freq, rpm]])

        input_scaled = scaler.transform(input_data)

        prediction = model.predict(input_scaled)[0]
        probabilities = model.predict_proba(input_scaled)[0]

        col1, col2, col3 = st.columns(3)

        col1.plotly_chart(create_gauge(motor_temp, "Motor Temp",150), use_container_width=True)
        col2.plotly_chart(create_gauge(battery_voltage, "Battery Voltage",500), use_container_width=True)
        col3.plotly_chart(create_gauge(rpm, "RPM",6000), use_container_width=True)

        if prediction == 0:
            st.success("🟢 SYSTEM HEALTHY")
        else:
            st.error("🔴 FAULT DETECTED")

        # Probability chart
        labels = ["Normal","Motor","Battery","Bearing"]
        fig = go.Figure([go.Bar(
            x=labels,
            y=probabilities,
            marker_color="#00c6ff"
        )])

        fig.update_layout(
            title="Fault Probability Distribution",
            paper_bgcolor="rgba(0,0,0,0)",
            plot_bgcolor="rgba(0,0,0,0)",
            font=dict(color="white")
        )

        st.plotly_chart(fig, use_container_width=True)

        # PDF GENERATION
        buffer = BytesIO()
        doc = SimpleDocTemplate(buffer)
        elements = []
        styles = getSampleStyleSheet()

        elements.append(Paragraph("EV AI Fault Diagnosis Report", styles['Title']))
        elements.append(Spacer(1, 0.3 * inch))
        elements.append(Paragraph(f"Prediction: {labels[prediction]}", styles['Normal']))
        doc.build(elements)

        pdf = buffer.getvalue()
        buffer.close()

        st.download_button(
            label="📄 Download AI Report",
            data=pdf,
            file_name="EV_AI_Report.pdf",
            mime="application/pdf"
        )

# ==========================================================
# ================= DATASET STREAMING MODE =================
# ==========================================================
if mode == "Dataset Streaming":

    col1, col2 = st.sidebar.columns(2)

    if col1.button("▶ Start"):
        st.session_state.streaming = True

    if col2.button("⏹ Stop"):
        st.session_state.streaming = False

    if st.session_state.streaming:

        if st.session_state.stream_index >= len(X):
            st.session_state.stream_index = 0

        row = X.iloc[st.session_state.stream_index]
        row_array = row.values.reshape(1, -1)

        row_scaled = scaler.transform(row_array)
        prediction = model.predict(row_scaled)[0]
        probabilities = model.predict_proba(row_scaled)[0]

        st.session_state.history.append(row["motor_temp"])
        st.session_state.stream_index += 1

        col1, col2, col3 = st.columns(3)

        col1.plotly_chart(create_gauge(row["motor_temp"], "Motor Temp",150), use_container_width=True)
        col2.plotly_chart(create_gauge(row["battery_voltage"], "Battery Voltage",500), use_container_width=True)
        col3.plotly_chart(create_gauge(row["rpm"], "RPM",6000), use_container_width=True)

        if prediction == 0:
            st.success("🟢 SYSTEM HEALTHY")
        else:
            st.error("🔴 FAULT DETECTED")

        # Streaming line chart
        line_fig = go.Figure()
        line_fig.add_trace(go.Scatter(
            y=st.session_state.history,
            mode='lines',
            line=dict(color='#00c6ff')
        ))

        line_fig.update_layout(
            title="Motor Temperature Trend",
            paper_bgcolor="rgba(0,0,0,0)",
            plot_bgcolor="rgba(0,0,0,0)",
            font=dict(color="white")
        )

        st.plotly_chart(line_fig, use_container_width=True)

        time.sleep(1)
        st.rerun()

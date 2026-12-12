
import streamlit as st
import pandas as pd
import numpy as np
import joblib
import os
import matplotlib.pyplot as plt

# -------------------------------
# PAGE CONFIGURATION
# -------------------------------

st.set_page_config(
    page_title="CrowdSense",
    page_icon="📚",
    layout="wide"
)

# -------------------------------
# CUSTOM PAGE HEADER
# -------------------------------

st.title("📚 CrowdSense")

st.subheader(
    "AI-Powered Library Occupancy "
    "and Seat Availability Prediction System"
)

st.markdown(
    "Predict library occupancy using "
    "historical data and machine learning."
)

st.markdown("---")

# -------------------------------
# LOAD TRAINED MODEL
# -------------------------------

MODEL_PATH = (
    "crowdsense_outputs/crowdsense_model.joblib"
)

HISTORY_PATH = (
    "crowdsense_outputs/occupancy_history.csv"
)

if not os.path.exists(MODEL_PATH):
    st.error("Model file not found!")
    st.stop()

if not os.path.exists(HISTORY_PATH):
    st.error("Historical data not found!")
    st.stop()

bundle = joblib.load(MODEL_PATH)

model = bundle["model"]
features = bundle["features"]
areas = bundle["areas"]
best_name = bundle["best_model_name"]

history = pd.read_csv(
    HISTORY_PATH,
    parse_dates=["time"]
)

history = history.set_index(
    "time"
).sort_index()

split_time = pd.Timestamp(
    bundle["split_time"]
)

min_time = max(
    history.index.min(),
    split_time
)

max_time = history.index.max()

# -------------------------------
# SIDEBAR SETTINGS
# -------------------------------

st.sidebar.title("⚙️ Prediction Settings")

area = st.sidebar.selectbox(
    "Select Library Area",
    areas
)

selected_date = st.sidebar.date_input(
    "Select Date",
    value=max_time.date(),
    min_value=min_time.date(),
    max_value=max_time.date()
)

selected_time = st.sidebar.time_input(
    "Select Time",
    value=max_time.time().replace(
        second=0,
        microsecond=0
    )
)

target_time = pd.Timestamp.combine(
    selected_date,
    selected_time
)

# -------------------------------
# PREDICTION VALIDATION
# -------------------------------

if target_time < min_time or target_time > max_time:

    st.warning(
        "Please select a date and time "
        "inside the available testing period."
    )

    st.stop()

series = history[area].dropna().sort_index()

past = series[
    series.index < target_time
]

if len(past) < 4:

    st.warning(
        "Not enough historical readings "
        "to generate a prediction."
    )

    st.stop()

# -------------------------------
# FEATURE CREATION
# -------------------------------

row = {

    "area": area,

    "hour": target_time.hour,

    "day_of_week": target_time.dayofweek,

    "month": target_time.month,

    "day_of_month": target_time.day,

    "is_weekend": int(
        target_time.dayofweek >= 5
    ),

    "lag_1": float(past.iloc[-1]),

    "lag_2": float(past.iloc[-2]),

    "lag_4": float(past.iloc[-4]),

    "rolling_mean": float(
        past.iloc[-4:].mean()
    )
}

input_data = pd.DataFrame(
    [row],
    columns=features
)

# -------------------------------
# MACHINE LEARNING PREDICTION
# -------------------------------

prediction = float(
    model.predict(input_data)[0]
)

prediction = float(
    np.clip(prediction, 0, 100)
)

# -------------------------------
# CROWD CLASSIFICATION
# -------------------------------

def crowd_level(value):

    if value < 25:
        return "Low"

    elif value < 50:
        return "Moderate"

    elif value < 75:
        return "High"

    else:
        return "Full or Nearly Full"


level = crowd_level(prediction)

# -------------------------------
# DISPLAY RESULTS
# -------------------------------

st.markdown("## 📊 Prediction Results")

col1, col2, col3 = st.columns(3)

with col1:

    st.metric(
        "Predicted Occupancy",
        f"{prediction:.2f}"
    )

with col2:

    st.metric(
        "Crowd Level",
        level
    )

with col3:

    st.metric(
        "Previous Occupancy",
        f"{row['lag_1']:.2f}"
    )

st.success(
    f"Prediction generated successfully "
    f"for {area}!"
)

st.write(
    "**Selected AI Model:**",
    best_name
)

st.write(
    "**Selected Date and Time:**",
    target_time
)

# -------------------------------
# HISTORICAL OCCUPANCY GRAPH
# -------------------------------

st.markdown("---")

st.header("📈 Historical Occupancy Trends")

recent = series[
    series.index <= target_time
].tail(100)

fig, ax = plt.subplots(
    figsize=(12, 5)
)

ax.plot(
    recent.index,
    recent.values,
    label="Historical Occupancy",
    linewidth=2
)

ax.axvline(
    target_time,
    linestyle="--",
    label="Selected Time"
)

ax.scatter(
    [target_time],
    [prediction],
    marker="x",
    s=100,
    label="Predicted Occupancy"
)

ax.set_xlabel("Time")

ax.set_ylabel("Occupancy Reading")

ax.set_title(
    f"Occupancy Prediction - {area}"
)

ax.legend()

plt.xticks(rotation=30)

plt.tight_layout()

st.pyplot(fig)

# -------------------------------
# ABOUT SECTION
# -------------------------------

st.markdown("---")

st.header("ℹ️ About CrowdSense")

st.write(
    "CrowdSense is an AI-powered library "
    "occupancy prediction system."
)

st.write(
    "It uses historical library data and "
    "machine learning algorithms to predict "
    "future occupancy readings."
)

st.write(
    "The system compares Linear Regression, "
    "Decision Tree and Random Forest models."
)

st.warning(
    "Exact available seats cannot be displayed "
    "without verified occupied-seat measurements "
    "and total seating capacity."
)

st.markdown("---")

st.caption(
    "CrowdSense | Artificial Intelligence Lab | CSE 422"
)

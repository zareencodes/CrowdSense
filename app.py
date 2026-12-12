
import os
from pathlib import Path
from datetime import time

import streamlit as st
import pandas as pd
import numpy as np
import joblib
import matplotlib.pyplot as plt


# =========================================================
# 1. PAGE CONFIGURATION
# =========================================================

st.set_page_config(
    page_title="CrowdSense AI",
    page_icon="📚",
    layout="wide",
    initial_sidebar_state="expanded"
)

PROJECT_DIR = Path(__file__).resolve().parent

MODEL_PATH = PROJECT_DIR / "crowdsense_outputs" / "crowdsense_model.joblib"
HISTORY_PATH = PROJECT_DIR / "crowdsense_outputs" / "occupancy_history.csv"


# =========================================================
# 2. PROFESSIONAL DARK THEME
# =========================================================

st.markdown("""
<style>

/* MAIN BACKGROUND */

.stApp {
    background: linear-gradient(135deg, #0b1220, #172b46);
    color: #f8fafc;
}

.block-container {
    padding-top: 2rem;
    padding-bottom: 3rem;
    max-width: 1500px;
}

/* GENERAL TEXT */

h1, h2, h3, h4 {
    color: #f8fafc !important;
    font-weight: 750 !important;
}

.stApp p,
.stApp li,
.stApp label {
    color: #dbeafe;
}

/* SIDEBAR */

[data-testid="stSidebar"] {
    background: linear-gradient(
        180deg,
        #101c30 0%,
        #172b43 55%,
        #203954 100%
    ) !important;
}

[data-testid="stSidebar"] > div {
    background: transparent !important;
}

[data-testid="stSidebar"] h1,
[data-testid="stSidebar"] h2,
[data-testid="stSidebar"] h3,
[data-testid="stSidebar"] h4,
[data-testid="stSidebar"] p,
[data-testid="stSidebar"] label,
[data-testid="stSidebar"] .stMarkdown {
    color: #ffffff !important;
}

[data-testid="stSidebar"] [data-testid="stCaptionContainer"],
[data-testid="stSidebar"] [data-testid="stCaptionContainer"] * {
    color: #c5d9f0 !important;
}

/* SIDEBAR SELECTBOX */

[data-testid="stSidebar"] [data-baseweb="select"] > div {
    background-color: #ffffff !important;
    border: 1px solid #94a3b8 !important;
    border-radius: 9px !important;
}

[data-testid="stSidebar"] [data-baseweb="select"] span,
[data-testid="stSidebar"] [data-baseweb="select"] input {
    color: #172b46 !important;
    -webkit-text-fill-color: #172b46 !important;
}

[data-testid="stSidebar"] [data-baseweb="select"] svg {
    color: #172b46 !important;
    fill: #172b46 !important;
}

/* DROPDOWN POPUP */

[data-baseweb="popover"],
[data-baseweb="menu"] {
    background: #ffffff !important;
}

[data-baseweb="popover"] *,
[data-baseweb="menu"] * {
    color: #172b46 !important;
}

/* SIDEBAR DATE AND TIME INPUTS */

[data-testid="stSidebar"] input {
    background-color: #ffffff !important;
    color: #172b46 !important;
    -webkit-text-fill-color: #172b46 !important;
    opacity: 1 !important;
    border-radius: 8px !important;
}

[data-testid="stSidebar"] [data-baseweb="input"],
[data-testid="stSidebar"] [data-baseweb="base-input"] {
    background-color: #ffffff !important;
    border-radius: 8px !important;
}

[data-testid="stSidebar"] [data-testid="stDateInput"] svg,
[data-testid="stSidebar"] [data-testid="stTimeInput"] svg {
    color: #172b46 !important;
    fill: #172b46 !important;
}

/* CALENDAR POPUP */

[data-baseweb="calendar"] {
    background: #ffffff !important;
}

[data-baseweb="calendar"] * {
    color: #172b46 !important;
}

/* SIDEBAR SYSTEM INFORMATION - VISIBILITY FIX */

[data-testid="stSidebar"] [data-testid="stAlert"] {
    background: #243f5e !important;
    border: 1px solid #67a6d5 !important;
    border-radius: 12px !important;
    padding: 14px !important;
}

[data-testid="stSidebar"] [data-testid="stAlert"] p,
[data-testid="stSidebar"] [data-testid="stAlert"] span,
[data-testid="stSidebar"] [data-testid="stAlert"] div {
    color: #ffffff !important;
    -webkit-text-fill-color: #ffffff !important;
}

[data-testid="stSidebar"] [data-testid="stAlert"] svg {
    color: #67e8f9 !important;
    fill: #67e8f9 !important;
}



/* METRIC CARDS */

[data-testid="stMetric"] {
    background: linear-gradient(145deg, #1e3654, #263f5e);
    border: 1px solid #3b6388;
    border-radius: 16px;
    padding: 20px;
    box-shadow: 0 5px 18px rgba(0,0,0,0.18);
}

[data-testid="stMetricLabel"],
[data-testid="stMetricLabel"] p {
    color: #cbd5e1 !important;
}

[data-testid="stMetricValue"] {
    color: #67e8f9 !important;
    font-weight: 800;
}

/* TABS */

.stTabs [data-baseweb="tab-list"] {
    gap: 8px;
    border-bottom: 1px solid #475569;
}

.stTabs [data-baseweb="tab"] {
    color: #e2e8f0 !important;
    background: #1e3048;
    border-radius: 10px 10px 0 0;
    padding: 12px;
}

.stTabs [aria-selected="true"] {
    background: #2563eb !important;
    color: #ffffff !important;
}

/* MAIN DASHBOARD ALERT VISIBILITY */

[data-testid="stAlert"] {
    border-radius: 12px !important;
    padding: 12px !important;
}

/* SUCCESS */
[data-testid="stAlert"][kind="success"] {
    background: #d1fae5 !important;
    border: 1px solid #34d399 !important;
}

[data-testid="stAlert"][kind="success"] * {
    color: #064e3b !important;
    -webkit-text-fill-color: #064e3b !important;
}

/* WARNING */
[data-testid="stAlert"][kind="warning"] {
    background: #fef3c7 !important;
    border: 1px solid #fbbf24 !important;
}

[data-testid="stAlert"][kind="warning"] * {
    color: #78350f !important;
    -webkit-text-fill-color: #78350f !important;
}

/* INFO */
[data-testid="stAlert"][kind="info"] {
    background: #dbeafe !important;
    border: 1px solid #60a5fa !important;
}

[data-testid="stAlert"][kind="info"] * {
    color: #1e3a8a !important;
    -webkit-text-fill-color: #1e3a8a !important;
}

/* ERROR */
[data-testid="stAlert"][kind="error"] {
    background: #fee2e2 !important;
    border: 1px solid #f87171 !important;
}

[data-testid="stAlert"][kind="error"] * {
    color: #991b1b !important;
    -webkit-text-fill-color: #991b1b !important;
}

/* BUTTONS */

.stButton button,
.stDownloadButton button {
    background: linear-gradient(90deg, #2563eb, #0891b2);
    color: #ffffff !important;
    border: none;
    border-radius: 10px;
    font-weight: 700;
    min-height: 42px;
}

.stButton button:hover,
.stDownloadButton button:hover {
    background: linear-gradient(90deg, #1d4ed8, #0e7490);
    border: 1px solid #67e8f9;
}

/* EXPANDERS */

[data-testid="stExpander"] {
    background: #1e3048 !important;
    border: 1px solid #3b6388;
    border-radius: 12px;
}

[data-testid="stExpander"] summary,
[data-testid="stExpander"] summary * {
    color: #ffffff !important;
}

/* DATA TABLES */

[data-testid="stDataFrame"] {
    border: 1px solid #3b6388;
    border-radius: 12px;
}

/* CAPTIONS */

[data-testid="stCaptionContainer"],
[data-testid="stCaptionContainer"] * {
    color: #b8cce0 !important;
}

/* DIVIDERS */

hr {
    border-color: #3b506b;
}

/* TOOLBAR */

[data-testid="stHeader"],
[data-testid="stToolbar"] {
    background: transparent !important;
}

/* LINKS */

.stApp a {
    color: #67e8f9 !important;
}

</style>
""", unsafe_allow_html=True)


# =========================================================
# 3. LOAD MODEL AND HISTORICAL DATA
# =========================================================

if not MODEL_PATH.exists():
    st.error(f"Model file not found: {MODEL_PATH}")
    st.stop()

if not HISTORY_PATH.exists():
    st.error(f"Historical data file not found: {HISTORY_PATH}")
    st.stop()


@st.cache_resource
def load_model():
    return joblib.load(MODEL_PATH)


@st.cache_data
def load_history():
    df = pd.read_csv(
        HISTORY_PATH,
        parse_dates=["time"]
    )

    if "time" not in df.columns:
        raise ValueError("The historical CSV must contain a 'time' column.")

    df = df.set_index("time").sort_index()
    df = df[~df.index.duplicated(keep="last")]

    return df


try:
    bundle = load_model()
    history = load_history()

except Exception as error:
    st.error(f"Could not load the project files: {error}")
    st.stop()


try:
    model = bundle["model"]
    features = list(bundle["features"])
    areas = list(bundle["areas"])
    best_name = bundle.get("best_model_name", "Trained Model")
    split_time = pd.Timestamp(bundle["split_time"])

except Exception as error:
    st.error(f"The model file has an unexpected format: {error}")
    st.stop()


if history.empty:
    st.error("The historical dataset is empty.")
    st.stop()

if not areas:
    st.error("No library areas were found in the model.")
    st.stop()

missing_areas = [
    area_name for area_name in areas
    if area_name not in history.columns
]

if missing_areas:
    st.error(
        "These areas are missing from the historical dataset: "
        + ", ".join(missing_areas)
    )
    st.stop()


min_time = max(history.index.min(), split_time)
max_time = history.index.max()

if min_time > max_time:
    st.error(
        "The model testing period does not overlap with the available "
        "historical data. Check the saved model and CSV."
    )
    st.stop()


# =========================================================
# 4. HELPER FUNCTIONS
# =========================================================

def crowd_level(value):

    if value < 25:
        return "Low"

    elif value < 50:
        return "Moderate"

    elif value < 75:
        return "High"

    return "Full / Nearly Full"


def make_prediction(area, target_time):

    if area not in history.columns:
        return None

    series = history[area].dropna().sort_index()

    # Only use readings before the selected prediction time.
    past = series[series.index < target_time]

    if len(past) < 4:
        return None

    row = {
        "area": area,
        "hour": target_time.hour,
        "day_of_week": target_time.dayofweek,
        "month": target_time.month,
        "day_of_month": target_time.day,
        "is_weekend": int(target_time.dayofweek >= 5),
        "lag_1": float(past.iloc[-1]),
        "lag_2": float(past.iloc[-2]),
        "lag_4": float(past.iloc[-4]),
        "rolling_mean": float(past.iloc[-4:].mean())
    }

    # Make sure the model's required features are available.
    missing_features = [
        feature for feature in features
        if feature not in row
    ]

    if missing_features:
        raise ValueError(
            "Missing model features: "
            + ", ".join(missing_features)
        )

    input_data = pd.DataFrame(
        [[row[feature] for feature in features]],
        columns=features
    )

    prediction = float(model.predict(input_data)[0])

    prediction = float(np.clip(prediction, 0, 100))

    return prediction, row["lag_1"]


def style_chart(ax, fig):

    fig.patch.set_facecolor("#17243a")
    ax.set_facecolor("#1e3048")

    ax.tick_params(colors="#e2e8f0")

    ax.xaxis.label.set_color("#e2e8f0")
    ax.yaxis.label.set_color("#e2e8f0")
    ax.title.set_color("#f8fafc")

    for spine in ax.spines.values():
        spine.set_color("#475569")


def get_area_comparison(target_time):

    rows = []

    for current_area in areas:

        result = make_prediction(
            current_area,
            target_time
        )

        if result is not None:

            value, previous = result

            rows.append({
                "Library Area": current_area,
                "Predicted Occupancy (%)": round(value, 2),
                "Crowd Level": crowd_level(value),
                "Previous Occupancy (%)": round(previous, 2)
            })

    return pd.DataFrame(rows)


# =========================================================
# 5. HEADER
# =========================================================

st.markdown("""
<div style="
    background: linear-gradient(110deg, #1d4ed8, #0891b2);
    padding: 30px;
    border-radius: 18px;
    margin-bottom: 25px;
">
    <h1 style="color:white; margin:0; font-size:40px;">
        📚 CrowdSense AI
    </h1>
    <h3 style="color:#e0f2fe; margin-top:10px;">
        Intelligent Library Occupancy Prediction System
    </h3>
    <p style="color:#e0f2fe; margin-bottom:0;">
        Predict • Analyze • Compare • Plan Smarter
    </p>
</div>
""", unsafe_allow_html=True)


# =========================================================
# 6. SIDEBAR CONTROL CENTER
# =========================================================

st.sidebar.markdown("# ⚙️ Control Center")
st.sidebar.caption("Configure your prediction")

area = st.sidebar.selectbox(
    "📍 Select Library Area",
    areas
)

selected_date = st.sidebar.date_input(
    "📅 Select Date",
    value=max_time.date(),
    min_value=min_time.date(),
    max_value=max_time.date()
)

selected_time = st.sidebar.time_input(
    "🕒 Select Time",
    value=max_time.time().replace(
        second=0,
        microsecond=0
    )
)

target_time = pd.Timestamp.combine(
    selected_date,
    selected_time
)

st.sidebar.markdown("""
<div style="
    background-color: #243f5e;
    border: 1px solid #67a6d5;
    border-radius: 12px;
    padding: 16px;
    margin: 10px 0 15px 0;
    color: #ffffff;
">
    <div style="
        color: #67e8f9;
        font-size: 17px;
        font-weight: 700;
        margin-bottom: 14px;
    ">
        📌 System Information
    </div>

    <div style="color: #ffffff; line-height: 1.9;">
        <b>Areas available:</b> """ + str(len(areas)) + """<br>
        <b>AI Model:</b> """ + str(best_name) + """<br>
        <b>Data range:</b><br>
        """ + str(min_time.date()) + " to " + str(max_time.date()) + """
    </div>
</div>
""", unsafe_allow_html=True)
st.sidebar.markdown("---")

st.sidebar.caption(
    "CrowdSense AI | Smart Library Analytics"
)


# =========================================================
# 7. VALIDATE SELECTION AND GENERATE PREDICTION
# =========================================================

if target_time < min_time or target_time > max_time:

    st.warning(
        "Please select a date and time within the available "
        "model testing period."
    )

    st.stop()


try:
    result = make_prediction(area, target_time)

except Exception as error:
    st.error(f"Prediction could not be generated: {error}")
    st.stop()


if result is None:

    st.warning(
        "Not enough historical readings are available before "
        "this selected date and time."
    )

    st.stop()


prediction, previous = result
level = crowd_level(prediction)


# =========================================================
# 8. DASHBOARD OVERVIEW METRICS
# =========================================================

st.markdown("## 📊 Dashboard Overview")

c1, c2, c3, c4 = st.columns(4)

c1.metric(
    "Predicted Occupancy",
    f"{prediction:.2f}%"
)

c2.metric(
    "Crowd Level",
    level
)

c3.metric(
    "Previous Reading",
    f"{previous:.2f}%"
)

c4.metric(
    "Library Areas",
    len(areas)
)

st.markdown(f"""
<div style="
    background-color: #064e3b;
    border: 1px solid #34d399;
    border-radius: 12px;
    padding: 14px 18px;
    margin-top: 15px;
    margin-bottom: 10px;
">
    <div style="
        color: #d1fae5;
        font-size: 16px;
        font-weight: 700;
    ">
        ✓ Prediction generated successfully for {area}!
    </div>
    <div style="
        color: #a7f3d0;
        font-size: 13px;
        margin-top: 7px;
    ">
        📅 {target_time.strftime('%d %B %Y')}
        &nbsp; • &nbsp;
        🕒 {target_time.strftime('%I:%M %p')}
        &nbsp; • &nbsp;
        🤖 Model: {best_name}
    </div>
</div>
""", unsafe_allow_html=True)

st.markdown("---")


# =========================================================
# 9. NAVIGATION TABS
# =========================================================

tabs = st.tabs([
    "🏠 Overview",
    "🔍 Area Comparison",
    "🧠 Smart Planner",
    "🔥 Heatmap",
    "📈 Historical Analytics",
    "🗂️ Data Monitor",
    "📥 Reports"
])


# =========================================================
# TAB 1: OVERVIEW
# =========================================================

with tabs[0]:

    st.subheader("📈 Occupancy Trends")

    series = history[area].dropna().sort_index()

    recent = series[
        series.index <= target_time
    ].tail(100)

    fig, ax = plt.subplots(figsize=(12, 4))
    style_chart(ax, fig)

    ax.plot(
        recent.index,
        recent.values,
        color="#38bdf8",
        linewidth=2.5,
        label="Historical Occupancy"
    )

    ax.axvline(
        target_time,
        color="#facc15",
        linestyle="--",
        label="Selected Time"
    )

    ax.scatter(
        [target_time],
        [prediction],
        color="#fb7185",
        s=120,
        marker="X",
        label="Predicted Occupancy",
        zorder=5
    )

    ax.set_xlabel("Date and Time")
    ax.set_ylabel("Occupancy (%)")
    ax.set_title(f"Occupancy History - {area}")
    ax.set_ylim(0, 105)

    ax.legend(
        facecolor="#263f5e",
        labelcolor="white"
    )

    plt.xticks(rotation=30)
    plt.tight_layout()

    st.pyplot(fig)
    plt.close(fig)

    st.subheader("💡 Prediction Insights")

    if prediction < 25:
        st.success("Low crowd level predicted.")

    elif prediction < 50:
        st.info("Moderate crowd level predicted.")

    elif prediction < 75:
        st.warning("High crowd level predicted.")

    else:
        st.error("Very high crowd level predicted.")

    st.write(
        f"Expected occupancy: **{prediction:.2f}%**"
    )

    st.write(
        f"Previous recorded occupancy: **{previous:.2f}%**"
    )


# =========================================================
# TAB 2: AREA COMPARISON
# =========================================================

with tabs[1]:

    st.subheader("🔍 Compare Library Areas")

    comparison = get_area_comparison(target_time)

    if not comparison.empty:

        st.dataframe(
            comparison,
            use_container_width=True,
            hide_index=True
        )

        fig, ax = plt.subplots(figsize=(11, 4))
        style_chart(ax, fig)

        bars = ax.bar(
            comparison["Library Area"],
            comparison["Predicted Occupancy (%)"],
            color="#38bdf8"
        )

        ax.set_ylabel("Predicted Occupancy (%)")
        ax.set_title("Occupancy Across All Library Areas")
        ax.set_ylim(0, 110)

        for bar in bars:

            height = bar.get_height()

            ax.text(
                bar.get_x() + bar.get_width() / 2,
                height + 1,
                f"{height:.1f}%",
                ha="center",
                color="white"
            )

        plt.xticks(rotation=25)
        plt.tight_layout()

        st.pyplot(fig)
        plt.close(fig)

        lowest = comparison.loc[
            comparison["Predicted Occupancy (%)"].idxmin()
        ]

        highest = comparison.loc[
            comparison["Predicted Occupancy (%)"].idxmax()
        ]

        c1, c2 = st.columns(2)

        c1.success(
            f"Lowest predicted area: {lowest['Library Area']}"
        )

        c2.warning(
            f"Highest predicted area: {highest['Library Area']}"
        )

    else:

        st.warning("No comparison results available.")


# =========================================================
# TAB 3: SMART PLANNER
# =========================================================

with tabs[2]:

    st.subheader("🧠 Smart Visit Planner")

    st.write(
        "Find hours with lower estimated occupancy "
        "for your selected library area."
    )

    recommendations = []

    for hour in range(8, 21):

        candidate_time = pd.Timestamp.combine(
            selected_date,
            time(hour, 0)
        )

        if candidate_time < min_time or candidate_time > max_time:
            continue

        candidate_result = make_prediction(
            area,
            candidate_time
        )

        if candidate_result is not None:

            value, _ = candidate_result

            recommendations.append({
                "Time": candidate_time.strftime("%I:%M %p"),
                "Predicted Occupancy (%)": round(value, 2),
                "Crowd Level": crowd_level(value)
            })

    if recommendations:

        rec_df = pd.DataFrame(recommendations)

        rec_df = rec_df.sort_values(
            "Predicted Occupancy (%)"
        ).reset_index(drop=True)

        best = rec_df.iloc[0]

        st.success(
            f"Recommended quieter time: {best['Time']} "
            f"with estimated occupancy of "
            f"{best['Predicted Occupancy (%)']:.2f}%."
        )

        st.dataframe(
            rec_df,
            use_container_width=True,
            hide_index=True
        )

        st.markdown("#### Hourly Occupancy Estimates")

        st.bar_chart(
            rec_df.set_index("Time")[
                "Predicted Occupancy (%)"
            ]
        )

    else:

        st.warning("No hourly predictions available.")

    st.caption(
        "Recommendations are estimates based on historical readings, "
        "not live occupancy measurements."
    )


# =========================================================
# TAB 4: OCCUPANCY HEATMAP
# =========================================================

with tabs[3]:

    st.subheader("🔥 Historical Occupancy Heatmap")

    selected_series = history[area].dropna()

    if selected_series.empty:

        st.warning("No historical readings are available for this area.")

    else:

        heat_data = selected_series.to_frame(
            name="occupancy"
        )

        heat_data["Day"] = heat_data.index.dayofweek
        heat_data["Hour"] = heat_data.index.hour

        pivot = heat_data.pivot_table(
            index="Day",
            columns="Hour",
            values="occupancy",
            aggfunc="mean"
        )

        # Keep all weekdays visible, even if some have no readings.
        pivot = pivot.reindex(range(7))

        day_names = [
            "Monday", "Tuesday", "Wednesday",
            "Thursday", "Friday", "Saturday", "Sunday"
        ]

        fig, ax = plt.subplots(figsize=(12, 5))
        style_chart(ax, fig)

        heatmap = ax.imshow(
            pivot.values,
            aspect="auto",
            cmap="YlOrRd",
            vmin=0,
            vmax=100
        )

        ax.set_yticks(range(7))
        ax.set_yticklabels(day_names)

        ax.set_xticks(range(len(pivot.columns)))
        ax.set_xticklabels(pivot.columns)

        ax.set_xlabel("Hour of Day")
        ax.set_ylabel("Day of Week")
        ax.set_title(f"Occupancy Heatmap - {area}")

        colorbar = plt.colorbar(
            heatmap,
            ax=ax
        )

        colorbar.set_label("Average Occupancy (%)")

        plt.tight_layout()

        st.pyplot(fig)
        plt.close(fig)

    st.caption(
        "Heatmap uses historical readings, including recorded zeros."
    )


# =========================================================
# TAB 5: HISTORICAL ANALYTICS
# =========================================================

with tabs[4]:

    st.subheader("📈 Historical Analytics Center")

    st.write(
        "Analyze recorded occupancy over a selected date range."
    )

    date_range = st.date_input(
        "Select Analysis Period",
        value=(min_time.date(), max_time.date()),
        min_value=min_time.date(),
        max_value=max_time.date(),
        key="analytics_date_range"
    )

    if isinstance(date_range, (tuple, list)) and len(date_range) == 2:

        start_date, end_date = date_range

        if start_date > end_date:

            st.warning("Start date must be before end date.")

        else:

            start_stamp = pd.Timestamp(start_date)

            end_stamp = (
                pd.Timestamp(end_date)
                + pd.Timedelta(days=1)
                - pd.Timedelta(seconds=1)
            )

            filtered = history.loc[
                (history.index >= start_stamp)
                & (history.index <= end_stamp),
                areas
            ]

            area_series = filtered[area].dropna()

            if not area_series.empty:

                avg = area_series.mean()
                highest = area_series.max()
                lowest = area_series.min()
                nonzero = (area_series > 0).mean() * 100

                a, b, c, d = st.columns(4)

                a.metric("Average Reading", f"{avg:.2f}%")
                b.metric("Highest Reading", f"{highest:.2f}%")
                c.metric("Lowest Reading", f"{lowest:.2f}%")
                d.metric("Non-zero Readings", f"{nonzero:.1f}%")

                st.markdown("#### Daily Average Occupancy")

                daily = area_series.resample("D").mean()
                daily_clean = daily.dropna()

                st.line_chart(daily_clean)

                st.markdown("#### Daily Summary")

                daily_table = daily_clean.reset_index()

                daily_table.columns = [
                    "Date",
                    "Average Occupancy (%)"
                ]

                daily_table["Average Occupancy (%)"] = (
                    daily_table["Average Occupancy (%)"].round(2)
                )

                st.dataframe(
                    daily_table,
                    use_container_width=True,
                    hide_index=True
                )

                if not daily_clean.empty:

                    busiest = daily_clean.idxmax()
                    quietest = daily_clean.idxmin()

                    c1, c2 = st.columns(2)

                    c1.warning(
                        f"Busiest recorded day: {busiest.date()}"
                    )

                    c2.success(
                        f"Quietest recorded day: {quietest.date()}"
                    )

            else:

                st.warning(
                    "No recorded readings are available for this period."
                )

    else:

        st.info("Select both a start date and an end date.")


# =========================================================
# TAB 6: DATA QUALITY MONITOR
# =========================================================

with tabs[5]:

    st.subheader("🗂️ Dataset Quality Monitor")

    st.write(
        "Inspect historical records, missing values and zero readings."
    )

    total_rows = len(history) * len(areas)

    missing_count = int(
        history[areas].isna().sum().sum()
    )

    zero_count = int(
        (history[areas] == 0).sum().sum()
    )

    available_count = total_rows - missing_count

    c1, c2, c3, c4 = st.columns(4)

    c1.metric("Total Readings", f"{total_rows:,}")
    c2.metric("Missing Readings", f"{missing_count:,}")
    c3.metric("Zero Readings", f"{zero_count:,}")
    c4.metric("Available Readings", f"{available_count:,}")

    st.markdown("#### Data Quality by Library Area")

    quality_rows = []

    for current_area in areas:

        values = history[current_area]

        quality_rows.append({
            "Library Area": current_area,
            "Total Records": len(values),
            "Missing Values": int(values.isna().sum()),
            "Zero Values": int((values == 0).sum()),
            "Non-zero Values": int((values > 0).sum()),
            "Missing (%)": round(values.isna().mean() * 100, 2)
        })

    quality_df = pd.DataFrame(quality_rows)

    st.dataframe(
        quality_df,
        use_container_width=True,
        hide_index=True
    )

    st.markdown("#### Missing Values by Area")

    st.bar_chart(
        quality_df.set_index("Library Area")["Missing Values"]
    )

    st.info(
        "Missing readings and recorded zero readings are different. "
        "A zero is a recorded value, while a missing value means "
        "no reading was available."
    )


# =========================================================
# TAB 7: REPORT CENTER
# =========================================================

with tabs[6]:

    st.subheader("📥 Advanced Report Center")

    st.write(
        "Download prediction and analytical reports."
    )

    st.markdown("#### Selected Prediction")

    prediction_report = pd.DataFrame([{
        "Library Area": area,
        "Date": str(selected_date),
        "Time": str(selected_time),
        "Predicted Occupancy (%)": round(prediction, 2),
        "Crowd Level": level,
        "Previous Occupancy (%)": round(previous, 2),
        "AI Model": best_name
    }])

    st.dataframe(
        prediction_report,
        use_container_width=True,
        hide_index=True
    )

    st.download_button(
        "⬇️ Download Prediction Report",
        data=prediction_report.to_csv(index=False).encode("utf-8"),
        file_name="CrowdSense_Prediction_Report.csv",
        mime="text/csv",
        use_container_width=True
    )

    st.markdown("---")

    st.markdown("#### All-Area Comparison Report")

    comparison_report = get_area_comparison(target_time)

    if not comparison_report.empty:

        st.dataframe(
            comparison_report,
            use_container_width=True,
            hide_index=True
        )

        st.download_button(
            "⬇️ Download Area Comparison",
            data=comparison_report.to_csv(index=False).encode("utf-8"),
            file_name="CrowdSense_Area_Comparison.csv",
            mime="text/csv",
            use_container_width=True
        )

    else:

        st.warning("No area comparison data is available.")

    st.markdown("---")

    st.markdown("#### Historical Dataset Export")

    historical_export = history.reset_index()

    st.download_button(
        "⬇️ Download Historical Dataset",
        data=historical_export.to_csv(index=False).encode("utf-8"),
        file_name="CrowdSense_Historical_Data.csv",
        mime="text/csv",
        use_container_width=True
    )


# =========================================================
# 10. ABOUT AND PROJECT INFORMATION
# =========================================================

st.markdown("---")

with st.expander("ℹ️ About CrowdSense AI"):

    st.markdown("""
    ### Our Mission

    CrowdSense helps students understand expected library
    occupancy before planning their visits.

    ### Technologies

    - Python
    - Pandas and NumPy
    - Scikit-learn
    - Streamlit
    - Matplotlib
    - Joblib

    ### Machine Learning Algorithms

    - Linear Regression
    - Decision Tree
    - Random Forest

    ### System Capabilities

    - Occupancy prediction
    - Multi-area comparison
    - Historical analytics
    - Smart visit recommendations
    - Data quality monitoring
    - Report generation
    """)

    st.warning(
        "CrowdSense uses historical data, not live cameras or sensors. "
        "It does not calculate exact available seats because verified "
        "seating capacity and occupied-seat measurements are unavailable."
    )


# =========================================================
# 11. FOOTER
# =========================================================

st.markdown("---")

st.markdown("""
<div style="text-align:center; padding:20px;">
    <h3 style="color:#67e8f9;">📚 CrowdSense AI</h3>
    <p style="color:#cbd5e1;">
        Artificial Intelligence Lab | CSE 422
    </p>
    <p style="color:#94a3b8; font-size:13px;">
        Smart Insights • Better Planning • Smarter Library Visits
    </p>
</div>
""", unsafe_allow_html=True)

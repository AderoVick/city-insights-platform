"""Explore the synthetic series and test the fitted model without a separate API."""
from pathlib import Path
import sys

import pandas as pd
import streamlit as st

# Streamlit can launch a nested script with only its own directory on sys.path.
sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from src.etl.make_dataset import RAW, clean
from src.features.build_features import FEATURES, build_features
from src.models.train_model import fit, metrics


@st.cache_resource
def load_data(modified_ns):
    observations = clean(pd.read_csv(RAW))
    model, results = fit(build_features(observations))
    return observations, model, results


st.set_page_config(page_title="City Insights", layout="wide")
st.title("City Insights")
st.caption("Synthetic Kenyan mobility and air quality data · 1–14 January 2025 · local time")
try:
    observations, model, results = load_data(RAW.stat().st_mtime_ns)
except (OSError, ValueError) as exc:
    st.error(f"Check the source CSV and hourly history. {exc}")
    st.stop()

cities = sorted(observations.city.unique())
city = st.sidebar.selectbox("City", cities)
city_rows = observations[observations.city == city]
units = {
    "pm25": "PM2.5 (µg/m³)",
    "traffic_flow": "Traffic (vehicles/hour)",
    "avg_speed_kmh": "Average speed (km/h)",
    "temp_c": "Temperature (°C)",
    "humidity": "Humidity (%)",
    "rain_mm": "Rainfall (mm)",
}
metric = st.sidebar.selectbox("Series", list(units), format_func=units.get)
st.sidebar.caption("Each forecast uses the latest observations available at that hour.")
st.header(city)
overview, performance, scenario = st.tabs(["Observations", "Forecast check", "Next hour"])

with overview:
    c1, c2, c3 = st.columns(3)
    c1.metric("Mean PM2.5", f"{city_rows.pm25.mean():.1f} µg/m³")
    c2.metric("Mean speed", f"{city_rows.avg_speed_kmh.mean():.1f} km/h")
    c3.metric("90th percentile traffic", f"{city_rows.traffic_flow.quantile(.90):,.0f} /h")
    st.subheader(units[metric])
    st.line_chart(city_rows.set_index("timestamp")[[metric]], color="#00756a")
    st.download_button(
        "Download city observations", city_rows.to_csv(index=False), f"{city}.csv", "text/csv"
    )

with performance:
    scores = results[results.city == city]
    if scores.empty:
        st.info("No complete test windows for this city.")
    else:
        error = metrics(scores)
        st.subheader("One-hour forecasts on the last 72 hours")
        st.caption(
            "The forest was fitted once on earlier targets. Persistence repeats the latest PM2.5 reading."
        )
        c1, c2 = st.columns(2)
        c1.metric("Forest mean absolute error", f"{error['forecast']:.2f} µg/m³")
        c2.metric("Persistence mean absolute error", f"{error['persistence']:.2f} µg/m³")
        st.line_chart(scores.set_index("timestamp")[["actual", "forecast", "persistence"]])
        st.download_button(
            "Download test predictions", scores.to_csv(index=False), f"{city}-holdout.csv", "text/csv"
        )

with scenario:
    latest = build_features(city_rows, training=False)
    if latest.empty or latest.timestamp.iloc[-1] != city_rows.timestamp.max():
        st.info("Three consecutive hourly readings are needed for this forecast.")
    else:
        origin = latest.iloc[-1]
        st.subheader(f"Forecast for {origin.target_time:%d %b %Y, %H:%M}")
        st.caption(
            "Adjust traffic and rainfall inputs. These model comparisons cannot establish causality."
        )
        values = latest.tail(1)[FEATURES].copy().astype(float)
        left, right = st.columns(2)
        values["traffic_flow"] = left.number_input(
            "Vehicles per hour", min_value=0, value=int(origin.traffic_flow), key=f"traffic-{city}"
        )
        values["rain_mm"] = right.number_input(
            "Rainfall (mm)", min_value=0.0, value=float(origin.rain_mm), step=0.1, key=f"rain-{city}"
        )
        values["is_rush"] = values["is_rush"].astype(int)
        prediction = model.predict(values)[0]
        left.metric("Forest prediction", f"{prediction:.2f} µg/m³")
        right.metric("Latest reading", f"{origin.pm25:.2f} µg/m³")
        with st.expander("Request body for POST /predict"):
            st.json(values.to_dict(orient="records")[0])

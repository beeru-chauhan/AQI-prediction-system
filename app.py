"""Streamlit interface for the AQI prediction backend."""

from __future__ import annotations

import streamlit as st

from predict import DEFAULT_INPUTS, predict_aqi


st.set_page_config(
    page_title="AQI Prediction System",
    page_icon="🌫️",
    layout="centered",
)

st.title("Air Quality Prediction")
st.caption("Enter pollutant readings to estimate the AQI category.")

with st.container(border=True):
    st.subheader("Pollutant measurements")
    st.caption("Values must be zero or greater.")

    fields = (
        ("pm25", "PM2.5 (pm25)"),
        ("pm10", "PM10 (pm10)"),
        ("co", "Carbon monoxide (co)"),
        ("no2", "Nitrogen dioxide (no2)"),
        ("so2", "Sulfur dioxide (so2)"),
        ("o3", "Ozone (o3)"),
    )
    measurements: dict[str, float] = {}

    with st.form("aqi_prediction_form"):
        for start in range(0, len(fields), 2):
            columns = st.columns(2)
            for column, (key, label) in zip(columns, fields[start : start + 2]):
                with column:
                    measurements[key] = st.number_input(
                        label,
                        min_value=0.0,
                        value=DEFAULT_INPUTS[key],
                        step=0.1,
                        format="%.2f",
                    )
        submitted = st.form_submit_button(
            "Predict AQI category",
            type="primary",
            use_container_width=True,
        )

if submitted:
    try:
        category = predict_aqi(**measurements)
    except (FileNotFoundError, ValueError) as error:
        st.error(f"Prediction failed: {error}")
    else:
        st.subheader("Prediction result")
        status_messages = {
            "Good": (st.success, "Air quality is in the Good category."),
            "Moderate": (st.info, "Air quality is in the Moderate category."),
            "Unhealthy": (st.warning, "Air quality is in the Unhealthy category."),
        }
        show_status, message = status_messages[category]
        show_status(message)
        st.metric("Predicted AQI category", category)

        st.caption("Measurements used")
        for start in range(0, len(fields), 3):
            result_columns = st.columns(3)
            for column, (key, label) in zip(
                result_columns, fields[start : start + 3]
            ):
                column.metric(label, f"{measurements[key]:.2f}")

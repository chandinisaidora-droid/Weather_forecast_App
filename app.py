import io
import json
import zipfile
from pathlib import Path
from urllib.parse import urlencode
from urllib.request import urlopen

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import streamlit as st

from sklearn.model_selection import train_test_split
from sklearn.linear_model import LinearRegression
from sklearn.naive_bayes import GaussianNB
from sklearn.metrics import (
    mean_absolute_error,
    mean_squared_error,
    r2_score,
    accuracy_score,
    classification_report,
    confusion_matrix,
)

# ---------------------------------------------------------
# PAGE CONFIGURATION
# ---------------------------------------------------------
st.set_page_config(
    page_title="Weather Forecast & Rainfall Prediction",
    page_icon="🌦️",
    layout="wide",
)

st.title("🌦️ Weather Forecast & Rainfall Prediction App")
st.write(
    "Enter a city name to fetch current weather conditions and generate "
    "machine-learning estimates."
)

FEATURES = ["Humidity", "Wind Speed (km/h)", "Pressure (millibars)"]
NUMERIC_COLUMNS = ["Temperature (C)", *FEATURES]
REQUIRED_COLUMNS = [
    "Formatted Date",
    "Temperature (C)",
    "Humidity",
    "Wind Speed (km/h)",
    "Pressure (millibars)",
    "Precip Type",
]


# ---------------------------------------------------------
# API FUNCTIONS: CITY SEARCH AND CURRENT WEATHER
# ---------------------------------------------------------
def api_get_json(base_url, params):
    """Fetch JSON from an HTTP API using Python's standard library."""
    url = base_url + "?" + urlencode(params)
    with urlopen(url, timeout=20) as response:
        return json.loads(response.read().decode("utf-8"))


@st.cache_data(ttl=3600, show_spinner=False)
def find_city(city_name):
    """Convert a city name into latitude and longitude."""
    result = api_get_json(
        "https://geocoding-api.open-meteo.com/v1/search",
        {
            "name": city_name,
            "count": 5,
            "language": "en",
            "format": "json",
            "countryCode": "IN",
        },
    )
    return result.get("results", [])


@st.cache_data(ttl=900, show_spinner=False)
def get_current_weather(latitude, longitude):
    """Get current weather parameters for the selected coordinates."""
    result = api_get_json(
        "https://api.open-meteo.com/v1/forecast",
        {
            "latitude": latitude,
            "longitude": longitude,
            "current": (
                "temperature_2m,relative_humidity_2m,"
                "wind_speed_10m,surface_pressure"
            ),
            "timezone": "auto",
            "wind_speed_unit": "kmh",
        },
    )
    if "current" not in result:
        raise ValueError("Current weather data was not returned.")
    return result["current"]
    
@st.cache_data(ttl=900)
def get_24_hour_forecast(latitude, longitude):

    result = api_get_json(
        "https://api.open-meteo.com/v1/forecast",
        {
            "latitude": latitude,
            "longitude": longitude,
            "hourly": (
                "temperature_2m,"
                "precipitation_probability,"
                "relative_humidity_2m,"
                "wind_speed_10m"
            ),
            "forecast_hours": 24,
            "timezone": "auto",
            "wind_speed_unit": "kmh"
        }
    )

    hourly = result["hourly"]

    forecast_df = pd.DataFrame({
        "Time": pd.to_datetime(hourly["time"]),
        "Temperature (°C)": hourly["temperature_2m"],
        "Rain Probability (%)": hourly[
            "precipitation_probability"
        ],
        "Humidity (%)": hourly["relative_humidity_2m"],
        "Wind Speed (km/h)": hourly["wind_speed_10m"]
    })

    return forecast_df    


# ---------------------------------------------------------
# DATASET LOADING
# ---------------------------------------------------------
@st.cache_data(show_spinner=False)
def read_weather_file(file_name, file_bytes):
    """Read a CSV file directly or the first CSV inside a ZIP file."""
    suffix = Path(file_name).suffix.lower()

    if suffix == ".csv":
        return pd.read_csv(io.BytesIO(file_bytes))

    if suffix == ".zip":
        with zipfile.ZipFile(io.BytesIO(file_bytes)) as archive:
            csv_files = [
                name for name in archive.namelist()
                if name.lower().endswith(".csv") and not name.endswith("/")
            ]
            if not csv_files:
                raise ValueError("The ZIP archive does not contain a CSV file.")
            with archive.open(csv_files[0]) as csv_file:
                return pd.read_csv(csv_file)

    raise ValueError("Upload a .csv or .zip dataset file.")


# ---------------------------------------------------------
# DATA CLEANING AND DAILY AGGREGATION
# ---------------------------------------------------------
def prepare_daily_data(raw_df):
    """Clean the Kaggle Weather History data and create daily records."""
    missing_columns = [
        col for col in REQUIRED_COLUMNS if col not in raw_df.columns
    ]
    if missing_columns:
        raise ValueError(
            "Missing required dataset columns: "
            + ", ".join(missing_columns)
        )

    df = raw_df.copy().drop_duplicates()

    df["Formatted Date"] = pd.to_datetime(
        df["Formatted Date"], utc=True, errors="coerce"
    )
    df = df.dropna(subset=["Formatted Date"]).copy()
    df["Date"] = df["Formatted Date"].dt.date

    for col in NUMERIC_COLUMNS:
        df[col] = pd.to_numeric(df[col], errors="coerce")

    df.loc[df["Pressure (millibars)"] <= 0, "Pressure (millibars)"] = np.nan

    daily_weather = (
        df.groupby("Date")
        .agg(
            {
                "Temperature (C)": "mean",
                "Humidity": "mean",
                "Wind Speed (km/h)": "mean",
                "Pressure (millibars)": "mean",
            }
        )
        .reset_index()
    )

    # Rain label is derived from Precip Type:
    # rain = 1, no rain = 0, snow/mixed = excluded.
    def make_rain_label(values):
        types = set(
            values.dropna().astype(str).str.lower().str.strip()
        )
        if "rain" in types and "snow" not in types:
            return 1
        if "snow" in types:
            return np.nan
        return 0

    daily_rain = (
        df.groupby("Date")["Precip Type"]
        .apply(make_rain_label)
        .rename("Rain")
        .reset_index()
    )

    daily = daily_weather.merge(daily_rain, on="Date", how="inner")
    daily = daily.dropna(subset=NUMERIC_COLUMNS + ["Rain"]).copy()
    daily["Rain"] = daily["Rain"].astype(int)
    daily["Date"] = pd.to_datetime(daily["Date"])
    daily = daily.sort_values("Date").reset_index(drop=True)

    if daily.empty:
        raise ValueError("No usable daily records remain after data cleaning.")
    if daily["Rain"].nunique() < 2:
        raise ValueError(
            "Rainfall classification requires both Rain and No Rain examples."
        )

    return daily


# ---------------------------------------------------------
# MODEL TRAINING AND EVALUATION
# ---------------------------------------------------------
@st.cache_data(show_spinner=False)
def train_models(daily):
    """Train Linear Regression and Gaussian Naive Bayes models."""
    X = daily[FEATURES]
    y_temperature = daily["Temperature (C)"]
    y_rain = daily["Rain"]

    # Linear Regression: temperature prediction
    X_train, X_test, y_train, y_test = train_test_split(
        X,
        y_temperature,
        test_size=0.2,
        random_state=42,
    )

    lr_model = LinearRegression()
    lr_model.fit(X_train, y_train)
    temperature_predictions = lr_model.predict(X_test)

    # Gaussian Naive Bayes: rain/no-rain classification
    class_counts = y_rain.value_counts()
    can_stratify = (
        y_rain.nunique() == 2
        and class_counts.min() >= 2
        and int(round(len(y_rain) * 0.2)) >= 2
    )

    X_train_nb, X_test_nb, y_train_nb, y_test_nb = train_test_split(
        X,
        y_rain,
        test_size=0.2,
        random_state=42,
        stratify=y_rain if can_stratify else None,
    )

    nb_model = GaussianNB()
    nb_model.fit(X_train_nb, y_train_nb)
    rain_predictions = nb_model.predict(X_test_nb)

    metrics = {
        "mae": mean_absolute_error(y_test, temperature_predictions),
        "rmse": np.sqrt(
            mean_squared_error(y_test, temperature_predictions)
        ),
        "r2": (
            r2_score(y_test, temperature_predictions)
            if len(y_test) > 1 else np.nan
        ),
        "rain_accuracy": accuracy_score(y_test_nb, rain_predictions),
        "rain_report": classification_report(
            y_test_nb,
            rain_predictions,
            labels=[0, 1],
            target_names=["No Rain", "Rain"],
            zero_division=0,
        ),
        "confusion_matrix": confusion_matrix(
            y_test_nb, rain_predictions, labels=[0, 1]
        ),
        "actual_temperature": y_test,
        "predicted_temperature": temperature_predictions,
    }

    return lr_model, nb_model, metrics


# ---------------------------------------------------------
# SIDEBAR: UPLOAD TRAINING DATASET
# ---------------------------------------------------------
st.sidebar.header("Training Dataset")
uploaded_file = st.sidebar.file_uploader(
    "Upload Kaggle Weather History dataset",
    type=["csv", "zip"],
)

st.sidebar.info(
    "Upload the historical dataset once the app opens. "
    "After the models are trained, users only need to enter a city name."
)

if uploaded_file is None:
    st.info(
        "Please upload your Kaggle Weather History CSV or ZIP file "
        "using the sidebar to start the application."
    )
    st.markdown(
        """
        **Required CSV columns**
        - `Formatted Date`
        - `Temperature (C)`
        - `Humidity`
        - `Wind Speed (km/h)`
        - `Pressure (millibars)`
        - `Precip Type`
        """
    )
    st.stop()

try:
    with st.spinner("Loading and preparing the dataset..."):
        raw_data = read_weather_file(
            uploaded_file.name,
            uploaded_file.getvalue(),
        )
        daily_data = prepare_daily_data(raw_data)
except Exception as error:
    st.error(f"Dataset loading error: {error}")
    st.stop()

try:
    with st.spinner("Training machine-learning models..."):
        lr_model, nb_model, model_metrics = train_models(daily_data)
except Exception as error:
    st.error(f"Model training error: {error}")
    st.stop()

st.success("Dataset prepared and both machine-learning models trained.")

info1, info2, info3 = st.columns(3)
info1.metric("Hourly records", f"{len(raw_data):,}")
info2.metric("Daily records used", f"{len(daily_data):,}")
info3.metric("Rainy days in dataset", f"{int(daily_data['Rain'].sum()):,}")


# ---------------------------------------------------------
# CITY-BASED PREDICTION
# ---------------------------------------------------------
st.divider()
st.header("1. City-Based Weather Prediction")
st.write(
    "Enter a city name. The app automatically fetches current humidity, "
    "wind speed and pressure."
)

with st.form("city_weather_form"):
    city_name = st.text_input(
        "Enter City Name",
        placeholder="Example: Hyderabad",
    )
    search_clicked = st.form_submit_button(
        "Get Weather & Predict",
        type="primary",
    )

if search_clicked:
    if not city_name.strip():
        st.warning("Please enter a city name.")
    else:
        try:
            with st.spinner("Searching for the city..."):
                city_results = find_city(city_name.strip())

            if not city_results:
                st.error("City not found. Please check the spelling.")
            else:
                # The geocoding request is restricted to India.
                city = city_results[0]
                latitude = city["latitude"]
                longitude = city["longitude"]

                city_parts = [
                    city.get("name"),
                    city.get("admin1"),
                    city.get("country"),
                ]
                city_label = ", ".join(
                    str(part) for part in city_parts if part
                )

                with st.spinner("Fetching current weather data..."):
                    current_weather = get_current_weather(
                        latitude,
                        longitude,
                    )
                    hourly_forecast = get_24_hour_forecast(
                        latitude,
                        longitude
                    )

                humidity_percent = float(
                    current_weather["relative_humidity_2m"]
                )
                wind_speed = float(
                    current_weather["wind_speed_10m"]
                )
                pressure_hpa = float(
                    current_weather["surface_pressure"]
                )

                # Kaggle dataset humidity is a fraction from 0 to 1.
                # Open-Meteo returns humidity as a percentage.
                model_input = pd.DataFrame(
                    [
                        {
                            "Humidity": humidity_percent / 100.0,
                            "Wind Speed (km/h)": wind_speed,
                            "Pressure (millibars)": pressure_hpa,
                        }
                    ],
                    columns=FEATURES,
                )

                estimated_temperature = float(
                    lr_model.predict(model_input)[0]
                )
                rain_prediction = int(
                    nb_model.predict(model_input)[0]
                )

                rain_probabilities = nb_model.predict_proba(model_input)[0]
                rain_class_index = list(nb_model.classes_).index(1)
                rain_probability = float(
                    rain_probabilities[rain_class_index] * 100
                )

                st.subheader(f"Current Weather Inputs: {city_label}")

                weather1, weather2, weather3, weather4 = st.columns(4)
                weather1.metric("Humidity", f"{humidity_percent:.0f}%")
                weather2.metric("Wind Speed", f"{wind_speed:.1f} km/h")
                weather3.metric("Pressure", f"{pressure_hpa:.1f} hPa")

                api_temperature = current_weather.get("temperature_2m")
                if api_temperature is not None:
                    weather4.metric(
                        "API Current Temperature",
                        f"{float(api_temperature):.1f} °C",
                    )
                else:
                    weather4.metric("API Current Temperature", "Unavailable")

                st.subheader("Machine Learning Prediction Results")

                result1, result2, result3 = st.columns(3)
                result1.metric(
                    "ML Estimated Temperature",
                    f"{estimated_temperature:.2f} °C",
                )
                result2.metric(
                    "Rain Classification",
                    "🌧️ Rain" if rain_prediction == 1 else "☀️ No Rain",
                )
                results3.metric(
                    "ML Model Probability (Not Actual Forecast)",
                    f"{rain_probability:.1f}%"
                )

                st.caption(
                    f"Weather data timestamp: "
                    f"{current_weather.get('time', 'Not provided')}"
                )

                st.warning(
                    "These ML outputs are estimates based on a model trained "
                    "with historical Kaggle data. They are not an official "
                    "future weather forecast. The Naive Bayes probability is "
                    "not guaranteed to be calibrated."
                )
                st.divider()

                st.header("Next 24 Hours Weather Forecast")
                max_rain_probability = hourly_forecast["Rain Probability (%)"].max()

                st.metric(
                    "Highest Rain Probability in Next 24 Hours (API)",
                    f"{max_rain_probability:.0f}%"
                )
                
                st.subheader("Hourly Temperature")
                st.line_chart(
                    hourly_forecast.set_index("Time")[
                        "Temperature (°C)"
                    ]
                )
                
                st.subheader("Rain Probability")
                st.bar_chart(
                    hourly_forecast.set_index("Time")[
                        "Rain Probability (%)"
                    ]
                )
                
                st.subheader("Hourly Weather Details")
                
                st.dataframe(
                    hourly_forecast,
                    use_container_width=True,
                    hide_index=True
                )

        except Exception as error:
            st.error(
                "Unable to retrieve weather data or generate predictions. "
                f"Details: {error}"
            )


# ---------------------------------------------------------
# MODEL EVALUATION
# ---------------------------------------------------------
st.divider()
st.header("2. Model Evaluation")

metric1, metric2, metric3, metric4 = st.columns(4)
metric1.metric("Temperature MAE", f"{model_metrics['mae']:.3f}")
metric2.metric("Temperature RMSE", f"{model_metrics['rmse']:.3f}")
metric3.metric("Temperature R²", f"{model_metrics['r2']:.3f}")
metric4.metric(
    "Rain Classification Accuracy",
    f"{model_metrics['rain_accuracy']:.1%}",
)

with st.expander("Rainfall Classification Report"):
    st.text(model_metrics["rain_report"])

with st.expander("Rainfall Confusion Matrix"):
    confusion_df = pd.DataFrame(
        model_metrics["confusion_matrix"],
        index=["Actual No Rain", "Actual Rain"],
        columns=["Predicted No Rain", "Predicted Rain"],
    )
    st.dataframe(confusion_df)


# ---------------------------------------------------------
# DATA VISUALIZATION
# ---------------------------------------------------------
st.divider()
st.header("3. Weather Data Visualizations")

chart1, chart2 = st.columns(2)

with chart1:
    st.subheader("Daily Temperature Distribution")
    fig, ax = plt.subplots(figsize=(7, 4))
    ax.hist(
        daily_data["Temperature (C)"].dropna(),
        bins=30,
        edgecolor="black",
    )
    ax.set_xlabel("Temperature (°C)")
    ax.set_ylabel("Number of Days")
    ax.grid(alpha=0.2)
    st.pyplot(fig)
    plt.close(fig)

with chart2:
    st.subheader("Humidity vs Temperature")
    fig, ax = plt.subplots(figsize=(7, 4))
    ax.scatter(
        daily_data["Humidity"],
        daily_data["Temperature (C)"],
        alpha=0.35,
    )
    ax.set_xlabel("Humidity")
    ax.set_ylabel("Temperature (°C)")
    ax.grid(alpha=0.2)
    st.pyplot(fig)
    plt.close(fig)

chart3, chart4 = st.columns(2)

with chart3:
    st.subheader("Rain vs No Rain Distribution")
    rain_counts = (
        daily_data["Rain"]
        .map({0: "No Rain", 1: "Rain"})
        .value_counts()
    )
    fig, ax = plt.subplots(figsize=(7, 4))
    ax.bar(rain_counts.index, rain_counts.values)
    ax.set_ylabel("Number of Days")
    st.pyplot(fig)
    plt.close(fig)

with chart4:
    st.subheader("Actual vs Predicted Temperature")
    fig, ax = plt.subplots(figsize=(7, 4))
    ax.scatter(
        model_metrics["actual_temperature"],
        model_metrics["predicted_temperature"],
        alpha=0.5,
    )
    low = min(
        float(np.min(model_metrics["actual_temperature"])),
        float(np.min(model_metrics["predicted_temperature"])),
    )
    high = max(
        float(np.max(model_metrics["actual_temperature"])),
        float(np.max(model_metrics["predicted_temperature"])),
    )
    ax.plot([low, high], [low, high], linestyle="--")
    ax.set_xlabel("Actual Temperature (°C)")
    ax.set_ylabel("Predicted Temperature (°C)")
    ax.grid(alpha=0.2)
    st.pyplot(fig)
    plt.close(fig)


# ---------------------------------------------------------
# LAST SEVEN AVAILABLE HISTORICAL DAYS
# ---------------------------------------------------------
st.divider()
st.header("4. Recent 7 Days in the Uploaded Dataset")

recent_days = daily_data.sort_values("Date").tail(7).copy()

st.dataframe(
    recent_days[
        [
            "Date",
            "Temperature (C)",
            "Humidity",
            "Wind Speed (km/h)",
            "Pressure (millibars)",
            "Rain",
        ]
    ].sort_values("Date", ascending=False),
    use_container_width=True,
    hide_index=True,
)

fig, ax = plt.subplots(figsize=(10, 4))
ax.plot(
    recent_days["Date"].dt.strftime("%d %b"),
    recent_days["Temperature (C)"],
    marker="o",
    linewidth=2,
)
ax.set_title("Last 7 Available Historical Days - Temperature")
ax.set_xlabel("Date")
ax.set_ylabel("Temperature (°C)")
ax.tick_params(axis="x", rotation=25)
ax.grid(alpha=0.25)
fig.tight_layout()
st.pyplot(fig)
plt.close(fig)


# ---------------------------------------------------------
# FOOTER AND DATA SOURCE NOTE
# ---------------------------------------------------------
st.caption(
    "Current weather and city search are provided by Open-Meteo. "
    "The historical charts show the last seven available dates in the "
    "uploaded dataset; they are not a future seven-day forecast. "
    "Open-Meteo data is provided under CC BY 4.0."
)

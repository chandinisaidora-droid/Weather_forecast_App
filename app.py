import io
import zipfile
from pathlib import Path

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

st.set_page_config(
    page_title="Weather Forecast & Rainfall Prediction",
    page_icon="🌦️",
    layout="wide",
)

st.title("🌦️ Weather Forecast & Rainfall Prediction App")
st.caption(
    "Machine Learning project using Linear Regression and Gaussian Naive Bayes"
)

FEATURES = ["Humidity", "Wind Speed (km/h)", "Pressure (millibars)"]
NUMERIC_COLUMNS = ["Temperature (C)", *FEATURES]
REQUIRED_COLUMNS = ["Formatted Date", *NUMERIC_COLUMNS, "Precip Type"]


@st.cache_data(show_spinner=False)
def read_weather_file(file_name: str, file_bytes: bytes) -> pd.DataFrame:
    """Read a weather CSV, either directly or from a ZIP archive."""
    suffix = Path(file_name).suffix.lower()

    if suffix == ".csv":
        return pd.read_csv(io.BytesIO(file_bytes))

    if suffix == ".zip":
        with zipfile.ZipFile(io.BytesIO(file_bytes)) as archive:
            csv_names = [
                name for name in archive.namelist()
                if name.lower().endswith(".csv") and not name.endswith("/")
            ]
            if not csv_names:
                raise ValueError("The ZIP file does not contain a CSV file.")

            # Use the first CSV found in the archive.
            with archive.open(csv_names[0]) as csv_file:
                return pd.read_csv(csv_file)

    raise ValueError("Please upload a .csv or .zip dataset file.")


def prepare_daily_data(raw_df: pd.DataFrame) -> pd.DataFrame:
    """Clean hourly records and aggregate them into daily weather records."""
    missing = [col for col in REQUIRED_COLUMNS if col not in raw_df.columns]
    if missing:
        raise ValueError(
            "Dataset is missing required columns: " + ", ".join(missing)
        )

    df = raw_df.copy()
    df = df.drop_duplicates()

    df["Formatted Date"] = pd.to_datetime(
        df["Formatted Date"], utc=True, errors="coerce"
    )
    df = df.dropna(subset=["Formatted Date"]).copy()
    df["Date"] = df["Formatted Date"].dt.date

    for col in NUMERIC_COLUMNS:
        df[col] = pd.to_numeric(df[col], errors="coerce")

    df.loc[df["Pressure (millibars)"] <= 0, "Pressure (millibars)"] = np.nan

    daily = (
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

    def rain_label(values):
        values = set(
            values.dropna().astype(str).str.lower().str.strip()
        )
        if "rain" in values and "snow" not in values:
            return 1
        if "snow" in values:
            return np.nan
        return 0

    rain_daily = (
        df.groupby("Date")["Precip Type"]
        .apply(rain_label)
        .rename("Rain")
        .reset_index()
    )

    daily = daily.merge(rain_daily, on="Date", how="inner")
    daily = daily.dropna(subset=NUMERIC_COLUMNS + ["Rain"]).copy()
    daily["Rain"] = daily["Rain"].astype(int)
    daily["Date"] = pd.to_datetime(daily["Date"])

    if daily.empty:
        raise ValueError("No usable daily records remain after cleaning.")

    if daily["Rain"].nunique() < 2:
        raise ValueError(
            "Rainfall classification needs both Rain and No Rain examples. "
            "The uploaded dataset currently contains only one class after cleaning."
        )

    return daily.sort_values("Date").reset_index(drop=True)


@st.cache_data(show_spinner=False)
def train_models(daily: pd.DataFrame):
    """Train both models and return metrics and predictions."""
    X = daily[FEATURES]
    y_temp = daily["Temperature (C)"]
    y_rain = daily["Rain"]

    X_train, X_test, y_train, y_test = train_test_split(
        X, y_temp, test_size=0.2, random_state=42
    )
    lr_model = LinearRegression()
    lr_model.fit(X_train, y_train)
    temp_pred = lr_model.predict(X_test)

    # Stratify only when both classes have enough samples for a split.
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
    rain_pred = nb_model.predict(X_test_nb)

    metrics = {
        "mae": mean_absolute_error(y_test, temp_pred),
        "rmse": np.sqrt(mean_squared_error(y_test, temp_pred)),
        "r2": r2_score(y_test, temp_pred) if len(y_test) > 1 else np.nan,
        "rain_accuracy": accuracy_score(y_test_nb, rain_pred),
        "rain_report": classification_report(
            y_test_nb,
            rain_pred,
            labels=[0, 1],
            target_names=["No Rain", "Rain"],
            zero_division=0,
            output_dict=False,
        ),
        "confusion": confusion_matrix(y_test_nb, rain_pred, labels=[0, 1]),
        "actual_temp": y_test,
        "predicted_temp": temp_pred,
    }

    return lr_model, nb_model, metrics


st.sidebar.header("1. Upload Dataset")
uploaded_file = st.sidebar.file_uploader(
    "Upload your weather dataset (.zip or .csv)",
    type=["zip", "csv"],
)

st.sidebar.info(
    "Upload the Kaggle Weather History dataset. "
    "The file must contain Formatted Date, Temperature (C), Humidity, "
    "Wind Speed (km/h), Pressure (millibars), and Precip Type."
)

if uploaded_file is None:
    st.info("Please upload your weather dataset from the sidebar to start.")
    st.markdown(
        """
        **Expected dataset columns**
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
    with st.spinner("Loading and preparing the weather dataset..."):
        raw_data = read_weather_file(
            uploaded_file.name, uploaded_file.getvalue()
        )
        daily = prepare_daily_data(raw_data)
except Exception as exc:
    st.error(f"Could not load the dataset: {exc}")
    st.stop()

try:
    with st.spinner("Training the machine learning models..."):
        lr_model, nb_model, metrics = train_models(daily)
except Exception as exc:
    st.error(f"Model training failed: {exc}")
    st.stop()

st.success("Dataset processed and both machine learning models trained successfully.")

col1, col2, col3 = st.columns(3)
col1.metric("Hourly records", f"{len(raw_data):,}")
col2.metric("Daily records used", f"{len(daily):,}")
col3.metric("Rainy days", f"{int(daily['Rain'].sum()):,}")

st.divider()
st.header("2. Weather Prediction")

with st.form("prediction_form"):
    c1, c2, c3 = st.columns(3)
    humidity = c1.slider("Humidity", 0.0, 1.0, 0.70, 0.01)
    wind_speed = c2.number_input(
        "Wind Speed (km/h)", min_value=0.0, value=10.0, step=0.5
    )
    pressure = c3.number_input(
        "Pressure (millibars)", min_value=0.1, value=1013.0, step=1.0
    )
    submitted = st.form_submit_button("🌤️ Predict Weather", type="primary")

if submitted:
    input_data = pd.DataFrame(
        [{
            "Humidity": float(humidity),
            "Wind Speed (km/h)": float(wind_speed),
            "Pressure (millibars)": float(pressure),
        }],
        columns=FEATURES,
    )

    predicted_temp = float(lr_model.predict(input_data)[0])
    predicted_rain = int(nb_model.predict(input_data)[0])
    probabilities = nb_model.predict_proba(input_data)[0]
    rain_class_index = list(nb_model.classes_).index(1)
    rain_probability = float(probabilities[rain_class_index] * 100)

    r1, r2, r3 = st.columns(3)
    r1.metric("Predicted Temperature", f"{predicted_temp:.2f} °C")
    r2.metric(
        "Rainfall Classification",
        "🌧️ Rain Expected" if predicted_rain == 1 else "☀️ No Rain Expected",
    )
    r3.metric("Estimated Rain Probability", f"{rain_probability:.1f}%")

    st.caption(
        "Rain probability is the Gaussian Naive Bayes model's estimated "
        "class probability, not a guarantee of actual rainfall."
    )

st.divider()
st.header("3. Model Evaluation")

m1, m2, m3, m4 = st.columns(4)
m1.metric("Temperature MAE", f"{metrics['mae']:.3f}")
m2.metric("Temperature RMSE", f"{metrics['rmse']:.3f}")
m3.metric("Temperature R²", f"{metrics['r2']:.3f}")
m4.metric("Rain Classification Accuracy", f"{metrics['rain_accuracy']:.1%}")

with st.expander("Rainfall classification report"):
    st.text(metrics["rain_report"])

with st.expander("Rainfall confusion matrix"):
    st.dataframe(
        pd.DataFrame(
            metrics["confusion"],
            index=["Actual No Rain", "Actual Rain"],
            columns=["Predicted No Rain", "Predicted Rain"],
        )
    )

st.divider()
st.header("4. Weather Data Visualizations")

g1, g2 = st.columns(2)

with g1:
    st.subheader("Daily Temperature Distribution")
    fig, ax = plt.subplots(figsize=(7, 4))
    ax.hist(daily["Temperature (C)"].dropna(), bins=30, edgecolor="black")
    ax.set_xlabel("Temperature (°C)")
    ax.set_ylabel("Number of days")
    ax.grid(alpha=0.2)
    st.pyplot(fig)
    plt.close(fig)

with g2:
    st.subheader("Humidity vs Temperature")
    fig, ax = plt.subplots(figsize=(7, 4))
    ax.scatter(
        daily["Humidity"],
        daily["Temperature (C)"],
        alpha=0.35,
    )
    ax.set_xlabel("Humidity")
    ax.set_ylabel("Temperature (°C)")
    ax.grid(alpha=0.2)
    st.pyplot(fig)
    plt.close(fig)

g3, g4 = st.columns(2)

with g3:
    st.subheader("Rain vs No Rain Distribution")
    rain_counts = daily["Rain"].map({0: "No Rain", 1: "Rain"}).value_counts()
    fig, ax = plt.subplots(figsize=(7, 4))
    ax.bar(rain_counts.index, rain_counts.values)
    ax.set_ylabel("Number of days")
    st.pyplot(fig)
    plt.close(fig)

with g4:
    st.subheader("Actual vs Predicted Temperature")
    fig, ax = plt.subplots(figsize=(7, 4))
    ax.scatter(metrics["actual_temp"], metrics["predicted_temp"], alpha=0.5)
    min_value = min(
        float(np.min(metrics["actual_temp"])),
        float(np.min(metrics["predicted_temp"])),
    )
    max_value = max(
        float(np.max(metrics["actual_temp"])),
        float(np.max(metrics["predicted_temp"])),
    )
    ax.plot([min_value, max_value], [min_value, max_value], linestyle="--")
    ax.set_xlabel("Actual Temperature (°C)")
    ax.set_ylabel("Predicted Temperature (°C)")
    ax.grid(alpha=0.2)
    st.pyplot(fig)
    plt.close(fig)

st.divider()
st.header("5. Recent 7 Days in the Dataset")
recent = daily.sort_values("Date").tail(7).copy()

if not recent.empty:
    st.dataframe(
        recent[
            ["Date", "Temperature (C)", "Humidity", "Wind Speed (km/h)",
             "Pressure (millibars)", "Rain"]
        ].sort_values("Date", ascending=False),
        use_container_width=True,
        hide_index=True,
    )

    fig, ax = plt.subplots(figsize=(10, 4))
    ax.plot(
        recent["Date"].dt.strftime("%d %b"),
        recent["Temperature (C)"],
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

st.caption(
    "Note: This app uses historical dataset records. The recent 7 days shown "
    "are the last seven available dates in the uploaded dataset, not live "
    "weather updates or a future forecast."
)

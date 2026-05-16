import os
from pathlib import Path

import numpy as np
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import RandomForestRegressor
from sklearn.linear_model import LinearRegression
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler


st.set_page_config(
    page_title="Beijing Air Quality Analysis",
    page_icon="AQ",
    layout="wide",
)


SELECTED_STATIONS = {
    "Dongsi": "Inner / urban",
    "Tiantan": "Inner / urban",
    "Changping": "Outer / suburban",
    "Huairou": "Outer / suburban",
}

# Required assessment selection: 2 inner/urban and 2 outer/suburban stations.
DATA_FILES = {
    station: f"PRSA_Data_{station}_20130301-20170228.csv"
    for station in SELECTED_STATIONS
}

# Search these folders so the app works in GitHub/Colab and local development.
LOCAL_DATA_PATHS = [
    Path("data"),
    Path("../Assessment data"),
]

# Main pollutant and weather variables used in EDA and modelling.
POLLUTANT_COLUMNS = ["PM2.5", "PM10", "SO2", "NO2", "CO", "O3"]
WEATHER_COLUMNS = ["TEMP", "PRES", "DEWP", "RAIN", "WSPM"]
NUMERIC_COLUMNS = POLLUTANT_COLUMNS + WEATHER_COLUMNS

# Displayed in the Dataset page to satisfy the data-understanding requirement.
COLUMN_DESCRIPTIONS = {
    "year": "Observation year",
    "month": "Observation month",
    "day": "Observation day",
    "hour": "Observation hour using 24-hour format",
    "PM2.5": "Fine particulate matter concentration",
    "PM10": "Coarse particulate matter concentration",
    "SO2": "Sulphur dioxide concentration",
    "NO2": "Nitrogen dioxide concentration",
    "CO": "Carbon monoxide concentration",
    "O3": "Ozone concentration",
    "TEMP": "Temperature",
    "PRES": "Atmospheric pressure",
    "DEWP": "Dew point temperature",
    "RAIN": "Rainfall",
    "wd": "Wind direction",
    "WSPM": "Wind speed",
    "station": "Monitoring station name",
    "station_type": "Urban/suburban category used for comparison",
    "datetime": "Combined timestamp engineered from year, month, day, and hour",
    "season": "Engineered season feature",
    "PM2.5_level": "Engineered PM2.5 pollution category",
}
WIND_ORDER = [
    "N",
    "NNE",
    "NE",
    "ENE",
    "E",
    "ESE",
    "SE",
    "SSE",
    "S",
    "SSW",
    "SW",
    "WSW",
    "W",
    "WNW",
    "NW",
    "NNW",
]


def make_encoder():
    # Keep compatibility with old and new scikit-learn versions.
    try:
        return OneHotEncoder(handle_unknown="ignore", sparse_output=False)
    except TypeError:
        return OneHotEncoder(handle_unknown="ignore", sparse=False)


def find_local_file(filename):
    # Return the first matching CSV path from the known data folders.
    for folder in LOCAL_DATA_PATHS:
        candidate = folder / filename
        if candidate.exists():
            return candidate
    return None


@st.cache_data(show_spinner=False)
def load_local_data():
    # Load and merge the selected station files from the data folder.
    frames = []

    for station, filename in DATA_FILES.items():
        path = find_local_file(filename)
        if path is None:
            continue

        frame = pd.read_csv(path, na_values=["NA", "NaN", ""])
        frame["station"] = station
        frame["station_type"] = SELECTED_STATIONS[station]
        frames.append(frame)

    if not frames:
        return pd.DataFrame()

    return pd.concat(frames, ignore_index=True)


def load_uploaded_data(uploaded_files):
    # Sidebar upload fallback for users who do not have a local data folder.
    if not uploaded_files:
        return pd.DataFrame()

    frames = []
    uploaded_by_name = {file.name: file for file in uploaded_files}

    for station, filename in DATA_FILES.items():
        uploaded_file = uploaded_by_name.get(filename)
        if uploaded_file is None:
            continue

        frame = pd.read_csv(uploaded_file, na_values=["NA", "NaN", ""])
        frame["station"] = station
        frame["station_type"] = SELECTED_STATIONS[station]
        frames.append(frame)

    if not frames:
        return pd.DataFrame()

    return pd.concat(frames, ignore_index=True)


@st.cache_data(show_spinner=False)
def prepare_data(raw_df):
    # Clean the merged dataframe and create engineered features for analysis.
    df = raw_df.copy()

    df.columns = [column.strip() for column in df.columns]
    df = df.drop_duplicates()

    df["datetime"] = pd.to_datetime(
        df[["year", "month", "day", "hour"]],
        errors="coerce",
    )
    df = df.dropna(subset=["datetime", "station"])
    df = df.sort_values(["station", "datetime"]).reset_index(drop=True)

    # Convert pollutant/weather columns to numeric before imputation.
    for column in NUMERIC_COLUMNS:
        df[column] = pd.to_numeric(df[column], errors="coerce")

    # Interpolate gaps separately within each station's time series.
    df[NUMERIC_COLUMNS] = (
        df.groupby("station", group_keys=False)[NUMERIC_COLUMNS]
        .apply(lambda group: group.interpolate(limit_direction="both"))
    )

    # Fill any remaining gaps with median values.
    for column in NUMERIC_COLUMNS:
        df[column] = df[column].fillna(df[column].median())

    # Add time and category features used by the visualisations and model.
    df["wd"] = df["wd"].fillna("Unknown")
    df["year"] = df["datetime"].dt.year
    df["month"] = df["datetime"].dt.month
    df["day"] = df["datetime"].dt.day
    df["hour"] = df["datetime"].dt.hour
    df["dayofweek"] = df["datetime"].dt.dayofweek
    df["date"] = df["datetime"].dt.date
    df["season"] = df["month"].map(
        {
            12: "Winter",
            1: "Winter",
            2: "Winter",
            3: "Spring",
            4: "Spring",
            5: "Spring",
            6: "Summer",
            7: "Summer",
            8: "Summer",
            9: "Autumn",
            10: "Autumn",
            11: "Autumn",
        }
    )

    df["PM2.5_level"] = pd.cut(
        df["PM2.5"],
        bins=[-np.inf, 35, 75, 115, 150, 250, np.inf],
        labels=["Good", "Moderate", "Light", "Moderate-heavy", "Heavy", "Severe"],
    )

    if "No" in df.columns:
        df = df.drop(columns=["No"])

    return df


def show_header():
    st.title("Beijing Air Quality Analysis and PM2.5 Prediction")
    st.caption(
        "CMP7005 PRAC1 web application using Streamlit. "
        "Selected stations: Dongsi, Tiantan, Changping, and Huairou."
    )


def show_sidebar():
    st.sidebar.header("Navigation")
    page = st.sidebar.radio(
        "Choose section",
        ["Dataset", "Visualisations", "Model Outputs"],
    )

    st.sidebar.header("Data source")
    uploaded_files = st.sidebar.file_uploader(
        "Upload the four selected CSV files if local data is not available",
        type=["csv"],
        accept_multiple_files=True,
    )

    st.sidebar.info(
        "Use 2 inner stations and 2 outer stations as required by the brief."
    )

    return page, uploaded_files


def metric_row(df):
    cols = st.columns(4)
    cols[0].metric("Rows", f"{len(df):,}")
    cols[1].metric("Columns", f"{df.shape[1]:,}")
    cols[2].metric("Stations", df["station"].nunique())
    cols[3].metric("Missing values", f"{int(df.isna().sum().sum()):,}")


def show_dataset_page(df, raw_df):
    # Covers Task 1 plus Task 2.1 and 2.2 in the assessment brief.
    st.subheader("Task 1 and Task 2.1: Dataset Section")
    metric_row(df)

    st.markdown("### Data Preview")
    st.dataframe(df.head(200), use_container_width=True)

    st.markdown("### Column Descriptions, Data Types, and Missing Values")
    raw_missing = raw_df.isna().sum()
    dtype_df = pd.DataFrame(
        {
            "Column": df.columns,
            "Description": [COLUMN_DESCRIPTIONS.get(column, "Dataset variable") for column in df.columns],
            "Data type": [str(dtype) for dtype in df.dtypes],
            "Raw missing values": [int(raw_missing.get(column, 0)) for column in df.columns],
            "Cleaned missing values": df.isna().sum().values,
        }
    )
    st.dataframe(dtype_df, use_container_width=True)

    st.markdown("### Missing Values Before Cleaning")
    missing_raw = raw_missing[raw_missing > 0].sort_values(ascending=False).reset_index()
    missing_raw.columns = ["Column", "Missing values"]
    if missing_raw.empty:
        st.info("No missing values found in the raw selected files.")
    else:
        fig_missing = px.bar(
            missing_raw,
            x="Column",
            y="Missing values",
            title="Raw missing values by column before preprocessing",
        )
        st.plotly_chart(fig_missing, use_container_width=True)

    st.markdown("### Statistical Summary")
    st.dataframe(df[NUMERIC_COLUMNS].describe().T, use_container_width=True)


def show_visualisation_page(df):
    # Covers univariate, bivariate, multivariate, temporal, and weather EDA.
    st.subheader("Task 2.3: Statistical Analysis and Visualisation")

    selected_stations = st.multiselect(
        "Choose stations",
        sorted(df["station"].unique()),
        default=sorted(df["station"].unique()),
    )
    filtered = df[df["station"].isin(selected_stations)]

    if filtered.empty:
        st.warning("Select at least one station to show visualisations.")
        return

    st.markdown("### Temporal Analysis: Monthly PM2.5 Trend")
    monthly = (
        filtered.set_index("datetime")
        .groupby("station")["PM2.5"]
        .resample("ME")
        .mean()
        .reset_index()
    )
    fig_monthly = px.line(
        monthly,
        x="datetime",
        y="PM2.5",
        color="station",
        markers=False,
        title="Monthly average PM2.5 by station",
    )
    st.plotly_chart(fig_monthly, use_container_width=True)

    left, right = st.columns(2)

    with left:
        st.markdown("### Univariate Analysis: Pollutant Distribution")
        pollutant = st.selectbox("Select pollutant", POLLUTANT_COLUMNS)
        fig_box = px.box(
            filtered,
            x="station",
            y=pollutant,
            color="station_type",
            title=f"{pollutant} distribution by station",
        )
        st.plotly_chart(fig_box, use_container_width=True)

    with right:
        st.markdown("### Station Comparison: Pollutant Means")
        pollutant_means = (
            filtered.groupby("station")[POLLUTANT_COLUMNS].mean().reset_index()
        )
        pollutant_long = pollutant_means.melt(
            id_vars="station",
            var_name="Pollutant",
            value_name="Mean value",
        )
        fig_bar = px.bar(
            pollutant_long,
            x="Pollutant",
            y="Mean value",
            color="station",
            barmode="group",
            title="Average pollutant levels",
        )
        st.plotly_chart(fig_bar, use_container_width=True)

    hist_left, hist_right = st.columns(2)

    with hist_left:
        st.markdown("### Univariate Analysis: Histogram")
        hist_variable = st.selectbox(
            "Variable for histogram",
            NUMERIC_COLUMNS,
            index=0,
        )
        fig_hist = px.histogram(
            filtered,
            x=hist_variable,
            color="station_type",
            marginal="box",
            nbins=60,
            opacity=0.72,
            title=f"Distribution of {hist_variable} by station type",
        )
        st.plotly_chart(fig_hist, use_container_width=True)

    with hist_right:
        st.markdown("### Bivariate Analysis: NO2 vs O3")
        sample_no2 = filtered.sample(min(len(filtered), 6000), random_state=7)
        fig_no2_o3 = px.scatter(
            sample_no2,
            x="NO2",
            y="O3",
            color="station",
            opacity=0.45,
            trendline="ols",
            title="NO2 vs O3 relationship by station",
        )
        st.plotly_chart(fig_no2_o3, use_container_width=True)

    st.markdown("### Multivariable Analysis: Seasonal Pollutant Fingerprint")
    seasonal = (
        filtered.groupby(["season", "station_type"])[POLLUTANT_COLUMNS]
        .mean()
        .reset_index()
    )
    seasonal_long = seasonal.melt(
        id_vars=["season", "station_type"],
        value_vars=POLLUTANT_COLUMNS,
        var_name="Pollutant",
        value_name="Mean concentration",
    )
    fig_seasonal = px.line(
        seasonal_long,
        x="season",
        y="Mean concentration",
        color="Pollutant",
        facet_col="station_type",
        markers=True,
        category_orders={"season": ["Spring", "Summer", "Autumn", "Winter"]},
        title="Seasonal pollutant profile for urban and suburban stations",
    )
    st.plotly_chart(fig_seasonal, use_container_width=True)

    heat_left, heat_right = st.columns(2)

    with heat_left:
        st.markdown("### Temporal Heatmap: PM2.5 Daily Cycle")
        heat_station = st.selectbox(
            "Station for hourly heatmap",
            sorted(filtered["station"].unique()),
        )
        hourly_heat = (
            filtered[filtered["station"] == heat_station]
            .pivot_table(
                index="hour",
                columns="month",
                values="PM2.5",
                aggfunc="mean",
            )
            .sort_index()
        )
        fig_hourly = px.imshow(
            hourly_heat,
            labels={"x": "Month", "y": "Hour of day", "color": "PM2.5"},
            aspect="auto",
            color_continuous_scale="YlOrRd",
            title=f"Average PM2.5 by hour and month in {heat_station}",
        )
        st.plotly_chart(fig_hourly, use_container_width=True)

    with heat_right:
        st.markdown("### Meteorological Analysis: Wind Direction Pollution Rose")
        wind = (
            filtered[filtered["wd"].isin(WIND_ORDER)]
            .groupby(["wd", "station_type"])["PM2.5"]
            .mean()
            .reset_index()
        )
        wind["wd"] = pd.Categorical(wind["wd"], categories=WIND_ORDER, ordered=True)
        wind = wind.sort_values("wd")
        fig_wind = px.bar_polar(
            wind,
            r="PM2.5",
            theta="wd",
            color="station_type",
            color_discrete_sequence=px.colors.sequential.Oranges_r,
            title="Mean PM2.5 by wind direction and station type",
        )
        st.plotly_chart(fig_wind, use_container_width=True)

    st.markdown("### Bivariate Analysis: PM2.5 and Weather")
    weather_variable = st.selectbox("Weather variable", WEATHER_COLUMNS, index=0)
    sample = filtered.sample(min(len(filtered), 6000), random_state=42)
    fig_scatter = px.scatter(
        sample,
        x=weather_variable,
        y="PM2.5",
        color="station",
        opacity=0.45,
        trendline="ols",
        title=f"PM2.5 vs {weather_variable}",
    )
    st.plotly_chart(fig_scatter, use_container_width=True)

    st.markdown("### Temporal Comparison: Urban vs Suburban Hourly Pattern")
    hourly_type = (
        filtered.groupby(["hour", "station_type"])["PM2.5"]
        .mean()
        .reset_index()
    )
    fig_hourly_type = px.area(
        hourly_type,
        x="hour",
        y="PM2.5",
        color="station_type",
        line_group="station_type",
        title="Average PM2.5 across the day by station type",
    )
    st.plotly_chart(fig_hourly_type, use_container_width=True)

    st.markdown("### Feature Engineering Output: PM2.5 Level Mix By Station")
    level_mix = (
        filtered.groupby(["station", "PM2.5_level"])
        .size()
        .reset_index(name="Count")
    )
    level_mix["Percentage"] = level_mix.groupby("station")["Count"].transform(
        lambda values: values / values.sum() * 100
    )
    fig_levels = px.bar(
        level_mix,
        x="station",
        y="Percentage",
        color="PM2.5_level",
        barmode="stack",
        title="Percentage of hours in each PM2.5 pollution level",
        category_orders={
            "PM2.5_level": [
                "Good",
                "Moderate",
                "Light",
                "Moderate-heavy",
                "Heavy",
                "Severe",
            ]
        },
    )
    st.plotly_chart(fig_levels, use_container_width=True)

    st.markdown("### Temporal Analysis: Pollution Episode Timeline")
    daily = (
        filtered.groupby(["date", "station_type"])["PM2.5"]
        .mean()
        .reset_index()
    )
    daily["Rolling 14-day PM2.5"] = daily.groupby("station_type")["PM2.5"].transform(
        lambda values: values.rolling(14, min_periods=1).mean()
    )
    threshold = daily["PM2.5"].quantile(0.9)
    fig_episode = px.line(
        daily,
        x="date",
        y="Rolling 14-day PM2.5",
        color="station_type",
        title="14-day rolling PM2.5 trend with high-pollution threshold",
    )
    fig_episode.add_hline(
        y=threshold,
        line_dash="dash",
        line_color="red",
        annotation_text="90th percentile daily PM2.5",
    )
    st.plotly_chart(fig_episode, use_container_width=True)

    st.markdown("### Multivariate Analysis: Correlation Heatmap")
    corr = filtered[NUMERIC_COLUMNS].corr()
    fig_heatmap = go.Figure(
        data=go.Heatmap(
            z=corr.values,
            x=corr.columns,
            y=corr.index,
            colorscale="RdBu",
            zmin=-1,
            zmax=1,
            colorbar={"title": "Correlation"},
        )
    )
    fig_heatmap.update_layout(title="Correlation between pollutants and weather")
    st.plotly_chart(fig_heatmap, use_container_width=True)

    st.markdown("### Multivariate Analysis: Scatter Matrix")
    matrix_sample = filtered[
        ["PM2.5", "PM10", "NO2", "O3", "TEMP", "WSPM", "station_type"]
    ].sample(min(len(filtered), 2500), random_state=21)
    fig_matrix = px.scatter_matrix(
        matrix_sample,
        dimensions=["PM2.5", "PM10", "NO2", "O3", "TEMP", "WSPM"],
        color="station_type",
        title="Scatter matrix of selected pollutants and weather variables",
    )
    fig_matrix.update_traces(diagonal_visible=False, showupperhalf=False)
    st.plotly_chart(fig_matrix, use_container_width=True)


@st.cache_data(show_spinner=False)
def train_models(df, sample_size):
    # Train two regression models so their PM2.5 prediction scores can be compared.
    feature_columns = [
        "PM10",
        "SO2",
        "NO2",
        "CO",
        "O3",
        "TEMP",
        "PRES",
        "DEWP",
        "RAIN",
        "WSPM",
        "hour",
        "month",
        "dayofweek",
        "station",
        "wd",
    ]

    model_df = df[feature_columns + ["PM2.5"]].dropna()
    if len(model_df) > sample_size:
        model_df = model_df.sample(sample_size, random_state=42)

    X = model_df[feature_columns]
    y = model_df["PM2.5"]

    X_train, X_test, y_train, y_test = train_test_split(
        X,
        y,
        test_size=0.2,
        random_state=42,
    )

    # Linear regression uses scaled numeric data; Random Forest can use raw numeric data.
    numeric_features = [column for column in feature_columns if column not in ["station", "wd"]]
    categorical_features = ["station", "wd"]

    linear_preprocessor = ColumnTransformer(
        transformers=[
            ("num", StandardScaler(), numeric_features),
            ("cat", make_encoder(), categorical_features),
        ]
    )

    tree_preprocessor = ColumnTransformer(
        transformers=[
            ("num", "passthrough", numeric_features),
            ("cat", make_encoder(), categorical_features),
        ]
    )

    models = {
        "Linear Regression": Pipeline(
            steps=[
                ("preprocess", linear_preprocessor),
                ("model", LinearRegression()),
            ]
        ),
        "Random Forest": Pipeline(
            steps=[
                ("preprocess", tree_preprocessor),
                (
                    "model",
                    RandomForestRegressor(
                        n_estimators=80,
                        max_depth=18,
                        random_state=42,
                        n_jobs=-1,
                    ),
                ),
            ]
        ),
    }

    results = []
    fitted_models = {}

    for name, pipeline in models.items():
        pipeline.fit(X_train, y_train)
        predictions = pipeline.predict(X_test)
        results.append(
            {
                "Model": name,
                "MAE": mean_absolute_error(y_test, predictions),
                "RMSE": np.sqrt(mean_squared_error(y_test, predictions)),
                "R2": r2_score(y_test, predictions),
            }
        )
        fitted_models[name] = pipeline

    return pd.DataFrame(results), fitted_models, feature_columns, X_test, y_test


def show_model_page(df):
    # Covers Task 3 by showing model metrics and an interactive prediction form.
    st.subheader("Model Outputs Section")
    st.write(
        "Target variable: PM2.5. The model uses pollutant, weather, time, station, "
        "and wind direction features."
    )

    sample_size = st.slider(
        "Training sample size",
        min_value=10000,
        max_value=min(80000, len(df)),
        value=min(30000, len(df)),
        step=5000,
    )

    with st.spinner("Training models..."):
        results, models, feature_columns, X_test, y_test = train_models(df, sample_size)

    st.markdown("### Model Comparison")
    st.dataframe(results.round(3), use_container_width=True)

    best_model_name = results.sort_values("RMSE").iloc[0]["Model"]
    best_model = models[best_model_name]
    st.success(f"Best model by RMSE: {best_model_name}")

    predictions = best_model.predict(X_test)
    comparison = pd.DataFrame(
        {
            "Actual PM2.5": y_test.values,
            "Predicted PM2.5": predictions,
        }
    ).head(300)

    fig_pred = px.scatter(
        comparison,
        x="Actual PM2.5",
        y="Predicted PM2.5",
        title=f"Actual vs predicted PM2.5 ({best_model_name})",
        opacity=0.65,
    )
    fig_pred.add_shape(
        type="line",
        x0=comparison["Actual PM2.5"].min(),
        y0=comparison["Actual PM2.5"].min(),
        x1=comparison["Actual PM2.5"].max(),
        y1=comparison["Actual PM2.5"].max(),
        line={"dash": "dash", "color": "red"},
    )
    st.plotly_chart(fig_pred, use_container_width=True)

    st.markdown("### Try A Single Prediction")
    input_values = {}
    cols = st.columns(3)

    numeric_features = [column for column in feature_columns if column not in ["station", "wd"]]
    for index, column in enumerate(numeric_features):
        with cols[index % 3]:
            input_values[column] = st.number_input(
                column,
                value=float(df[column].median()),
                min_value=float(df[column].min()),
                max_value=float(df[column].max()),
            )

    input_values["station"] = st.selectbox("Station", sorted(df["station"].unique()))
    input_values["wd"] = st.selectbox("Wind direction", sorted(df["wd"].unique()))

    input_df = pd.DataFrame([input_values])[feature_columns]
    predicted_pm25 = best_model.predict(input_df)[0]
    st.metric("Predicted PM2.5", f"{predicted_pm25:.2f}")


def main():
    # Load data, preprocess it, then show the page selected in the sidebar.
    show_header()
    page, uploaded_files = show_sidebar()

    raw_df = load_uploaded_data(uploaded_files)
    if raw_df.empty:
        raw_df = load_local_data()

    if raw_df.empty:
        st.warning(
            "No data found. Put the four selected CSV files in a folder named 'data' "
            "beside app.py, or upload them using the sidebar."
        )
        st.stop()

    df = prepare_data(raw_df)

    if page == "Dataset":
        show_dataset_page(df, raw_df)
    elif page == "Visualisations":
        show_visualisation_page(df)
    else:
        show_model_page(df)


if __name__ == "__main__":
    main()

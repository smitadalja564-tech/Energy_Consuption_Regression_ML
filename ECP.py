
import pandas as pd
import numpy as np
import streamlit as st
import plotly.express as px
import pickle

from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler, OrdinalEncoder, PolynomialFeatures
from sklearn.tree import DecisionTreeRegressor
from sklearn.ensemble import RandomForestRegressor, GradientBoostingRegressor
from sklearn.linear_model import LinearRegression, Ridge, Lasso
from sklearn.svm import SVR
from sklearn.neighbors import KNeighborsRegressor
from xgboost import XGBRegressor

from sklearn.metrics import (
    mean_squared_error,
    mean_absolute_error,
    r2_score
)


# ---------------- PAGE SETTINGS ----------------

st.set_page_config(
    page_title="Energy Consumption Prediction",
    layout="wide"
)

st.title("Energy Consumption Prediction")


# ---------------- LOAD DATASET ----------------

df = pd.read_csv("D:\\Data Science\\PROJECTS_TOPS\\Machine_Learning_PRJ\\Energy_Consumption_Project\\CSV\\Energy_Consu.csv")

st.sidebar.title("MENU")

if st.sidebar.checkbox("Show Dataset"):
    st.dataframe(df)


# ---------------- EDA ----------------

if st.sidebar.checkbox("EDA"):

    eda_type = st.sidebar.selectbox(
        "Select EDA",
        ["Univariate", "Bivariate"]
    )

    if eda_type == "Univariate":

        col_name = st.sidebar.selectbox(
            "Select Column",
            df.columns
        )

        if df[col_name].dtype == "object":

            chart = px.histogram(
                df,
                x=col_name,
                title=f"Distribution of {col_name}"
            )

        else:

            chart = px.histogram(
                df,
                x=col_name,
                title=f"Distribution of {col_name}"
            )

        st.plotly_chart(chart, use_container_width=True)

    elif eda_type == "Bivariate":

        col_name = st.sidebar.selectbox(
            "Select Input Column",
            [
                "Square Footage",
                "Number of Occupants",
                "Appliances Used",
                "Average Temperature"
            ]
        )

        chart = px.scatter(
            df,
            x=col_name,
            y="Energy Consumption",
            title=f"{col_name} vs Energy Consumption"
        )

        st.plotly_chart(chart, use_container_width=True)


# ---------------- X AND Y ----------------

X = df.drop(columns=["Energy Consumption"])

Y = df["Energy Consumption"]


# ---------------- TRAIN TEST SPLIT ----------------

test_size = st.sidebar.slider(
    "Select Test Size",
    0.10,
    0.50,
    0.20
)

X_train, X_test, Y_train, Y_test = train_test_split(
    X,
    Y,
    test_size=test_size,
    random_state=47
)


# ---------------- NUMERICAL COLUMNS ----------------

num_col = [
    "Square Footage",
    "Number of Occupants",
    "Appliances Used",
    "Average Temperature"
]

cat_col = [
    "Building Type",
    "Day of Week"
]


# ---------------- SCALING ----------------

Num_train = X_train[num_col]

Num_test = X_test[num_col]

scaler = StandardScaler()

Num_train_s = scaler.fit_transform(Num_train)

Num_test_s = scaler.transform(Num_test)

Num_train_s = pd.DataFrame(
    Num_train_s,
    columns=num_col,
    index=X_train.index
)

Num_test_s = pd.DataFrame(
    Num_test_s,
    columns=num_col,
    index=X_test.index
)


# ---------------- CATEGORICAL ENCODING ----------------

Cat_train = X_train[cat_col]

Cat_test = X_test[cat_col]

Encoder = OrdinalEncoder(
    categories=[
        ["Commercial", "Industrial", "Residential"],
        ["Weekday", "Weekend"]
    ],
    handle_unknown="use_encoded_value",
    unknown_value=-1
)

cat_train_e = Encoder.fit_transform(Cat_train)

cat_test_e = Encoder.transform(Cat_test)

cat_train_e = pd.DataFrame(
    cat_train_e,
    columns=cat_col,
    index=X_train.index
)

cat_test_e = pd.DataFrame(
    cat_test_e,
    columns=cat_col,
    index=X_test.index
)


# ---------------- FINAL DATA ----------------

final_train = Num_train_s.join(cat_train_e)

final_test = Num_test_s.join(cat_test_e)


# ---------------- MODEL SELECTION ----------------

model_list = [
    "DecisionTreeRegressor",
    "RandomForestRegressor",
    "GradientBoostingRegressor",
    "LinearRegression",
    "Ridge",
    "Lasso",
    "KNeighborsRegressor",
    "XGBRegressor",
    "PolynomialFeatures",
    "SVR"
]

model_name = st.sidebar.selectbox(
    "Select Model",
    model_list
)


# ---------------- TRAIN MODEL ----------------

poly = None

if model_name == "DecisionTreeRegressor":

    model = DecisionTreeRegressor(random_state=47)

    model.fit(final_train, Y_train)


elif model_name == "RandomForestRegressor":

    model = RandomForestRegressor(random_state=47)

    model.fit(final_train, Y_train)


elif model_name == "GradientBoostingRegressor":

    model = GradientBoostingRegressor(random_state=47)

    model.fit(final_train, Y_train)


elif model_name == "LinearRegression":

    model = LinearRegression()

    model.fit(final_train, Y_train)


elif model_name == "Ridge":

    model = Ridge()

    model.fit(final_train, Y_train)


elif model_name == "Lasso":

    model = Lasso()

    model.fit(final_train, Y_train)


elif model_name == "KNeighborsRegressor":

    model = KNeighborsRegressor()

    model.fit(final_train, Y_train)


elif model_name == "XGBRegressor":

    model = XGBRegressor(
        random_state=47,
        n_estimators=100
    )

    model.fit(final_train, Y_train)


elif model_name == "PolynomialFeatures":

    poly = PolynomialFeatures(degree=2)

    final_train_poly = poly.fit_transform(final_train)

    model = LinearRegression()

    model.fit(final_train_poly, Y_train)


elif model_name == "SVR":

    model = SVR()

    model.fit(final_train, Y_train)


# ---------------- MODEL PREDICTION ----------------

if model_name == "PolynomialFeatures":

    Y_pred = model.predict(
        poly.transform(final_test)
    )

else:

    Y_pred = model.predict(final_test)


# ---------------- MODEL METRICS ----------------

st.subheader("Model Performance")

mse = mean_squared_error(Y_test, Y_pred)

rmse = np.sqrt(mse)

mae = mean_absolute_error(Y_test, Y_pred)

r2 = r2_score(Y_test, Y_pred)


col1, col2, col3, col4 = st.columns(4)

col1.metric("MSE", f"{mse:.2f}")

col2.metric("RMSE", f"{rmse:.2f}")

col3.metric("MAE", f"{mae:.2f}")

col4.metric("R2 Score", f"{r2:.4f}")


# ---------------- ACTUAL VS PREDICTED ----------------

result_df = pd.DataFrame({
    "Actual Energy Consumption": Y_test.values,
    "Predicted Energy Consumption": Y_pred
})

if st.checkbox("Show Actual and Predicted Values"):

    st.dataframe(result_df)


# ---------------- SINGLE PREDICTION ----------------

st.subheader("Predict Energy Consumption")

with st.form("prediction_form"):

    building_type = st.selectbox(
        "Building Type",
        ["Residential", "Commercial", "Industrial"]
    )

    square_footage = st.number_input(
        "Square Footage",
        min_value=0,
        value=1000
    )

    occupants = st.number_input(
        "Number of Occupants",
        min_value=0,
        value=5
    )

    appliances = st.number_input(
        "Appliances Used",
        min_value=0,
        value=10
    )

    temperature = st.number_input(
        "Average Temperature",
        value=25.0
    )

    day = st.selectbox(
        "Day of Week",
        ["Weekday", "Weekend"]
    )

    predict_button = st.form_submit_button(
        "Predict Energy Consumption"
    )


if predict_button:

    input_df = pd.DataFrame({
        "Building Type": [building_type],
        "Square Footage": [square_footage],
        "Number of Occupants": [occupants],
        "Appliances Used": [appliances],
        "Average Temperature": [temperature],
        "Day of Week": [day]
    })

    input_num = input_df[num_col]

    input_cat = input_df[cat_col]

    input_num_s = scaler.transform(input_num)

    input_cat_e = Encoder.transform(input_cat)

    input_num_s = pd.DataFrame(
        input_num_s,
        columns=num_col
    )

    input_cat_e = pd.DataFrame(
        input_cat_e,
        columns=cat_col
    )

    final_input = input_num_s.join(input_cat_e)

    if model_name == "PolynomialFeatures":

        final_input_poly = poly.transform(final_input)

        prediction = model.predict(final_input_poly)

    else:

        prediction = model.predict(final_input)

    st.success(
        f"Predicted Energy Consumption: {prediction[0]:.2f}"
    )


# ---------------- SAVE MODEL ----------------

models = {
    "pred_model": model,
    "scaler": scaler,
    "encoder": Encoder,
    "poly": poly,
    "model_name": model_name,
    "feature_columns": list(final_train.columns)
}


model_pkl = pickle.dumps(models)

st.subheader("Save Trained Model")

st.download_button(
    label="Download Model (.pkl)",
    data=model_pkl,
    file_name="energy_consumption_model.pkl",
    mime="application/octet-stream"
)

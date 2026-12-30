import streamlit as st
import pandas as pd
import numpy as np

from sklearn.model_selection import train_test_split
from sklearn.linear_model import LinearRegression
from sklearn.metrics import (
    mean_absolute_error,
    mean_squared_error,
    r2_score
)

import matplotlib.pyplot as plt


# PAGE CONFIGURATION
st.set_page_config(
    page_title="Car Price Prediction",
    page_icon="🚗",
    layout="wide"
)

st.title("🚗 Car Price Prediction")
st.subheader("Machine Learning using Linear Regression")
st.markdown("**RCA CIE Activity 1 | AD3307**")
st.markdown("---")


# LOAD DATASET
@st.cache_data
def load_data():
    return pd.read_csv("car data.csv")


try:
    df = load_data()

except Exception:
    st.error("Dataset not found. Upload car data.csv to GitHub.")
    st.stop()


# DATA PREPROCESSING
df = df.drop(columns=["Car_Name"])

df = pd.get_dummies(df, drop_first=True)

X = df.drop(columns=["Selling_Price"])
y = df["Selling_Price"]


# TRAIN TEST SPLIT
X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,
    test_size=0.2,
    random_state=42
)


# MODEL TRAINING
model = LinearRegression()
model.fit(X_train, y_train)

y_pred = model.predict(X_test)


# MODEL EVALUATION
mae = mean_absolute_error(y_test, y_pred)

mse = mean_squared_error(y_test, y_pred)

rmse = np.sqrt(mse)

r2 = r2_score(y_test, y_pred)


# SIDEBAR
st.sidebar.title("Navigation")

page = st.sidebar.radio(
    "Select Page",
    [
        "Price Prediction",
        "Dataset Analysis",
        "Model Performance",
        "About Project"
    ]
)


# PRICE PREDICTION
if page == "Price Prediction":

    st.header("Enter Car Details")

    col1, col2 = st.columns(2)

    with col1:

        year = st.number_input(
            "Manufacturing Year",
            min_value=1990,
            max_value=2026,
            value=2018
        )

        present_price = st.number_input(
            "Present Price (₹ Lakhs)",
            min_value=0.1,
            value=6.0
        )

        driven_kms = st.number_input(
            "Kilometers Driven",
            min_value=0,
            value=25000
        )

        owner = st.selectbox(
            "Previous Owners",
            [0, 1, 2, 3]
        )

    with col2:

        fuel = st.selectbox(
            "Fuel Type",
            ["Petrol", "Diesel", "CNG"]
        )

        seller = st.selectbox(
            "Seller Type",
            ["Dealer", "Individual"]
        )

        transmission = st.selectbox(
            "Transmission",
            ["Manual", "Automatic"]
        )

    st.markdown("---")

    if st.button("🚀 Predict Car Price", type="primary"):

        input_data = pd.DataFrame(
            np.zeros((1, len(X.columns))),
            columns=X.columns
        )

        input_data["Year"] = year
        input_data["Present_Price"] = present_price
        input_data["Driven_kms"] = driven_kms
        input_data["Owner"] = owner

        if fuel == "Diesel":
            input_data["Fuel_Type_Diesel"] = 1

        elif fuel == "Petrol":
            input_data["Fuel_Type_Petrol"] = 1

        if seller == "Individual":
            input_data["Selling_type_Individual"] = 1

        if transmission == "Manual":
            input_data["Transmission_Manual"] = 1

        prediction = model.predict(input_data)[0]

        st.success("Prediction Completed!")

        st.metric(
            label="Estimated Selling Price",
            value=f"₹ {prediction:.2f} Lakhs"
        )

        st.caption(
            "Estimated value is based on the trained "
            "Linear Regression model."
        )


# DATASET ANALYSIS
elif page == "Dataset Analysis":

    st.header("📊 Dataset Analysis")

    col1, col2, col3 = st.columns(3)

    col1.metric("Total Records", df.shape[0])
    col2.metric("Total Columns", df.shape[1])
    col3.metric("Missing Values", df.isnull().sum().sum())

    st.subheader("Dataset Preview")

    st.dataframe(df, use_container_width=True)

    st.subheader("Statistical Summary")

    st.dataframe(
        df.describe(),
        use_container_width=True
    )

    st.subheader("Selling Price Distribution")

    fig, ax = plt.subplots()

    ax.hist(
        df["Selling_Price"],
        bins=20,
        edgecolor="black"
    )

    ax.set_xlabel("Selling Price")
    ax.set_ylabel("Frequency")

    st.pyplot(fig)


# MODEL PERFORMANCE
elif page == "Model Performance":

    st.header("📈 Model Performance")

    col1, col2 = st.columns(2)

    col1.metric("R² Score", f"{r2:.4f}")
    col2.metric("MAE", f"{mae:.4f}")

    col3, col4 = st.columns(2)

    col3.metric("MSE", f"{mse:.4f}")
    col4.metric("RMSE", f"{rmse:.4f}")

    st.subheader("Actual vs Predicted Prices")

    fig, ax = plt.subplots()

    ax.scatter(
        y_test,
        y_pred,
        alpha=0.7
    )

    low = min(y_test.min(), y_pred.min())
    high = max(y_test.max(), y_pred.max())

    ax.plot(
        [low, high],
        [low, high],
        color="red",
        linestyle="--"
    )

    ax.set_xlabel("Actual Price")
    ax.set_ylabel("Predicted Price")

    st.pyplot(fig)

    st.subheader("Prediction Comparison")

    comparison = pd.DataFrame({
        "Actual Price": y_test.values,
        "Predicted Price": y_pred
    })

    st.dataframe(
        comparison,
        use_container_width=True
    )


# ABOUT PROJECT
elif page == "About Project":

    st.header("📚 About This Project")

    st.markdown("""
    ### Problem Statement

    To predict the selling price of a used car
    using Machine Learning.

    ### Algorithm Used

    Multiple Linear Regression.

    ### Technologies Used

    - Python
    - Pandas
    - NumPy
    - Scikit-learn
    - Matplotlib
    - Streamlit

    ### Input Features

    - Manufacturing Year
    - Present Price
    - Kilometers Driven
    - Fuel Type
    - Seller Type
    - Transmission
    - Previous Owners

    ### Evaluation Metrics

    - Mean Absolute Error (MAE)
    - Mean Squared Error (MSE)
    - Root Mean Squared Error (RMSE)
    - R² Score

    ### Conclusion

    The Linear Regression model learns
    relationships between vehicle features
    and selling prices to estimate the price
    of an unseen vehicle.
    """)


# FOOTER
st.markdown("---")

st.caption(
    "Car Price Prediction | "
    "Machine Learning Project | AD3307"
)

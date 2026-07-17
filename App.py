# Q1: Setup and Libraries

import streamlit as st
import pandas as pd
import joblib

# streamlit -> Used to create interactive web applications
# pandas -> Used for data handling and dataframe creation
# joblib -> Used to load saved ML model and preprocessing files


# Q2: Loading Model and Preprocessing Objects

model = joblib.load("LR_model.pkl")
scaler = joblib.load("scaler.pkl")
columns = joblib.load("columns.pkl")


# Q3: Page Configuration

st.set_page_config(
    page_title="House Price Predictor",
    layout="centered"
)

# Page title and layout improve the appearance of Streamlit app


# Q4: Title and Description

st.title("California House Price Predictor")

st.write("Enter house details below to predict the median house value.")


# Q5: Numerical Input Fields

longitude = st.number_input(
    "Longitude",
    min_value=-125.0,
    max_value=-113.0,
    value=-118.0
)

latitude = st.number_input(
    "Latitude",
    min_value=32.0,
    max_value=42.0,
    value=34.0
)

housing_median_age = st.number_input(
    "Housing Median Age",
    min_value=1,
    max_value=100,
    value=30
)

total_rooms = st.number_input(
    "Total Rooms",
    min_value=1,
    value=2000
)

total_bedrooms = st.number_input(
    "Total Bedrooms",
    min_value=1,
    value=400
)

population = st.number_input(
    "Population",
    min_value=1,
    value=1000
)

households = st.number_input(
    "Households",
    min_value=1,
    value=300
)

median_income = st.number_input(
    "Median Income",
    min_value=0.0,
    value=3.0
)



# Q6: Categorical Input using Dropdown

ocean_proximity = st.selectbox(
    "Ocean Proximity",
    [
        "NEAR BAY",
        "INLAND",
        "NEAR OCEAN",
        "ISLAND",
        "<1H OCEAN"
    ]
)
# Selectbox provides fixed options and avoids wrong user input





# Q7: Text Input and Predict Button

location = st.text_input("Enter Location Name")

predict_button = st.button("Predict House Price")



# Q8: Creating Input DataFrame and Encoding

if predict_button:

    input_data = pd.DataFrame({

        "longitude":[longitude],
        "latitude":[latitude],
        "housing_median_age":[housing_median_age],
        "total_rooms":[total_rooms],
        "total_bedrooms":[total_bedrooms],
        "population":[population],
        "households":[households],
        "median_income":[median_income],
        "ocean_proximity":[ocean_proximity]

    })


    # One Hot Encoding
    input_data = pd.get_dummies(input_data)

    # Align columns with training columns

    input_data = input_data.reindex(
        columns=columns,
        fill_value=0
    )



   # Q9: Feature Scaling and Prediction

# Numerical Columns
numerical_columns = [
    "longitude",
    "latitude",
    "housing_median_age",
    "total_rooms",
    "total_bedrooms",
    "population",
    "households",
    "median_income"
]

# Copy Input Data
input_scaled = input_data.copy()

# Apply Standard Scaling only on Numerical Columns
input_scaled[numerical_columns] = scaler.transform(
    input_scaled[numerical_columns]
)

# Make Prediction
prediction = model.predict(input_scaled)

# Display Predicted House Price
st.success(
    f"Predicted House Price: ₹ {prediction[0]:,.2f}"
)


# Q10: Complete Streamlit House Price Prediction App

# This app takes house details from the user and predicts the house price.
# It uses the trained Linear Regression model and StandardScaler for prediction.
# Run the app using: streamlit run App.py
import streamlit as st
import joblib
import numpy as np
import pandas as pd

model = joblib.load("models/churn_logistic_model.pkl")
scaler = joblib.load("models/scaler.pkl")
feature_columns = joblib.load("models/feature_columns.pkl")

st.title("Customer Churn Prediction App")

senior = st.selectbox("Senior Citizen", [0, 1])
tenure = st.slider("Tenure", 0, 72, 12)
monthly = st.number_input("Monthly Charges", 0.0)
total = st.number_input("Total Charges", 0.0)

if st.button("Predict"):

    # Create empty dataframe with all required columns
    input_df = pd.DataFrame(columns=feature_columns)
    input_df.loc[0] = 0

    # Fill only known features
    input_df["SeniorCitizen"] = senior
    input_df["tenure"] = tenure
    input_df["MonthlyCharges"] = monthly
    input_df["TotalCharges"] = total

    # Scale
    input_scaled = scaler.transform(input_df)

    prediction = model.predict(input_scaled)
    probability = model.predict_proba(input_scaled)[0][1]

    if prediction[0] == 1:
        st.error(f"High Risk ({round(probability*100,2)}%)")
    else:
        st.success(f"Low Risk ({round(probability*100,2)}%)")

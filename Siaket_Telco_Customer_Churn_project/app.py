
import streamlit as st
import pandas as pd
import numpy as np
import pickle

st.title("🔍 Customer Churn Prediction App")

# Load model & column names
with open(r"D:\Saiket System company\Siaket_Telco_Customer_Churn_project\churn_model.pkl", "rb") as file:
    model = pickle.load(file)

with open(r"D:\Saiket System company\Siaket_Telco_Customer_Churn_project\model_columns.pkl", "rb") as file:
    model_columns = pickle.load(file)

# User Input Fields
gender = st.selectbox("Gender", ['Male', 'Female'])
senior = st.selectbox("Senior Citizen", [0, 1])
partner = st.selectbox("Has Partner?", ['Yes', 'No'])
dependents = st.selectbox("Has Dependents?", ['Yes', 'No'])
tenure = st.slider("Tenure (months)", 0, 72, 12)
monthlycharges = st.number_input("Monthly Charges", 0.0, 200.0, 50.0)
contract = st.selectbox("Contract Type", ['Month-to-month', 'One year', 'Two year'])

# Convert to DataFrame
input_data = pd.DataFrame({
    'gender': [gender],
    'SeniorCitizen': [senior],
    'Partner': [partner],
    'Dependents': [dependents],
    'tenure': [tenure],
    'MonthlyCharges': [monthlycharges],
    'Contract': [contract]
})

# One-hot encode (as done during training)
input_data_encoded = pd.get_dummies(input_data)

# Fix missing columns
for col in model_columns:
    if col not in input_data_encoded.columns:
        input_data_encoded[col] = 0

# Arrange columns in same order
input_data_encoded = input_data_encoded[model_columns]

# Predict
if st.button("Predict Churn"):
    prediction = model.predict(input_data_encoded)
    if prediction[0] == 1:
        st.error("⚠️ Customer likely to churn.")
    else:
        st.success("✅ Customer likely to stay.")

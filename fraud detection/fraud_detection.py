import streamlit as st
import pandas as pd
import joblib

# Load the trained pipeline
model = joblib.load("fraud_detection_pipeline.pkl")

st.title("Fraud Detection Prediction App")

# Input fields
tx_amount = st.number_input("Transaction Amount", min_value=0.0, step=0.01)
tx_time_seconds = st.number_input("Transaction Time (seconds)", min_value=0)
tx_time_days = st.number_input("Transaction Time (days)", min_value=0)

terminal_id = st.text_input("Terminal ID")
customer_id = st.text_input("Customer ID")
tx_fraud_scenario = st.text_input("Fraud Scenario")

# Collect inputs into a DataFrame
input_data = pd.DataFrame({
    "tx_amount": [tx_amount],
    "tx_time_seconds": [tx_time_seconds],
    "tx_time_days": [tx_time_days],
    "terminal_id": [terminal_id],
    "customer_id": [customer_id],
    "tx_fraud_scenario": [tx_fraud_scenario]
})

# Prediction button
if st.button("Predict Fraud"):
    prediction = model.predict(input_data)[0]
    probability = model.predict_proba(input_data)[0][1]

    if prediction == 1:
        st.error(f"⚠️ Fraud detected! Probability: {probability:.2f}")
    else:
        st.success(f"✅ Legitimate transaction. Fraud probability: {probability:.2f}")
# app.py

import streamlit as st
import numpy as np
import joblib

# Load model and scaler
model = joblib.load("model.pkl")
scaler = joblib.load("scaler.pkl")

st.title("📱 Mobile Price Prediction App")
st.write("Enter mobile specifications to predict the price range.")

# Input fields
battery_power = st.number_input("Battery Power (mAh)", min_value=0)
blue = st.selectbox("Bluetooth", [0, 1])
clock_speed = st.number_input("Clock Speed (GHz)", min_value=0.1, step=0.1)
dual_sim = st.selectbox("Dual SIM", [0, 1])
fc = st.number_input("Front Camera (MP)", min_value=0)
four_g = st.selectbox("4G", [0, 1])
int_memory = st.number_input("Internal Memory (GB)", min_value=0)
m_dep = st.number_input("Mobile Depth (cm)", min_value=0.1, step=0.1)
mobile_wt = st.number_input("Mobile Weight (gm)", min_value=0)
n_cores = st.number_input("Number of Cores", min_value=1)
pc = st.number_input("Primary Camera (MP)", min_value=0)
px_height = st.number_input("Pixel Height", min_value=0)
px_width = st.number_input("Pixel Width", min_value=0)
ram = st.number_input("RAM (MB)", min_value=0)
sc_h = st.number_input("Screen Height (cm)", min_value=0)
sc_w = st.number_input("Screen Width (cm)", min_value=0)
talk_time = st.number_input("Talk Time (hours)", min_value=0)
three_g = st.selectbox("3G", [0, 1])
touch_screen = st.selectbox("Touch Screen", [0, 1])
wifi = st.selectbox("WiFi", [0, 1])

if st.button("Predict Price Range"):
    # Collect features
    features = [
        battery_power, blue, clock_speed, dual_sim, fc, four_g, int_memory,
        m_dep, mobile_wt, n_cores, pc, px_height, px_width, ram, sc_h, sc_w,
        talk_time, three_g, touch_screen, wifi
    ]

    # Scale features
    features_scaled = scaler.transform([features])

    # Predict
    prediction = model.predict(features_scaled)[0]

    price_map = {
        0: "Low Cost",
        1: "Medium Cost",
        2: "High Cost",
        3: "Very High Cost"
    }

    st.success(f"Predicted Price Range: {price_map[prediction]}")
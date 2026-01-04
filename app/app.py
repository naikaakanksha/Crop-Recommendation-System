import streamlit as st
import numpy as np
import joblib
import os

# ===============================
# BASE DIRECTORY
# ===============================
BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))

# ===============================
# Load model & preprocessing files
# ===============================
MODEL_PATH = os.path.join(BASE_DIR, "models", "crop_model.pkl")
SCALER_PATH = os.path.join(BASE_DIR, ".models", "scaler.pkl")
ENCODER_PATH = os.path.join(BASE_DIR, ".models", "label_encoder.pkl")

model = joblib.load(MODEL_PATH)
scaler = joblib.load(SCALER_PATH)
label_encoder = joblib.load(ENCODER_PATH)

# ===============================
# Streamlit UI
# ===============================
st.set_page_config(page_title="Crop Recommendation System", layout="centered")

st.title("🌾 Crop Recommendation System")
st.markdown("""
This application recommends the **most suitable crop** based on  
soil nutrients and environmental conditions using a **Machine Learning model**.
""")

st.markdown("---")

# ===============================
# User Inputs
# ===============================
st.subheader("🧪 Enter Soil & Climate Parameters")

N = st.number_input("Nitrogen (N)", 0, 200, 50)
P = st.number_input("Phosphorus (P)", 0, 200, 40)
K = st.number_input("Potassium (K)", 0, 200, 40)

temperature = st.number_input("Temperature (°C)", 0.0, 50.0, 25.0)
humidity = st.number_input("Humidity (%)", 0.0, 100.0, 70.0)
ph = st.number_input("Soil pH", 0.0, 14.0, 6.5)
rainfall = st.number_input("Rainfall (mm)", 0.0, 300.0, 100.0)

# ===============================
# Prediction
# ===============================
if st.button("🌱 Predict Best Crop"):
    input_data = np.array([[N, P, K, temperature, humidity, ph, rainfall]])
    input_scaled = scaler.transform(input_data)
    prediction = model.predict(input_scaled)
    predicted_crop = label_encoder.inverse_transform(prediction)[0]

    st.markdown("---")
    st.subheader("📌 Prediction Result")
    st.success(f"🌾 **Recommended Crop: {predicted_crop.upper()}**")

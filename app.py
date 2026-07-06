import streamlit as st
import pickle
import numpy as np

# Load only the saved model
@st.cache_resource
def load_assets():
    with open("wine_model.pkl", "rb") as f:
        model = pickle.load(f)
    return model

model = load_assets()

st.title("🍷 Wine Quality Predictor")
st.write("Enter the chemical properties below to predict the wine quality class.")

# Create input fields for the features based on your dataset columns
col1, col2 = st.columns(2)

with col1:
    fixed_acidity = st.number_input("Fixed Acidity", value=7.4)
    volatile_acidity = st.number_input("Volatile Acidity", value=0.7)
    citric_acid = st.number_input("Citric Acid", value=0.0)
    residual_sugar = st.number_input("Residual Sugar", value=1.9)
    chlorides = st.number_input("Chlorides", value=0.076)
    free_sulfur_dioxide = st.number_input("Free Sulfur Dioxide", value=11.0)

with col2:
    total_sulfur_dioxide = st.number_input("Total Sulfur Dioxide", value=34.0)
    density = st.number_input("Density", value=0.9978)
    pH = st.number_input("pH", value=3.51)
    sulphates = st.number_input("Sulphates", value=0.56)
    alcohol = st.number_input("Alcohol", value=9.4)

# Predict button
if st.button("Predict Quality"):
    # Arrange inputs into an array matching your training features order
    features = np.array([[fixed_acidity, volatile_acidity, citric_acid, residual_sugar, 
                          chlorides, free_sulfur_dioxide, total_sulfur_dioxide, 
                          density, pH, sulphates, alcohol]])
    
    # Make prediction directly using the raw inputs
    prediction = model.predict(features)
    
    # Handle both decimal predictions (Linear Regression) and class predictions
    predicted_val = prediction[0]
    if isinstance(predicted_val, float):
        st.success(f"🎉 Predicted Wine Quality Rating: {predicted_val:.2f}")
    else:
        st.success(f"🎉 Predicted Wine Quality Rating: {predicted_val}")

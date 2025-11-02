import streamlit as st
import pandas as pd
import joblib

st.set_page_config(page_title="AI Health Risk Estimator 🩺", page_icon="💊")

st.title("🧠 AI Health Risk Estimator")
st.write("Estimate your health risk level using AI and Data Science")

# Load model
model = joblib.load('health_risk_model.pkl')

# Input fields
age = st.number_input("Age", 18, 100)
bmi = st.number_input("BMI", 10.0, 50.0)
bp = st.number_input("Blood Pressure", 80, 200)
chol = st.number_input("Cholesterol", 100, 300)
glu = st.number_input("Glucose", 70, 200)
smoke = st.selectbox("Do you Smoke?", [0, 1])
alcohol = st.selectbox("Do you Drink Alcohol?", [0, 1])
activity = st.selectbox("Are you Physically Active?", [0, 1])

if st.button("Predict Health Risk"):
    input_data = pd.DataFrame([[age, bmi, bp, chol, glu, smoke, alcohol, activity]],
                              columns=['Age','BMI','BloodPressure','Cholesterol','Glucose','Smoking','Alcohol','PhysicalActivity'])
    
    prediction = model.predict(input_data)[0]
    risk_label = ['Low 🟢', 'Medium 🟡', 'High 🔴'][prediction]
    st.subheader(f"Your predicted health risk level: {risk_label}")

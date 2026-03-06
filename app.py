import streamlit as st
import numpy as np
import joblib

#Load model
model = joblib.load("model.pkl")
scaler = joblib.load("scaler.pkl")

st.title("Diabetes Prediction App")
st.warning("This model is trained on a female-only dataset. Predictions are most accurate for female patients.")
st.write("Enter patient medical details")

preg = st.number_input("Pregnancies",min_value=0,max_value=20,value=1)
glucose = st.number_input("Glucose",min_value=0,max_value=200,value=100)
bp = st.number_input("Blood Pressure",min_value=0,max_value=150,value=70)
skin = st.number_input("Skin Thickness",min_value=0,max_value=100,value=20)
insulin = st.number_input("Insulin",min_value=0,max_value=900,value=80)
bmi = st.number_input("BMI",min_value=0.0,max_value=70.0,value=25.0)
dpf = st.number_input("Diabetes Pedigree Function",min_value=0.0,max_value=3.0,value=0.5)
age = st.number_input("Age",min_value=1,max_value=100,value=30)


if st.button("Predict"):

    if bmi == 0:
        st.warning("BMI cannot be 0 for prediction.")
    else:
        bmi_age = bmi * age
        glucose_bmi = glucose/bmi
    input_data = np.array([[preg,glucose,bp,skin,insulin,bmi,dpf,age,bmi_age,glucose_bmi]])
    input_scaled = scaler.transform(input_data)
    prediction = model.predict(input_scaled)

    if prediction[0] == 1:
        st.error("HIGH RISK OF DIABETES")
    else:
        st.success("Low risk of diabetes")


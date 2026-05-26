import streamlit as st
from src.predict import run_inference

st.set_page_config(page_title="Health Diagnostic AI", page_icon="🧬", layout="centered")

# Load Custom CSS
with open('style.css') as f:
    st.markdown(f'<style>{f.read()}</style>', unsafe_allow_html=True)

st.title("🧬 Predictive Health Diagnostic")
st.markdown("Enter patient telemetry below to process a KNN-based metabolic risk assessment.")
st.markdown("---")

col1, col2 = st.columns(2, gap="large")

with col1:
    st.markdown("### 📊 Vitals")
    glucose = st.slider("Glucose Level", 0, 200, 120)
    bp = st.slider("Blood Pressure (mm Hg)", 0, 122, 70)
    bmi = st.slider("BMI", 0.0, 67.1, 25.0, 0.1)
    skin = st.slider("Skin Thickness (mm)", 0, 99, 20)

with col2:
    st.markdown("### 👤 Profile")
    age = st.slider("Age", 21, 81, 30)
    pregnancies = st.slider("Pregnancies", 0, 17, 1)
    insulin = st.slider("Insulin Level (mu U/ml)", 0, 846, 79)
    dpf = st.slider("Diabetes Pedigree Function", 0.07, 2.42, 0.5, 0.01)

st.markdown("<br>", unsafe_allow_html=True)

if st.button("Run Diagnostic Scan"):
    # Pass inputs to the modular predict function
    input_features = [pregnancies, glucose, bp, skin, insulin, bmi, dpf, age]
    prediction, probability = run_inference(input_features)
    
    if prediction == 1:
        st.error(f"### ⚠️ High Risk Detected\n**Confidence:** {probability:.1f}%\n\nThe model's nearest spatial neighbors indicate a high likelihood of metabolic onset. Recommend clinical follow-up.")
    else:
        st.success(f"### ✅ Low Risk Detected\n**Confidence:** {probability:.1f}%\n\nThe patient's telemetry maps closely to healthy baselines in the vector space.")
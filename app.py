import streamlit as st
import numpy as np
import pandas as pd
import joblib

st.set_page_config(
    page_title="Diabetes Risk Predictor",
    page_icon="🩺",
    layout="centered"
)

@st.cache_resource
def load_model():
    return joblib.load("diabetes_xgboost.pkl")

model = load_model()

st.title("🩺 Diabetes Risk Predictor")
st.caption("Enter patient health metrics to estimate diabetes risk probability.")
st.warning("⚠️ For educational purposes only. Not a substitute for medical diagnosis.")
st.divider()

col1, col2 = st.columns(2)
with col1:
    gender       = st.selectbox("Gender", ["female", "male", "other"])
    age          = st.number_input("Age", min_value=1, max_value=120, value=35)
    hypertension = st.selectbox("Hypertension", [0, 1], format_func=lambda x: "Yes" if x else "No")
    heart        = st.selectbox("Heart Disease", [0, 1], format_func=lambda x: "Yes" if x else "No")
with col2:
    sm      = st.selectbox("Smoking History", ["never", "former", "current", "not current", "ever", "no info"])
    bmi     = st.number_input("BMI", min_value=10.0, max_value=60.0, value=25.0, step=0.1)
    hba1c   = st.number_input("HbA1c Level", min_value=3.0, max_value=15.0, value=5.5, step=0.1)
    glucose = st.number_input("Blood Glucose Level (mg/dL)", min_value=50.0, max_value=400.0, value=100.0)

st.divider()

# Encoding — must match training exactly
gender_male  = 1.0 if gender == "male"  else 0.0
gender_other = 1.0 if gender == "other" else 0.0

sm_ever        = 1.0 if sm == "ever"        else 0.0
sm_former      = 1.0 if sm == "former"      else 0.0
sm_never       = 1.0 if sm == "never"       else 0.0
sm_no_info     = 1.0 if sm == "no info"     else 0.0
sm_not_current = 1.0 if sm == "not current" else 0.0

# Build input as numpy array — avoids pickle/numpy version mismatch
input_array = np.array([[
    float(age), float(hypertension), float(heart),
    float(bmi), float(hba1c), float(glucose),
    gender_male, gender_other,
    sm_ever, sm_former, sm_never, sm_no_info, sm_not_current
]], dtype=np.float64)

if st.button("🔍 Predict Diabetes Risk", width="stretch", type="primary"):
    try:
        prob = model.predict_proba(input_array)[0][1]

        st.divider()
        _, mid, _ = st.columns([1, 2, 1])
        with mid:
            st.metric("Diabetes Risk Probability", f"{prob * 100:.1f}%")

        if prob >= 0.70:
            st.error(f"🔴 **High Risk** — Diabetes positive predicted (Probability: {prob:.2%})")
        elif prob >= 0.40:
            st.warning(f"🟡 **Moderate Risk** — Borderline result (Probability: {prob:.2%})")
        else:
            st.success(f"🟢 **Low Risk** — Diabetes negative predicted (Probability: {prob:.2%})")

        with st.expander("📊 Your Values vs Risk Thresholds"):
            st.markdown(f"""
| Feature | Your Value | Risk Threshold |
|---------|-----------|----------------|
| Blood Glucose | {glucose:.0f} mg/dL | >140 mg/dL (High risk) |
| HbA1c | {hba1c:.1f}% | >6.5% (Diabetic range) |
| BMI | {bmi:.1f} | >30 (Obese) |
| Age | {int(age)} years | Risk increases with age |
""")
    except Exception as e:
        st.error(f"❌ Prediction failed: {e}")
        st.info("Try retraining the model using retrain_model.py and re-uploading diabetes_xgboost.pkl")

st.divider()
st.caption("Model: XGBoost Pipeline | Dataset: Diabetes Health Indicators | Built by Gaurav Nikam")

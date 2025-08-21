import streamlit as st
import numpy as np
import pandas as pd
import os
from tensorflow.keras.models import load_model

# =====================
# Load Model and Preprocessor
# =====================
try:
    model = load_model('Model/stroke_prediction_model.h5')
except Exception as e:
    st.error(f"Failed to load model: {e}")
    st.stop()

# Robust preprocessor loader
preprocessor = None
preprocessor_load_error = None
try:
    from joblib import load as joblib_load
    preprocessor = joblib_load('preprocessor.pkl')
except Exception as e:
    preprocessor_load_error = e
    preprocessor = None
if preprocessor is None:
    try:
        import dill
        with open('preprocessor.pkl', 'rb') as f:
            preprocessor = dill.load(f)
    except Exception as e2:
        st.error("Failed to load preprocessor. If using dill backend, install it: my_venv/\\nScripts/python.exe -m pip install dill")
        st.stop()

# =====================
# Styling and header
# =====================
st.set_page_config(page_title="Stroke Risk Prediction", layout="centered")

st.markdown(
    """
    <style>
      :root {
        --ink:#E5E7EB; --muted:#9CA3AF; --primary:#2563EB; --primary-2:#1E40AF;
        --card:#0F172A; --card-border:rgba(255,255,255,.08);
        --high-bg:#7F1D1D22; --high-border:#FCA5A5; --low-bg:#064E3B22; --low-border:#6EE7B7;
      }
      .title { font-size: 2.1rem; font-weight: 800; color: #FFFFFF; text-align:center; margin: 0.2rem 0 0.6rem; }
      .subtitle { color: var(--muted); text-align:center; margin-bottom: 1.0rem; }
      .card { background:var(--card); border:1px solid var(--card-border); border-radius:14px; padding:16px; }
      .twocol { display:grid; grid-template-columns: 1fr 1fr; gap:14px; }
      .risk-box { padding:16px 18px; border-radius:14px; border:1px solid; }
      .risk-high { background:var(--high-bg); border-color:var(--high-border); }
      .risk-low  { background:var(--low-bg);  border-color:var(--low-border); }
      .risk-title { font-size:1.1rem; font-weight:800; margin:0; color:#FFFFFF; }
      .primary-btn button { background: var(--primary) !important; border:0 !important; }
      .primary-btn button:hover { background: var(--primary-2) !important; }
    </style>
    """,
    unsafe_allow_html=True,
)

st.markdown('<div class="title">Stroke Risk Prediction</div>', unsafe_allow_html=True)

# Use the provided image explicitly
image_path = "stroke prediction.jpg"
if os.path.exists(image_path):
    st.image(image_path, use_container_width=True)
else:
    st.markdown('<div class="subtitle">&nbsp;</div>', unsafe_allow_html=True)

# =====================
# Input form
# =====================
with st.container():
    st.markdown('<div class="card">', unsafe_allow_html=True)
    st.markdown('<div class="twocol">', unsafe_allow_html=True)

    with st.container():
        st.subheader("Demographics")
        age = st.slider("Age", 0.0, 100.0, 50.0, 0.1)
        gender = st.selectbox("Gender", ["Male", "Female", "Other"])
        ever_married = st.selectbox("Ever Married", ["Yes", "No"])
        work_type = st.selectbox("Work Type", ["Private", "Self-employed", "Govt_job", "children", "Never_worked"])
        residence_type = st.selectbox("Residence Type", ["Urban", "Rural"])

    with st.container():
        st.subheader("Health Information")
        hypertension = st.selectbox("Hypertension", [0, 1], format_func=lambda x: "Yes" if x == 1 else "No")
        heart_disease = st.selectbox("Heart Disease", [0, 1], format_func=lambda x: "Yes" if x == 1 else "No")
        avg_glucose_level = st.slider("Average Glucose Level (mg/dL)", 50.0, 300.0, 100.0, 1.0)
        bmi = st.slider("BMI", 10.0, 100.0, 25.0, 0.1)
        smoking_status = st.selectbox("Smoking Status", ["formerly smoked", "never smoked", "smokes", "Unknown"])

    st.markdown('</div>', unsafe_allow_html=True)
    st.markdown('</div>', unsafe_allow_html=True)

# =====================
# Prepare input
# =====================
input_data = pd.DataFrame({
    "age": [age],
    "hypertension": [hypertension],
    "heart_disease": [heart_disease],
    "avg_glucose_level": [avg_glucose_level],
    "bmi": [bmi],
    "bmi_missing": [0],
    "gender": [gender],
    "ever_married": [ever_married],
    "work_type": [work_type],
    "Residence_type": [residence_type],
    "smoking_status": [smoking_status]
})

# =====================
# Predict
# =====================
st.markdown('<div class="primary-btn">', unsafe_allow_html=True)
predict_clicked = st.button("Predict Stroke Risk", use_container_width=True)
st.markdown('</div>', unsafe_allow_html=True)

if predict_clicked:
    try:
        # Align input columns with what preprocessor expects
        required_num, required_cat = set(), set()
        for name, trans, cols in preprocessor.transformers_:
            if name == 'num':
                required_num.update(cols)
            elif name == 'cat':
                required_cat.update(cols)
        required_cols = required_num | required_cat
        missing_cols = list(required_cols - set(input_data.columns))
        for col in missing_cols:
            if col in required_num:
                input_data[col] = 0
            else:
                input_data[col] = 'Unknown'

        input_processed = preprocessor.transform(input_data)
        risk_score = float(model.predict(input_processed)[0][0])

        threshold = 0.3
        is_high = risk_score >= threshold
        risk_class = "risk-high" if is_high else "risk-low"
        risk_text = "HIGH RISK - STROKE LIKELY" if is_high else "LOW RISK - STROKE UNLIKELY"

        st.markdown(f"""
          <div class="risk-box {risk_class}">
            <p class="risk-title">{risk_text}</p>
          </div>
        """, unsafe_allow_html=True)

    except Exception as e:
        st.error(f"Error: {e}")
        st.info("Please review inputs and try again.")

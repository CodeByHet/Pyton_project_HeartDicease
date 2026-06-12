import streamlit as st
import pandas as pd
import joblib


st.set_page_config(
    page_title="Heart Disease Predictor",
    page_icon="❤️",
    layout="wide"
)

model = joblib.load("logistic.pkl")
scaler = joblib.load("scaler.pkl")

st.markdown("""
<style>
.main {
    background-color: #f5f7fa;
}

.title {
    text-align:center;
    font-size:45px;
    color:#E63946;
    font-weight:bold;
}

.subtitle {
    text-align:center;
    color:gray;
    margin-bottom:30px;
}

.stButton>button {
    background: linear-gradient(90deg,#E63946,#FF6B6B);
    color:white;
    font-size:18px;
    border:none;
    border-radius:10px;
    padding:12px 25px;
    width:100%;
}

.metric-box {
    background:white;
    padding:15px;
    border-radius:15px;
    box-shadow:0px 3px 10px rgba(0,0,0,0.1);
}
</style>
""", unsafe_allow_html=True)


st.markdown(
    "<div class='title'>❤️ Heart Disease Prediction System</div>",
    unsafe_allow_html=True
)

st.markdown(
    "<div class='subtitle'>AI Powered Cardiac Risk Assessment</div>",
    unsafe_allow_html=True
)


col1, col2 = st.columns(2)

with col1:
    st.subheader("👤 Patient Information")

    age = st.slider("Age", 20, 100, 40)

    sex = st.selectbox(
        "Gender",
        ["Male", "Female"]
    )

    resting_bp = st.number_input(
        "Resting Blood Pressure",
        50,
        250,
        120
    )

    cholesterol = st.number_input(
        "Cholesterol",
        0,
        700,
        200
    )

    fasting_bs = st.selectbox(
        "Fasting Blood Sugar > 120 mg/dl",
        [0,1]
    )

with col2:
    st.subheader("🩺 Clinical Information")

    max_hr = st.number_input(
        "Maximum Heart Rate",
        50,
        250,
        150
    )

    oldpeak = st.number_input(
        "Old Peak",
        0.0,
        10.0,
        1.0,
        step=0.1
    )

    chest_pain = st.selectbox(
        "Chest Pain Type",
        ["ASY", "ATA", "NAP", "TA"]
    )

    resting_ecg = st.selectbox(
        "Resting ECG",
        ["LVH", "Normal", "ST"]
    )

    exercise_angina = st.selectbox(
        "Exercise Angina",
        ["N", "Y"]
    )

    st_slope = st.selectbox(
        "ST Slope",
        ["Down", "Flat", "Up"]
    )

st.markdown("---")


if st.button("🔍 Predict Heart Disease"):

    data = {
        "Age": age,
        "RestingBP": resting_bp,
        "Cholesterol": cholesterol,
        "FastingBS": fasting_bs,
        "MaxHR": max_hr,
        "Oldpeak": oldpeak,
        "Sex_M": 1 if sex=="Male" else 0,
        "ChestPainType_ATA": 1 if chest_pain=="ATA" else 0,
        "ChestPainType_NAP": 1 if chest_pain=="NAP" else 0,
        "ChestPainType_TA": 1 if chest_pain=="TA" else 0,
        "RestingECG_Normal": 1 if resting_ecg=="Normal" else 0,
        "RestingECG_ST": 1 if resting_ecg=="ST" else 0,
        "ExerciseAngina_Y": 1 if exercise_angina=="Y" else 0,
        "ST_Slope_Flat": 1 if st_slope=="Flat" else 0,
        "ST_Slope_Up": 1 if st_slope=="Up" else 0
    }

    df = pd.DataFrame([data])

    scale_cols = [
        "Age",
        "RestingBP",
        "Cholesterol",
        "MaxHR",
        "Oldpeak"
    ]

    df[scale_cols] = scaler.transform(df[scale_cols])

    prediction = model.predict(df)[0]
    probability = model.predict_proba(df)[0][1]

    st.markdown("---")
    st.subheader("📊 Prediction Report")

    c1, c2, c3 = st.columns(3)

    c1.metric("Risk Score", f"{probability*100:.1f}%")
    c2.metric("Age", age)
    c3.metric("Max HR", max_hr)

    st.progress(float(probability))

    if prediction == 1:
        st.error(
            f"⚠️ High Risk of Heart Disease ({probability*100:.1f}%)"
        )

        st.markdown("""
        ### Recommendations
        - Consult a cardiologist
        - Maintain healthy diet
        - Regular exercise
        - Monitor blood pressure
        - Avoid smoking
        """)

    else:
        st.success(
            f"✅ Low Risk of Heart Disease ({(1-probability)*100:.1f}%)"
        )

        st.markdown("""
        ### Recommendations
        - Continue healthy lifestyle
        - Regular health checkups
        - Maintain balanced diet
        - Stay physically active
        """)

    st.balloons()
import streamlit as st
import pickle
import pandas as pd

# ---------- Page Config ----------
st.set_page_config(
    page_title="Heart Disease Prediction",
    page_icon="❤️",
    layout="centered"
)

# ---------- Custom CSS ----------
st.markdown("""
<style>
.main {
    background-color: #f9fafc;
}
.card {
    background-color: white;
    padding: 25px;
    border-radius: 12px;
    box-shadow: 0px 4px 15px rgba(0,0,0,0.08);
}
.result-success {
    background-color: #e8f5e9;
    padding: 15px;
    border-radius: 10px;
    color: #2e7d32;
    font-weight: bold;
}
.result-error {
    background-color: #fdecea;
    padding: 15px;
    border-radius: 10px;
    color: #c62828;
    font-weight: bold;
}
</style>
""", unsafe_allow_html=True)

# ---------- Load Model ----------
@st.cache_resource
def load_model():
    with open("lr_model.pkl", "rb") as f:
        return pickle.load(f)

model = load_model()

# ---------- Header ----------
st.markdown("<h1 style='text-align:center;'>🫀 Heart Disease Prediction</h1>", unsafe_allow_html=True)
st.markdown("<p style='text-align:center;'>Logistic Regression based Medical Decision Support</p>", unsafe_allow_html=True)
st.write("")

# ---------- Sidebar Inputs ----------
st.sidebar.header("🧾 Patient Details")

age = st.sidebar.number_input("Age", 20, 80, 45)
sex = st.sidebar.selectbox("Sex (0 = Female, 1 = Male)", [0, 1])
cp = st.sidebar.number_input("Chest Pain Type (0–3)", 0, 3, 0)
trestbps = st.sidebar.number_input("Resting Blood Pressure", 80, 200, 120)
chol = st.sidebar.number_input("Cholesterol", 100, 600, 200)
fbs = st.sidebar.selectbox("Fasting Blood Sugar > 120 mg/dl", [0, 1])
restecg = st.sidebar.number_input("Resting ECG (0–2)", 0, 2, 0)
thalach = st.sidebar.number_input("Max Heart Rate Achieved", 60, 220, 150)
exang = st.sidebar.selectbox("Exercise Induced Angina", [0, 1])
oldpeak = st.sidebar.number_input("Old Peak", 0.0, 6.0, 1.0)
slope = st.sidebar.number_input("Slope (0–2)", 0, 2, 0)
ca = st.sidebar.number_input("Major Vessels (0–3)", 0, 3, 0)
thal = st.sidebar.number_input("Thal (1–3)", 1, 3, 3)

# ---------- Prediction Section ----------
st.markdown("<div class='card'>", unsafe_allow_html=True)
st.subheader("🔍 Prediction Result")

if st.button("🔮 Predict Heart Disease"):
    input_data = pd.DataFrame([[
        age, sex, cp, trestbps, chol, fbs,
        restecg, thalach, exang, oldpeak,
        slope, ca, thal
    ]], columns=[
        "age", "sex", "cp", "trestbps", "chol", "fbs",
        "restecg", "thalach", "exang", "oldpeak",
        "slope", "ca", "thal"
    ])

    prediction = model.predict(input_data)[0]

    if prediction == 1:
        st.markdown(
            "<div class='result-error'>⚠️ High Risk: Heart Disease Detected</div>",
            unsafe_allow_html=True
        )
    else:
        st.markdown(
            "<div class='result-success'>✅ Low Risk: No Heart Disease Detected</div>",
            unsafe_allow_html=True
        )

st.markdown("</div>", unsafe_allow_html=True)

# ---------- Footer ----------
st.write("")
st.markdown(
    "<p style='text-align:center; color:gray;'>Made with ❤️ using Streamlit & Machine Learning</p>",
    unsafe_allow_html=True
)

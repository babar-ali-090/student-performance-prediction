"""Streamlit interface for student performance prediction."""
from pathlib import Path
import joblib
import pandas as pd
import streamlit as st

ROOT = Path(__file__).resolve().parent
REG = ROOT/"models"/"best_score_regressor.joblib"
CLS = ROOT/"models"/"best_category_classifier.joblib"

st.set_page_config(page_title="Student Performance Predictor", page_icon="🎓")
st.title("🎓 Student Performance Prediction")
st.write("Enter student information to estimate a final exam score and performance category.")
if not REG.exists() or not CLS.exists():
    st.warning("Models are not trained. Run `python src/train.py` in the project terminal first.")
    st.stop()

study = st.number_input("Study hours per day", min_value=0.0, max_value=24.0, value=4.5, step=0.5)
attendance = st.slider("Attendance percentage", 0.0, 100.0, 90.0)
previous = st.slider("Previous exam score", 0.0, 100.0, 72.0)
assignment = st.slider("Assignment completion percentage", 0.0, 100.0, 85.0)
participation = st.slider("Class participation (0–10)", 0, 10, 7)
sleep = st.slider("Sleep hours per day", 0.0, 24.0, 7.5, step=0.5)

if st.button("Predict student performance"):
    row = pd.DataFrame([{
        "study_hours": study,
        "attendance_percentage": attendance,
        "previous_exam_score": previous,
        "assignment_completion": assignment,
        "class_participation": participation,
        "sleep_hours": sleep
    }])
    predicted_score = float(joblib.load(REG).predict(row)[0])
    predicted_category = joblib.load(CLS).predict(row)[0]
    st.metric("Predicted final exam score", f"{predicted_score:.1f} / 100")
    st.success(f"Predicted performance category: {predicted_category}")
    st.caption("Educational demonstration only. Predictions are estimates, not official grades.")

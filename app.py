from pathlib import Path

import joblib
import pandas as pd
import streamlit as st

from preprocess import CATEGORIES

st.set_page_config(page_title="Student Grade Predictor", page_icon="🎓")


@st.cache_resource
def load_model():
    return joblib.load(Path(__file__).parent / "model.joblib")  # trained once by train_model.py, never retrained here


model = load_model()

st.title("🎓 Student Final Maths Grade Predictor")
st.write(
    "This app predicts a secondary-school student's **final maths grade (G3, 0–20)** "
    "from their first two period grades, past failures, absences and background. "
    "Model: Linear Regression trained on the UCI Student Performance dataset "
    "(395 students). Test RMSE = 2.38, MAE = 1.65, R² = 0.72. Team 39."
)

st.subheader("Main inputs")
c1, c2 = st.columns(2)
G1 = c1.slider("First period grade (G1)", 0, 20, 11)
G2 = c2.slider("Second period grade (G2)", 0, 20, 11)
failures = c1.selectbox("Past class failures", [0, 1, 2, 3])
absences = c2.number_input("Number of school absences", 0, 93, 4)
studytime = c1.selectbox(
    "Weekly study time", [1, 2, 3, 4], index=1,
    format_func=lambda v: {1: "1: <2 hours", 2: "2: 2–5 hours", 3: "3: 5–10 hours", 4: "4: >10 hours"}[v],
)
sex = c2.selectbox("Sex", CATEGORIES["sex"])

# Defaults below are the most common value (or median) in the dataset.
with st.expander("Other student details (optional, defaults = typical student)"):
    c1, c2, c3 = st.columns(3)
    age = c1.slider("Age", 15, 22, 17)
    school = c2.selectbox("School", CATEGORIES["school"], help="GP = Gabriel Pereira, MS = Mousinho da Silveira")
    address = c3.selectbox("Address", CATEGORIES["address"], index=1, help="U = urban, R = rural")
    famsize = c1.selectbox("Family size", CATEGORIES["famsize"], help="LE3 = 3 or fewer, GT3 = more than 3")
    Pstatus = c2.selectbox("Parents' status", CATEGORIES["Pstatus"], index=1, help="T = together, A = apart")
    guardian = c3.selectbox("Guardian", CATEGORIES["guardian"], index=1)
    Medu = c1.slider("Mother's education (0–4)", 0, 4, 3)
    Fedu = c2.slider("Father's education (0–4)", 0, 4, 2)
    traveltime = c3.slider("Travel time to school (1–4)", 1, 4, 1)
    Mjob = c1.selectbox("Mother's job", CATEGORIES["Mjob"], index=2)
    Fjob = c2.selectbox("Father's job", CATEGORIES["Fjob"], index=2)
    reason = c3.selectbox("Reason for choosing school", CATEGORIES["reason"])
    famrel = c1.slider("Family relationship quality (1–5)", 1, 5, 4)
    freetime = c2.slider("Free time after school (1–5)", 1, 5, 3)
    goout = c3.slider("Going out with friends (1–5)", 1, 5, 3)
    Dalc = c1.slider("Workday alcohol use (1–5)", 1, 5, 1)
    Walc = c2.slider("Weekend alcohol use (1–5)", 1, 5, 2)
    health = c3.slider("Health status (1–5)", 1, 5, 4)
    yes_no = {}
    defaults = {"schoolsup": "no", "famsup": "yes", "paid": "no", "activities": "yes",
                "nursery": "yes", "higher": "yes", "internet": "yes", "romantic": "no"}
    labels = {"schoolsup": "Extra school support", "famsup": "Family support", "paid": "Extra paid classes",
              "activities": "Extra-curricular activities", "nursery": "Attended nursery",
              "higher": "Wants higher education", "internet": "Internet at home", "romantic": "In a relationship"}
    cols = st.columns(4)
    for i, (col, label) in enumerate(labels.items()):
        yes_no[col] = cols[i % 4].radio(label, ["no", "yes"], index=["no", "yes"].index(defaults[col]), horizontal=True)

if st.button("Predict", type="primary"):
    X = pd.DataFrame([{
        "school": school, "sex": sex, "age": age, "address": address, "famsize": famsize,
        "Pstatus": Pstatus, "Medu": Medu, "Fedu": Fedu, "Mjob": Mjob, "Fjob": Fjob,
        "reason": reason, "guardian": guardian, "traveltime": traveltime, "studytime": studytime,
        "failures": failures, **yes_no, "famrel": famrel, "freetime": freetime, "goout": goout,
        "Dalc": Dalc, "Walc": Walc, "health": health, "absences": absences, "G1": G1, "G2": G2,
    }])
    grade = float(model.predict(X)[0])
    st.success(f"Predicted final grade (G3): **{grade:.1f} / 20**")
    if grade < 0 or grade > 20:
        st.warning("The linear model went outside the 0–20 grade scale; the real grade would be "
                   f"{min(max(grade, 0), 20):.0f}. This is a known limitation of Linear Regression.")
    elif grade < 10:
        st.info("Below 10: this student is at risk of failing and may need extra help.")

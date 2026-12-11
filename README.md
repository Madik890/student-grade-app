# Student Final Maths Grade Predictor — Team 39

Streamlit app that predicts a student's final maths grade **G3 (0–20)** with our best model from the course project:
`StandardScaler + LinearRegression` (UCI Student Performance, 395 students, 80/20 split, `random_state=42`).

| Metric (test, n = 79) | Value |
|---|---|
| RMSE | 2.38 |
| MAE | 1.65 |
| R² | 0.72 |
| 5-fold CV RMSE | 1.90 ± 0.21 |

## Files
- `app.py` — the web app (loads `model.joblib`, never retrains)
- `model.joblib` — saved pipeline: encoding → scaling → Linear Regression
- `preprocess.py` — same encoding as the Week 3 notebook (0/1 for yes/no columns, one-hot for jobs/reason/guardian, `avg_grade = (G1+G2)/2`)
- `train_model.py` — run once to recreate `model.joblib` (checks that RMSE = 2.3784, same as the notebook)
- `student-mat.csv` — the dataset

## Run locally (backup for the demo)
```
pip install -r requirements.txt
streamlit run app.py
```

## Demo examples
1. G1 = 12, G2 = 13, failures 0, absences 4, rest default → about **12.8** (real test student #356, actual 13)
2. G1 = 7, G2 = 7, failures 2, rest default → about **5.4**, flagged "at risk" (below 10)

## Limitations
- Uses G1 and G2, so it is an end-of-term forecast, not an early warning.
- Students with G3 = 0 (dropped out / missed the exam) cannot be predicted; a linear model can also go below 0 or above 20.

"""Run once: fits our best Week 3 model (StandardScaler + Linear Regression)
on the same 80/20 split and saves it to model.joblib. The app only loads that file."""
import joblib
import numpy as np
import pandas as pd
from sklearn.linear_model import LinearRegression
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from sklearn.model_selection import train_test_split
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import FunctionTransformer, StandardScaler

from preprocess import encode

df = pd.read_csv("student-mat.csv", sep=";")
X = df.drop(columns=["G3"])
y = df["G3"]
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

# Pipeline takes raw columns, so the app can pass the user's inputs as they are.
model = make_pipeline(FunctionTransformer(encode), StandardScaler(), LinearRegression())
model.fit(X_train, y_train)

pred = model.predict(X_test)
rmse = np.sqrt(mean_squared_error(y_test, pred))
print(f"Test RMSE={rmse:.4f}, MAE={mean_absolute_error(y_test, pred):.4f}, R2={r2_score(y_test, pred):.4f}")
# Self-check: must match the Week 3 notebook results (RMSE 2.3784, R2 0.7241).
assert abs(rmse - 2.3784) < 1e-3, "Metrics differ from the Week 3 notebook"

joblib.dump(model, "model.joblib")
print("Saved model.joblib")

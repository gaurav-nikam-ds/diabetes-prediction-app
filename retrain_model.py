"""
retrain_model.py — Run this ONCE locally to generate new compatible model

Steps:
1. Download dataset from Kaggle:
   https://www.kaggle.com/datasets/iammustafatz/diabetes-prediction-dataset
2. Place CSV in same folder as this file
3. Run: pip install scikit-learn xgboost pandas numpy joblib
4. Run: python retrain_model.py
5. Upload the generated diabetes_xgboost.pkl to GitHub
"""

import pandas as pd
import numpy as np
import joblib
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.model_selection import train_test_split
from sklearn.metrics import classification_report, roc_auc_score
from xgboost import XGBClassifier

# ── 1. Load ───────────────────────────────────────────────────
DATA_FILE = "diabetes_prediction_dataset.csv"

import os
if not os.path.exists(DATA_FILE):
    print(f"ERROR: {DATA_FILE} not found.")
    print("Download from: https://www.kaggle.com/datasets/iammustafatz/diabetes-prediction-dataset")
    exit(1)

df = pd.read_csv(DATA_FILE)
print(f"Loaded: {df.shape[0]:,} rows")

# ── 2. Preprocess ─────────────────────────────────────────────
data = df.copy()

# Gender encoding
data['gender_male']  = (data['gender'].str.lower() == 'male').astype(float)
data['gender_other'] = (data['gender'].str.lower() == 'other').astype(float)

# Smoking history one-hot
for val, col in [
    ('ever',        'smoking_history_ever'),
    ('former',      'smoking_history_former'),
    ('never',       'smoking_history_never'),
    ('no info',     'smoking_history_no info'),
    ('not current', 'smoking_history_not current'),
]:
    data[col] = (data['smoking_history'].str.lower() == val).astype(float)

# ── 3. Feature columns (must match app.py input order) ────────
FEATURE_COLS = [
    'age', 'hypertension', 'heart_disease', 'bmi', 'HbA1c_level',
    'blood_glucose_level', 'gender_male', 'gender_other',
    'smoking_history_ever', 'smoking_history_former', 'smoking_history_never',
    'smoking_history_no info', 'smoking_history_not current'
]

X = data[FEATURE_COLS].astype(np.float64)
y = data['diabetes']

print(f"Features: {X.shape[1]} | Diabetic: {y.mean():.1%}")

# ── 4. Train ──────────────────────────────────────────────────
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42, stratify=y
)

pipeline = Pipeline([
    ('scaler', StandardScaler()),
    ('model', XGBClassifier(
        n_estimators=200,
        max_depth=5,
        learning_rate=0.1,
        scale_pos_weight=y_train.value_counts()[0] / y_train.value_counts()[1],
        random_state=42,
        eval_metric='logloss'
    ))
])

pipeline.fit(X_train, y_train)

# ── 5. Evaluate ───────────────────────────────────────────────
y_pred = pipeline.predict(X_test)
y_prob = pipeline.predict_proba(X_test)[:, 1]

print("\n── Performance ──")
print(classification_report(y_test, y_pred, target_names=['No Diabetes', 'Diabetes']))
print(f"ROC-AUC: {roc_auc_score(y_test, y_prob):.4f}")

# ── 6. Save ───────────────────────────────────────────────────
joblib.dump(pipeline, "diabetes_xgboost.pkl")
print("\n✅ diabetes_xgboost.pkl saved!")
print("Now upload this file to GitHub root of diabetes-prediction-app repo")

# 🩺 Diabetes Risk Predictor — Live ML Web App

> **The question:** Given basic health metrics, can we flag individuals at high risk of diabetes before a clinical diagnosis?

[![Python](https://img.shields.io/badge/Python-3776AB?style=flat-square&logo=python&logoColor=white)](https://python.org)
[![Streamlit](https://img.shields.io/badge/Streamlit-FF4B4B?style=flat-square&logo=streamlit&logoColor=white)](https://streamlit.io)
[![XGBoost](https://img.shields.io/badge/XGBoost-FF6600?style=flat-square)](https://xgboost.readthedocs.io)
[![Live App](https://img.shields.io/badge/Live%20App-Online-brightgreen?style=flat-square)](https://diabetes-prediction-app-pro.streamlit.app/)

🔗 **[Try the Live App →](https://diabetes-prediction-app-pro.streamlit.app/)**

---

## ⚡ At a Glance

| | |
|:--|:--|
| **🙋 My role** | Solo build: data cleaning, XGBoost model, retraining script, Streamlit app and deployment |
| **📈 Result** | Risk score from 8 health inputs, trained on **100,000 patient records** · glucose and HbA1c are the strongest predictors |
| **🛠️ Stack** | Python · XGBoost · Scikit-learn · Streamlit |
| **🔗 Live / Source** | [Live app](https://diabetes-prediction-app-pro.streamlit.app/) |

## 🔍 Key Findings

- **Blood glucose is the strongest single predictor** — patients with glucose >140 mg/dL appear in the diabetic group at dramatically higher rates, even when BMI and age are controlled
- **HbA1c >6.5% is the clearest clinical signal** — aligns with real-world diabetes diagnosis thresholds
- **High BMI alone is not enough** — the combination of high glucose + high HbA1c together is far more predictive than BMI alone
- **Age increases risk but is secondary** — glucose and HbA1c dominate the model's feature importance

---

## 🎯 Project Overview

End-to-end ML project: data cleaning → model training → deployed as a live web app accessible to anyone. Enter 8 health metrics, instantly get a diabetes risk probability with risk tier (High / Moderate / Low).

---

## 🗂 Dataset

| Attribute | Details |
|-----------|---------|
| Source | [Diabetes Prediction Dataset — Kaggle](https://www.kaggle.com/datasets/iammustafatz/diabetes-prediction-dataset) |
| Size | 100,000 patients, 8 features |
| Target | Binary — Diabetes (0 / 1) |

---

## 🧠 ML Approach

| Step | Decision | Why |
|------|----------|-----|
| Model | XGBoost Classifier | Handles class imbalance, captures non-linear interactions |
| Scaling | StandardScaler (in Pipeline) | Normalizes feature ranges |
| Class balance | scale_pos_weight | Handles ~9:1 non-diabetic:diabetic ratio |
| Pipeline | sklearn Pipeline | Scaler + model saved together — no preprocessing mismatch at inference |

---

## 📸 App Screenshots

### Home Screen
![Home Screen](app_home.png)

### Prediction Result
![Prediction Result](app_result.png)

---

## 🚀 Run Locally

```bash
git clone https://github.com/gauravnikam777-vision/diabetes-prediction-app
cd diabetes-prediction-app
pip install -r requirements.txt
streamlit run app.py
```

---

## 🔄 Retrain Model

If you get a model compatibility error, retrain locally:

```bash
# 1. Download dataset from Kaggle link above
# 2. Place CSV in project folder
pip install -r requirements.txt
python retrain_model.py
# Upload new diabetes_xgboost.pkl to repo
```

---

## 📂 Project Structure

```
diabetes-prediction-app/
├── app.py                    # Streamlit web app
├── retrain_model.py          # Model retraining script
├── diabetes_xgboost.pkl      # Trained XGBoost pipeline
├── app_home.png              # Screenshot
├── app_result.png            # Screenshot
├── requirements.txt
└── README.md
```

---

## 🙋 My Contribution

Individual project. What I did:

- Cleaned the 100,000-record Kaggle dataset and trained an XGBoost classifier with `scale_pos_weight` for the class imbalance
- Built the retraining script (`retrain_model.py`) and the Streamlit app (`app.py`) with risk tiers
- Deployed the app live on Streamlit Cloud

## 🧰 Skills Demonstrated

Python | XGBoost | Scikit-learn | Pipelines | Streamlit | Model deployment | Class imbalance handling

## ⚠️ Disclaimer

Educational purposes only. Not a substitute for medical diagnosis.

---

## 👤 Author

**Gaurav Nikam** — Aspiring Data Analyst | MCA Student, Pune
[LinkedIn](https://www.linkedin.com/in/gaurav-nikam-44842a345) · [GitHub](https://github.com/gauravnikam777-vision) · [Portfolio](https://gaurav-nikam-777.vercel.app)

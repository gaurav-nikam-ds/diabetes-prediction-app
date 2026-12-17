# 🩺 Diabetes Risk Predictor — Live ML Web App

**Reviewer summary:** Educational machine-learning prototype on a public 100,000-record dataset. Demonstrates data preprocessing, imbalance-aware model training, a retraining workflow and an interactive demo. Model outputs are not validated for clinical screening or diagnosis; use only sample or fictional inputs.

> **The question:** How can an educational classifier demonstrate binary prediction and risk-score visualization on public health data?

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
| **📈 Result** | Risk score from 8 health inputs, trained on **100,000 dataset records** · glucose and HbA1c are the strongest predictors |
| **🛠️ Stack** | Python · XGBoost · Scikit-learn · Streamlit |
| **🔗 Live / Source** | [Live app](https://diabetes-prediction-app-pro.streamlit.app/) |

## 🔍 Dataset and model findings

- Glucose and HbA1c features had the largest documented model importance in the analysed dataset.
- Model feature importance is dataset-specific and is not a medical interpretation or clinical threshold.
- Real-world generalization, calibration and clinical validity have not been established.

---

## 🎯 Project Overview

End-to-end ML project: data cleaning → model training → deployed as a live web app accessible to anyone. Enter fictional sample inputs to explore how the classifier displays its output and example tiers.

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
git clone https://github.com/gaurav-nikam-ds/diabetes-prediction-app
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

**Gaurav Nikam** — Data Analyst | MCA Graduate (2026)
[LinkedIn](https://www.linkedin.com/in/gaurav-nikam-ds) · [GitHub](https://github.com/gaurav-nikam-ds) · [Portfolio](https://gauravnikam.vercel.app)

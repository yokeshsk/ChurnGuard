# 🛡️ ChurnGuard AI — Customer Churn Prediction & Retention Optimizer

**Live Dashboard:** https://churnguard-yokesh.streamlit.app/

ChurnGuard AI is an end-to-end machine learning web application that predicts customer churn probability, estimates likely churn windows, explains individual risk factors using SHAP, and optimizes retention budgets.

---

## ✨ Key Features
- **Batch & Demo Prediction:** Upload custom Telco CSV data or run instant inference on 1,409 test customers and save results to a database.
- **Executive Overview:** Tracks overall churn rate, customer risk segments, and monthly revenue at risk.
- **Customer-Level Explainability (SHAP):** Explains the exact features pushing an individual customer toward or away from churning.
- **Retention Budget Optimizer:** Recommends targeted retention incentives to maximize expected revenue saved within budget constraints.
- **Model Benchmarking:** Compares baseline models against a tuned XGBoost classifier.

---

## 🏗️ Pipeline Architecture
1. **`src.preprocess`** — Cleans raw Telco customer data, handles missing values, encodes features, and splits train/test datasets.
2. **`src.baselines`** — Trains baseline models (e.g., Logistic Regression / Decision Tree) to establish performance benchmarks.
3. **`src.train`** — Trains the primary gradient-boosted model and exports model artifacts.
4. **`src.explain`** — Computes SHAP feature attributions for local and global interpretability.
5. **`src.optimizer`** — Calculates optimal retention offers based on churn risk and customer lifetime value.

---

## 🛠️ Tech Stack
- **Language:** Python 3
- **Machine Learning & Explainability:** XGBoost, Scikit-Learn, SHAP, SciPy
- **Frontend & Deployment:** Streamlit, Plotly, Streamlit Community Cloud

---

## 🚀 Run Locally
```bash
git clone https://github.com
cd ChurnGuard
pip install -r requirements.txt
streamlit run app.py
```

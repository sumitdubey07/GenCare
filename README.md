# 🏥 GenCare — Medical AI Healthcare Predictive Analytics

> Predicts patient recovery outcomes and assesses health risk in real-time using Machine Learning, trained on **2,000 patient records** with a Gradio-powered interactive clinical dashboard.

![Python](https://img.shields.io/badge/Python-3.9+-blue?style=flat-square&logo=python)
![Scikit-learn](https://img.shields.io/badge/Scikit--learn-ML-orange?style=flat-square)
![Gradio](https://img.shields.io/badge/Gradio-UI-green?style=flat-square)
![Status](https://img.shields.io/badge/Status-Complete-brightgreen?style=flat-square)

---

## 🎯 What This Project Does

Delayed or inaccurate clinical risk assessment costs healthcare systems **billions every year** — and more importantly, patient lives. This project builds a production-ready healthcare analytics platform that:

- Predicts a **Recovery Score (0–100)** for each patient based on clinical vitals and lab results
- Classifies patients as **High Risk or Low Risk** to prioritise care escalation
- Handles **13 clinical features** including blood pressure, glucose, creatinine, comorbidities, and more
- Provides an **interactive Gradio dashboard** with live clinical alerts and nearest-neighbour patient matching

---

## 🚀 Live Demo

```bash
git clone https://github.com/sumitdubey07/gencare
cd gencare
pip install -r requirements.txt
python model.py       # Train & save the model (~1 min)
python app.py         # Launch UI at http://localhost:7860
```

---

## 📊 Results

### Recovery Score Prediction (Random Forest Regressor)

| Metric | Value |
|--------|-------|
| MAE    | 4.664 |
| RMSE   | 5.774 |
| **R²** | **0.723** |

### High-Risk Classification (Random Forest Classifier)

| Metric        | Value  |
|---------------|--------|
| **ROC-AUC**   | **1.000** |
| Precision     | 1.00   |
| Recall        | 1.00   |
| F1-Score      | 1.00   |

> High classification performance reflects the deterministic rule-based nature of synthetic risk labels. In production, results would vary with real-world clinical noise and label uncertainty.

---

## 🧠 Technical Approach

### Dual-Task Modelling
GenCare solves two problems simultaneously from the same feature set — a **regression task** (how well will this patient recover?) and a **classification task** (is this patient high risk?). This mirrors real clinical decision support, where both trajectory and urgency matter.

### Pipeline

```
Synthetic Patient Dataset (2,000 records)
        ↓
Exploratory Data Analysis
  • Recovery score distributions
  • Risk class breakdown by condition
  • Clinical feature correlations
        ↓
Preprocessing Pipeline
  • Median imputation for missing values
  • Standard scaling
  • Label encoding (Gender, Condition)
        ↓
Model Training
  • Random Forest Regressor → Recovery Score
  • Random Forest Classifier → High-Risk Flag
        ↓
Evaluation
  • R², MAE, RMSE (regression)
  • ROC-AUC, Precision, Recall, F1 (classification)
  • Confusion Matrix
        ↓
Gradio UI Deployment
  • Live clinical alerts
  • Nearest-neighbour historical patient matching
  • Real-time risk probability output
```

### Why These Metrics?

Standard accuracy is **misleading** in clinical settings with imbalanced classes. GenCare uses:
- **R²** — how much variance in recovery outcomes the model explains
- **ROC-AUC** — model's ability to separate high-risk from low-risk patients across all thresholds
- **Precision & Recall** — of flagged high-risk patients, how many truly needed escalation?
- **MAE / RMSE** — average prediction error in recovery score points

---

## 📁 Project Structure

```
gencare/
├── model.py                    # Full ML pipeline (data → training → charts → saving)
├── app.py                      # Gradio interactive clinical dashboard
├── requirements.txt
├── README.md
├── recovery_distribution.png
├── risk_distribution.png
├── correlation_heatmap.png
├── feature_importance.png
├── confusion_matrix.png
├── roc_curve.png
├── predicted_vs_actual.png
└── age_recovery_analysis.png
```

---

## 🛠️ Tech Stack

| Category      | Tools                                     |
|---------------|-------------------------------------------|
| Language      | Python 3.9+                               |
| ML            | Scikit-learn (Random Forest)              |
| Data          | Pandas, NumPy                             |
| Visualization | Matplotlib, Seaborn                       |
| UI            | Gradio                                    |
| Persistence   | Joblib                                    |

---

## 📈 Key Visualizations

### Patient Recovery Score Distribution
![Recovery Distribution](recovery_distribution.png)

### High-Risk Patient Analysis
![Risk Distribution](risk_distribution.png)

### Clinical Feature Correlation Heatmap
![Correlation Heatmap](correlation_heatmap.png)

### Random Forest — Feature Importance
![Feature Importance](feature_importance.png)

### Model Performance — Confusion Matrix
![Confusion Matrix](confusion_matrix.png)

### ROC Curve — Risk Classifier
![ROC Curve](roc_curve.png)

### Predicted vs Actual Recovery Scores
![Predicted vs Actual](predicted_vs_actual.png)

### Age vs Recovery by Condition
![Age Recovery Analysis](age_recovery_analysis.png)

---

## 💡 Key Learnings & Design Decisions

- **Random Forest over simpler baselines** — captures non-linear interactions between clinical variables (e.g. high creatinine + multiple comorbidities compounds risk)
- **Dual-task design** — regression and classification from the same feature set mirrors how clinicians think: both "how will they do?" and "do they need urgent attention?"
- **Balanced class weights** — used instead of oversampling to handle the high-risk class imbalance without inflating the dataset
- **Nearest-neighbour patient matching in UI** — surfaces real historical cases with similar profiles to ground predictions in familiar clinical context
- **ROC-AUC as primary classification metric** — not accuracy, because class distribution is skewed toward high-risk patients

---

## 📌 Dataset

Synthetic patient dataset generated to reflect realistic clinical distributions across 6 medical conditions.

| Property          | Value                                                           |
|-------------------|-----------------------------------------------------------------|
| Records           | 2,000 patients                                                  |
| Features          | 13 clinical variables                                           |
| Targets           | Recovery Score (0–100) + High-Risk flag (binary)               |
| Conditions        | Diabetes, Hypertension, Cardiac, Renal, Respiratory, Orthopedic |
| High-risk rate    | ~78% (based on clinical thresholds)                            |

**High-risk criteria:** BP > 140 mmHg, glucose > 200 mg/dL, creatinine > 2, BMI > 35, or ≥ 3 comorbidities.

---

## 👩‍💻 About

Built by **Sumit Dubey** — AI/ML Developer specializing in Python, data science, and end-to-end ML systems.

🔗 [GitHub](https://github.com/sumitdubey07) • [LinkedIn](https://linkedin.com/in/sumit-dubey-07s)

---

*Open to ML/AI projects and collaborations — feel free to reach out!*

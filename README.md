# GenCare – Medical AI Healthcare Predictive Analytics

End-to-end ML platform to predict patient recovery outcomes and assess health risk from clinical data.

---

## Live Demo

Run locally with:

```bash
python model.py   # train & save model
python app.py     # launch Gradio UI at localhost:7860
```

---

## Overview

GenCare is a healthcare analytics platform that uses **Random Forest** models to:

1. **Predict recovery score** (0–100) for individual patients based on clinical vitals, lab results, and patient history.
2. **Classify high-risk patients** who need intensified monitoring or care escalation.
3. **Surface similar historical cases** using nearest-neighbour matching to support clinical decision-making.
4. **Visualise data patterns** through an automated EDA and model-evaluation dashboard.

---

## Dataset

Synthetic patient dataset generated to reflect realistic clinical distributions:

| Property            | Value                        |
|---------------------|------------------------------|
| Records             | 2,000 patients               |
| Features            | 13 clinical variables        |
| Targets             | Recovery Score + High-Risk flag |
| Conditions covered  | Diabetes, Hypertension, Cardiac, Renal, Respiratory, Orthopedic |
| High-risk rate      | ~78% (by clinical definition) |

**Features:** Age, Gender, BMI, Blood Pressure, Blood Glucose, Cholesterol, Heart Rate, Creatinine, Hemoglobin, Hospital Stay Days, Comorbidities, Prior Visits, Condition.

---

## Approach

- Built a **data preprocessing pipeline** with median imputation and standard scaling
- Trained a **Random Forest Regressor** for recovery score prediction (continuous output)
- Trained a **Random Forest Classifier** for high-risk binary classification (balanced class weights)
- Evaluated with domain-appropriate metrics: **R², MAE, RMSE** for regression; **ROC-AUC, Precision, Recall, F1** for classification
- Generated **8 clinical visualisations** from EDA and model evaluation
- Built a **Gradio UI** for interactive patient assessment with live clinical alerts

---

## Results

### Recovery Score Prediction (Random Forest Regressor)

| Metric | Value  |
|--------|--------|
| MAE    | 4.664  |
| RMSE   | 5.774  |
| R²     | 0.723  |

### High-Risk Classification (Random Forest Classifier)

| Metric       | Value |
|--------------|-------|
| ROC-AUC      | 1.000 |
| Precision    | 1.00  |
| Recall       | 1.00  |
| F1-Score     | 1.00  |

> High classification performance reflects the deterministic rule-based nature of synthetic risk labels. In production, results would vary with real clinical noise.

---

## Visualisations

| Chart | Description |
|---|---|
| `recovery_distribution.png` | Recovery score histogram + boxplot by condition |
| `risk_distribution.png` | Risk class pie chart + counts by condition |
| `correlation_heatmap.png` | Clinical feature correlation matrix |
| `feature_importance.png` | Top features driving recovery score prediction |
| `confusion_matrix.png` | High-risk classifier confusion matrix |
| `roc_curve.png` | ROC-AUC curve for risk classification |
| `predicted_vs_actual.png` | Scatter + residual plot for recovery regression |
| `age_recovery_analysis.png` | Age vs recovery score by medical condition |

---

## How to Run

```bash
# 1. Clone the repo
git clone https://github.com/<your-username>/gencare.git
cd gencare

# 2. Install dependencies
pip install -r requirements.txt

# 3. Train models and generate all charts
python model.py

# 4. Launch interactive UI
python app.py
# → Open http://localhost:7860
```

---

## Project Structure

```
gencare/
├── model.py                   # Data generation, preprocessing, training, evaluation, charts
├── app.py                     # Gradio interactive dashboard
├── requirements.txt
├── .gitignore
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

## Tech Stack

Python | Scikit-learn | Random Forest | Gradio | Pandas | NumPy | Matplotlib | Seaborn | Joblib

---

## Key Concepts Demonstrated

- End-to-end ML pipeline from raw data to deployed interactive UI
- Dual-task modelling: regression + binary classification from the same feature set
- Class-imbalance handling with `class_weight="balanced"` in Random Forest
- ROC-AUC and regression R² as primary evaluation metrics (not just accuracy)
- Nearest-neighbour historical patient matching for clinical context
- Automated chart generation for model explainability

---

## Disclaimer

GenCare is a research and portfolio project. All patient data is **synthetic**. Predictions are **not** intended for real clinical decision-making. Always consult a qualified clinician.

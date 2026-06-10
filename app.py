"""
GenCare – Medical AI Healthcare Predictive Analytics
app.py: Gradio interactive dashboard for patient risk assessment
Run: python app.py  →  http://localhost:7860
"""

import gradio as gr
import numpy as np
import pandas as pd
import joblib
import os

# ── Load model bundle ────────────────────────────────────────────────────────
MODEL_PATH = "gencare_model.pkl"

def load_bundle():
    if not os.path.exists(MODEL_PATH):
        raise FileNotFoundError(
            "Model not found. Run  python model.py  first to train and save the model."
        )
    return joblib.load(MODEL_PATH)

try:
    bundle    = load_bundle()
    rf_reg    = bundle["reg"]
    rf_cls    = bundle["cls"]
    scaler    = bundle["scaler"]
    imputer   = bundle["imputer"]
    le_gender = bundle["le_gender"]
    le_cond   = bundle["le_condition"]
    features  = bundle["features"]
    MODEL_OK  = True
except FileNotFoundError as e:
    MODEL_OK = False
    MODEL_ERR = str(e)

# ── Load historical patient data for nearest-neighbour matching ───────────────
DATA_PATH = "patient_data.csv"
hist_df = pd.read_csv(DATA_PATH) if os.path.exists(DATA_PATH) else None


# ─────────────────────────────────────────────────────────────────────────────
# Core prediction logic
# ─────────────────────────────────────────────────────────────────────────────

CONDITION_OPTIONS = ["Cardiac", "Diabetes", "Hypertension", "Orthopedic", "Renal", "Respiratory"]
GENDER_OPTIONS    = ["Female", "Male"]

def build_feature_vector(age, gender, bmi, bp, glucose, cholesterol,
                         heart_rate, creatinine, hemoglobin,
                         stay_days, comorbidities, prior_visits, condition):
    gender_enc    = int(le_gender.transform([gender])[0])
    condition_enc = int(le_cond.transform([condition])[0])
    row = np.array([[age, gender_enc, bmi, bp, glucose, cholesterol,
                     heart_rate, creatinine, hemoglobin,
                     stay_days, comorbidities, prior_visits, condition_enc]],
                   dtype=float)
    row_imp = imputer.transform(row)
    row_sc  = scaler.transform(row_imp)
    return row_sc


def find_similar_patients(age, condition, risk_flag, n=5):
    if hist_df is None:
        return pd.DataFrame()
    similar = hist_df[
        (hist_df["Condition"] == condition) &
        (hist_df["HighRisk"] == risk_flag) &
        (abs(hist_df["Age"] - age) <= 10)
    ].head(n)
    return similar[["Age", "Gender", "BMI", "Condition",
                     "Comorbidities", "RecoveryScore", "HighRisk"]].reset_index(drop=True)


def predict(age, gender, bmi, bp, glucose, cholesterol,
            heart_rate, creatinine, hemoglobin,
            stay_days, comorbidities, prior_visits, condition):

    if not MODEL_OK:
        return MODEL_ERR, "", pd.DataFrame(), ""

    X = build_feature_vector(age, gender, bmi, bp, glucose, cholesterol,
                              heart_rate, creatinine, hemoglobin,
                              stay_days, comorbidities, prior_visits, condition)

    recovery_score = float(rf_reg.predict(X)[0])
    risk_prob      = float(rf_cls.predict_proba(X)[0][1])
    risk_flag      = int(rf_cls.predict(X)[0])

    # ── Recovery result ──────────────────────────────────────────────────────
    if recovery_score >= 75:
        rec_label = "🟢 Excellent"
    elif recovery_score >= 55:
        rec_label = "🟡 Moderate"
    elif recovery_score >= 35:
        rec_label = "🟠 Guarded"
    else:
        rec_label = "🔴 Poor"

    recovery_text = (
        f"**Predicted Recovery Score: {recovery_score:.1f} / 100**\n\n"
        f"Outcome Outlook: {rec_label}\n\n"
        f"{'=' * 40}\n\n"
        f"A score above 75 indicates strong expected recovery. "
        f"Scores below 50 suggest the patient may need intensified care and monitoring."
    )

    # ── Risk result ──────────────────────────────────────────────────────────
    risk_label  = "🔴 HIGH RISK" if risk_flag else "🟢 LOW RISK"
    risk_text = (
        f"**Risk Classification: {risk_label}**\n\n"
        f"High-Risk Probability: **{risk_prob * 100:.1f}%**\n\n"
        f"{'=' * 40}\n\n"
        f"High-risk patients are flagged when blood pressure > 140, "
        f"glucose > 200 mg/dL, creatinine > 2, BMI > 35, or ≥3 comorbidities."
    )

    # ── Similar patients ─────────────────────────────────────────────────────
    similar = find_similar_patients(age, condition, risk_flag)

    # ── Clinical notes ───────────────────────────────────────────────────────
    notes = []
    if bp > 140:
        notes.append("⚠️  Elevated blood pressure — consider antihypertensive review.")
    if glucose > 200:
        notes.append("⚠️  High blood glucose — monitor for diabetic complications.")
    if creatinine > 2:
        notes.append("⚠️  Elevated creatinine — possible renal impairment.")
    if bmi > 35:
        notes.append("⚠️  Obesity class II/III — increased surgical and recovery risk.")
    if hemoglobin < 10:
        notes.append("⚠️  Low hemoglobin — evaluate for anaemia.")
    if comorbidities >= 3:
        notes.append("⚠️  Multiple comorbidities — multidisciplinary care recommended.")
    if not notes:
        notes.append("✅  No immediate critical flags detected.")

    clinical_notes = "\n".join(notes)

    return recovery_text, risk_text, similar, clinical_notes


# ─────────────────────────────────────────────────────────────────────────────
# Gradio UI
# ─────────────────────────────────────────────────────────────────────────────

CSS = """
body { font-family: 'Inter', sans-serif; }
.gr-button-primary { background: #2EC4B6 !important; border-color: #2EC4B6 !important; }
h1 { color: #2EC4B6; }
"""

with gr.Blocks(css=CSS, title="GenCare – Medical AI Analytics") as demo:
    gr.Markdown("""
    # 🏥 GenCare – Medical AI Healthcare Predictive Analytics
    **Predict patient recovery outcomes and assess health risk using Random Forest ML models.**
    Enter patient clinical data below and click **Analyse Patient** to get predictions.
    ---
    """)

    with gr.Row():
        with gr.Column(scale=1):
            gr.Markdown("### 👤 Patient Demographics")
            age       = gr.Slider(18, 90, value=45, step=1, label="Age (years)")
            gender    = gr.Radio(GENDER_OPTIONS, value="Male", label="Gender")
            bmi       = gr.Slider(15.0, 50.0, value=26.5, step=0.1, label="BMI")
            condition = gr.Dropdown(CONDITION_OPTIONS, value="Diabetes", label="Primary Condition")

        with gr.Column(scale=1):
            gr.Markdown("### 🩺 Vital Signs")
            bp          = gr.Slider(70, 200, value=120, step=1, label="Blood Pressure (mmHg)")
            glucose     = gr.Slider(70, 300, value=100, step=1, label="Blood Glucose (mg/dL)")
            cholesterol = gr.Slider(100, 320, value=190, step=1, label="Cholesterol (mg/dL)")
            heart_rate  = gr.Slider(40, 130, value=75, step=1, label="Heart Rate (bpm)")

        with gr.Column(scale=1):
            gr.Markdown("### 🔬 Lab Results & History")
            hemoglobin   = gr.Slider(6.0, 20.0, value=13.5, step=0.1, label="Hemoglobin (g/dL)")
            creatinine   = gr.Slider(0.3, 5.0, value=1.0, step=0.1, label="Creatinine (mg/dL)")
            stay_days    = gr.Slider(1, 30, value=5, step=1, label="Hospital Stay (days)")
            comorbidities = gr.Slider(0, 5, value=1, step=1, label="Number of Comorbidities")
            prior_visits  = gr.Slider(0, 20, value=2, step=1, label="Prior Hospital Visits")

    analyse_btn = gr.Button("🔍 Analyse Patient", variant="primary", size="lg")

    gr.Markdown("---")
    gr.Markdown("### 📊 Prediction Results")

    with gr.Row():
        recovery_out = gr.Markdown(label="Recovery Outcome")
        risk_out     = gr.Markdown(label="Risk Assessment")

    gr.Markdown("### 🗒️ Clinical Alerts")
    notes_out = gr.Markdown()

    gr.Markdown("### 👥 Similar Historical Patients")
    similar_out = gr.Dataframe(label="Nearest Matching Cases", wrap=True)

    gr.Markdown("---")
    gr.Markdown("""
    > **Disclaimer:** GenCare is a research prototype. Predictions are based on synthetic training data
    > and are **not** intended for real clinical decision-making. Always consult a qualified clinician.
    """)

    analyse_btn.click(
        fn=predict,
        inputs=[age, gender, bmi, bp, glucose, cholesterol,
                heart_rate, creatinine, hemoglobin,
                stay_days, comorbidities, prior_visits, condition],
        outputs=[recovery_out, risk_out, similar_out, notes_out],
    )

if __name__ == "__main__":
    demo.launch(server_name="0.0.0.0", server_port=7860, share=False)

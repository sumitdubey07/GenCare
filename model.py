"""
GenCare – Medical AI Healthcare Predictive Analytics
model.py: Data preprocessing, model training, evaluation, and chart generation
"""

import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import matplotlib
matplotlib.use("Agg")
import seaborn as sns
import joblib
import os
from sklearn.ensemble import RandomForestRegressor, RandomForestClassifier
from sklearn.model_selection import train_test_split, cross_val_score
from sklearn.preprocessing import StandardScaler, LabelEncoder
from sklearn.metrics import (
    mean_absolute_error, mean_squared_error, r2_score,
    classification_report, confusion_matrix, roc_auc_score, roc_curve,
)
from sklearn.impute import SimpleImputer

# ── Reproducibility ──────────────────────────────────────────────────────────
RANDOM_STATE = 42
np.random.seed(RANDOM_STATE)

# ── Palette ──────────────────────────────────────────────────────────────────
PALETTE   = ["#2EC4B6", "#E63946", "#457B9D", "#F4A261", "#2D6A4F"]
BG_COLOR  = "#0F1117"
TEXT_COLOR = "#E0E0E0"

def set_style():
    plt.rcParams.update({
        "figure.facecolor":  BG_COLOR,
        "axes.facecolor":    "#1A1D27",
        "axes.edgecolor":    "#2E3347",
        "axes.labelcolor":   TEXT_COLOR,
        "xtick.color":       TEXT_COLOR,
        "ytick.color":       TEXT_COLOR,
        "text.color":        TEXT_COLOR,
        "grid.color":        "#2E3347",
        "grid.linestyle":    "--",
        "grid.alpha":        0.5,
        "axes.titlesize":    13,
        "axes.titleweight":  "bold",
        "font.family":       "DejaVu Sans",
    })

# ─────────────────────────────────────────────────────────────────────────────
# 1. SYNTHETIC DATASET
# ─────────────────────────────────────────────────────────────────────────────

def generate_dataset(n=2000):
    """Generate a realistic synthetic patient dataset."""
    ages        = np.random.randint(18, 90, n)
    bmi         = np.round(np.random.normal(27, 5, n).clip(15, 50), 1)
    blood_pres  = np.random.randint(70, 180, n)
    glucose     = np.random.randint(70, 300, n)
    cholesterol = np.random.randint(100, 320, n)
    heart_rate  = np.random.randint(50, 120, n)
    creatinine  = np.round(np.random.normal(1.0, 0.4, n).clip(0.3, 4.5), 2)
    hemoglobin  = np.round(np.random.normal(13.5, 1.8, n).clip(7, 20), 1)
    stay_days   = np.random.randint(1, 30, n)
    comorbid    = np.random.randint(0, 5, n)
    prior_visits = np.random.randint(0, 20, n)
    gender      = np.random.choice(["Male", "Female"], n)
    condition   = np.random.choice(
        ["Diabetes", "Hypertension", "Cardiac", "Renal", "Respiratory", "Orthopedic"], n
    )

    # Recovery score (0-100): influenced by clinical variables
    recovery = (
        85
        - (ages / 90) * 20
        - (bmi - 22).clip(0) * 0.5
        - (blood_pres - 120).clip(0) * 0.08
        - (glucose - 100).clip(0) * 0.05
        - (cholesterol - 180).clip(0) * 0.04
        + (hemoglobin - 12).clip(0) * 1.5
        - creatinine * 3
        - comorbid * 4
        + np.random.normal(0, 5, n)
    ).clip(0, 100).round(1)

    # High-risk flag (binary)
    risk = ((blood_pres > 140) | (glucose > 200) | (creatinine > 2) |
            (comorbid >= 3) | (bmi > 35)).astype(int)

    df = pd.DataFrame({
        "Age": ages, "Gender": gender, "BMI": bmi,
        "BloodPressure": blood_pres, "Glucose": glucose,
        "Cholesterol": cholesterol, "HeartRate": heart_rate,
        "Creatinine": creatinine, "Hemoglobin": hemoglobin,
        "StayDays": stay_days, "Comorbidities": comorbid,
        "PriorVisits": prior_visits, "Condition": condition,
        "RecoveryScore": recovery, "HighRisk": risk,
    })
    return df


# ─────────────────────────────────────────────────────────────────────────────
# 2. PREPROCESSING
# ─────────────────────────────────────────────────────────────────────────────

def preprocess(df):
    df = df.copy()
    le_gender    = LabelEncoder().fit(df["Gender"])
    le_condition = LabelEncoder().fit(df["Condition"])
    df["Gender_enc"]    = le_gender.transform(df["Gender"])
    df["Condition_enc"] = le_condition.transform(df["Condition"])

    feature_cols = [
        "Age", "Gender_enc", "BMI", "BloodPressure", "Glucose",
        "Cholesterol", "HeartRate", "Creatinine", "Hemoglobin",
        "StayDays", "Comorbidities", "PriorVisits", "Condition_enc",
    ]

    X = df[feature_cols]
    y_reg = df["RecoveryScore"]
    y_cls = df["HighRisk"]

    imputer = SimpleImputer(strategy="median")
    scaler  = StandardScaler()

    X_imp = imputer.fit_transform(X)
    X_sc  = scaler.fit_transform(X_imp)

    return X_sc, y_reg, y_cls, feature_cols, scaler, imputer, le_gender, le_condition


# ─────────────────────────────────────────────────────────────────────────────
# 3. TRAINING
# ─────────────────────────────────────────────────────────────────────────────

def train_models(X, y_reg, y_cls):
    X_tr, X_te, yr_tr, yr_te, yc_tr, yc_te = train_test_split(
        X, y_reg, y_cls, test_size=0.2, random_state=RANDOM_STATE
    )

    # Regressor
    rf_reg = RandomForestRegressor(n_estimators=150, max_depth=12,
                                   min_samples_split=5, random_state=RANDOM_STATE, n_jobs=-1)
    rf_reg.fit(X_tr, yr_tr)

    # Classifier
    rf_cls = RandomForestClassifier(n_estimators=150, max_depth=12,
                                    min_samples_split=5, random_state=RANDOM_STATE,
                                    class_weight="balanced", n_jobs=-1)
    rf_cls.fit(X_tr, yc_tr)

    return rf_reg, rf_cls, X_tr, X_te, yr_tr, yr_te, yc_tr, yc_te


# ─────────────────────────────────────────────────────────────────────────────
# 4. EVALUATION
# ─────────────────────────────────────────────────────────────────────────────

def evaluate(rf_reg, rf_cls, X_te, yr_te, yc_te):
    yr_pred = rf_reg.predict(X_te)
    yc_pred = rf_cls.predict(X_te)
    yc_prob = rf_cls.predict_proba(X_te)[:, 1]

    reg_metrics = {
        "MAE":  round(mean_absolute_error(yr_te, yr_pred), 3),
        "RMSE": round(np.sqrt(mean_squared_error(yr_te, yr_pred)), 3),
        "R2":   round(r2_score(yr_te, yr_pred), 3),
    }
    cls_metrics = {
        "ROC_AUC":  round(roc_auc_score(yc_te, yc_prob), 3),
        "Report":   classification_report(yc_te, yc_pred, target_names=["Low Risk", "High Risk"]),
        "CM":       confusion_matrix(yc_te, yc_pred),
        "fpr":      roc_curve(yc_te, yc_prob)[0],
        "tpr":      roc_curve(yc_te, yc_prob)[1],
    }

    print("\n── Recovery Score Regression ──")
    for k, v in reg_metrics.items():
        print(f"  {k}: {v}")
    print("\n── High-Risk Classification ──")
    print(f"  ROC-AUC: {cls_metrics['ROC_AUC']}")
    print(cls_metrics["Report"])

    return reg_metrics, cls_metrics, yr_pred, yc_pred, yc_prob


# ─────────────────────────────────────────────────────────────────────────────
# 5. VISUALIZATIONS
# ─────────────────────────────────────────────────────────────────────────────

def save_fig(name):
    path = os.path.join(".", f"{name}.png")
    plt.savefig(path, dpi=130, bbox_inches="tight", facecolor=BG_COLOR)
    plt.close()
    print(f"  ✓ saved {name}.png")


def plot_recovery_distribution(df):
    set_style()
    fig, axes = plt.subplots(1, 2, figsize=(12, 4.5))
    fig.suptitle("Patient Recovery Score Distribution", fontsize=15, fontweight="bold", color=TEXT_COLOR)

    axes[0].hist(df["RecoveryScore"], bins=40, color=PALETTE[0], edgecolor="none", alpha=0.85)
    axes[0].set_xlabel("Recovery Score (0–100)")
    axes[0].set_ylabel("Patient Count")
    axes[0].set_title("Overall Distribution")
    axes[0].axvline(df["RecoveryScore"].mean(), color=PALETTE[1], lw=2, linestyle="--",
                    label=f"Mean: {df['RecoveryScore'].mean():.1f}")
    axes[0].legend()

    sns.boxplot(data=df, x="Condition", y="RecoveryScore", ax=axes[1],
                palette=PALETTE[:6], flierprops={"marker": "o", "markerfacecolor": PALETTE[1], "markersize": 3})
    axes[1].set_title("Recovery by Condition")
    axes[1].set_xlabel("Condition")
    axes[1].set_ylabel("Recovery Score")
    axes[1].tick_params(axis="x", rotation=30)

    plt.tight_layout()
    save_fig("recovery_distribution")


def plot_risk_distribution(df):
    set_style()
    fig, axes = plt.subplots(1, 2, figsize=(10, 4.5))
    fig.suptitle("High-Risk Patient Analysis", fontsize=15, fontweight="bold", color=TEXT_COLOR)

    counts = df["HighRisk"].value_counts()
    labels = ["Low Risk", "High Risk"]
    colors = [PALETTE[0], PALETTE[1]]
    wedges, texts, autotexts = axes[0].pie(
        counts, labels=labels, colors=colors,
        autopct="%1.1f%%", startangle=140,
        wedgeprops={"edgecolor": BG_COLOR, "linewidth": 2},
        textprops={"color": TEXT_COLOR, "fontsize": 11},
    )
    for a in autotexts:
        a.set_color(BG_COLOR)
    axes[0].set_title("Risk Class Distribution")

    risk_by_cond = df.groupby(["Condition", "HighRisk"]).size().unstack(fill_value=0)
    risk_by_cond.plot(kind="bar", ax=axes[1], color=[PALETTE[0], PALETTE[1]],
                      edgecolor="none", alpha=0.9)
    axes[1].set_title("Risk Count by Condition")
    axes[1].set_xlabel("Condition")
    axes[1].set_ylabel("Patient Count")
    axes[1].tick_params(axis="x", rotation=30)
    axes[1].legend(["Low Risk", "High Risk"], framealpha=0.3)

    plt.tight_layout()
    save_fig("risk_distribution")


def plot_correlation_heatmap(df):
    set_style()
    numeric_cols = ["Age", "BMI", "BloodPressure", "Glucose", "Cholesterol",
                    "HeartRate", "Creatinine", "Hemoglobin", "StayDays",
                    "Comorbidities", "PriorVisits", "RecoveryScore", "HighRisk"]
    corr = df[numeric_cols].corr()

    fig, ax = plt.subplots(figsize=(11, 9))
    mask = np.triu(np.ones_like(corr, dtype=bool))
    cmap = sns.diverging_palette(220, 10, as_cmap=True)
    sns.heatmap(corr, mask=mask, cmap=cmap, center=0, annot=True, fmt=".2f",
                annot_kws={"size": 7.5}, linewidths=0.4, linecolor="#2E3347",
                ax=ax, cbar_kws={"shrink": 0.75})
    ax.set_title("Clinical Features – Correlation Matrix", fontsize=14, fontweight="bold")
    plt.tight_layout()
    save_fig("correlation_heatmap")


def plot_feature_importance(rf_reg, feature_cols):
    set_style()
    importances = pd.Series(rf_reg.feature_importances_, index=feature_cols).sort_values()
    colors = [PALETTE[1] if v > importances.quantile(0.75) else PALETTE[2] for v in importances]

    fig, ax = plt.subplots(figsize=(9, 6))
    bars = ax.barh(importances.index, importances.values, color=colors, edgecolor="none", alpha=0.9)
    ax.set_title("Feature Importance – Recovery Score Model", fontsize=13, fontweight="bold")
    ax.set_xlabel("Importance (Mean Decrease Impurity)")
    ax.set_xlim(0, importances.max() * 1.15)

    for bar, val in zip(bars, importances.values):
        ax.text(val + 0.001, bar.get_y() + bar.get_height() / 2,
                f"{val:.4f}", va="center", fontsize=8, color=TEXT_COLOR)
    plt.tight_layout()
    save_fig("feature_importance")


def plot_confusion_matrix(cm):
    set_style()
    fig, ax = plt.subplots(figsize=(6, 5))
    sns.heatmap(cm, annot=True, fmt="d", cmap="Blues",
                xticklabels=["Low Risk", "High Risk"],
                yticklabels=["Low Risk", "High Risk"],
                linewidths=0.5, linecolor="#2E3347", ax=ax,
                annot_kws={"size": 14, "weight": "bold"})
    ax.set_xlabel("Predicted Label")
    ax.set_ylabel("True Label")
    ax.set_title("Confusion Matrix – High-Risk Classifier", fontsize=13, fontweight="bold")
    plt.tight_layout()
    save_fig("confusion_matrix")


def plot_roc_curve(fpr, tpr, auc_score):
    set_style()
    fig, ax = plt.subplots(figsize=(7, 5.5))
    ax.plot(fpr, tpr, color=PALETTE[0], lw=2.5, label=f"ROC AUC = {auc_score:.3f}")
    ax.plot([0, 1], [0, 1], color="#555", lw=1.5, linestyle="--", label="Random Classifier")
    ax.fill_between(fpr, tpr, alpha=0.1, color=PALETTE[0])
    ax.set_xlabel("False Positive Rate")
    ax.set_ylabel("True Positive Rate")
    ax.set_title("ROC Curve – High-Risk Classification", fontsize=13, fontweight="bold")
    ax.legend(loc="lower right")
    plt.tight_layout()
    save_fig("roc_curve")


def plot_predicted_vs_actual(yr_te, yr_pred):
    set_style()
    fig, axes = plt.subplots(1, 2, figsize=(12, 5))
    fig.suptitle("Recovery Score – Predicted vs Actual", fontsize=14, fontweight="bold", color=TEXT_COLOR)

    axes[0].scatter(yr_te, yr_pred, alpha=0.35, color=PALETTE[0], edgecolors="none", s=18)
    mn, mx = min(yr_te.min(), yr_pred.min()), max(yr_te.max(), yr_pred.max())
    axes[0].plot([mn, mx], [mn, mx], color=PALETTE[1], lw=1.8, linestyle="--", label="Perfect Fit")
    axes[0].set_xlabel("Actual Recovery Score")
    axes[0].set_ylabel("Predicted Recovery Score")
    axes[0].set_title("Scatter: Actual vs Predicted")
    axes[0].legend()

    residuals = np.array(yr_te) - yr_pred
    axes[1].hist(residuals, bins=40, color=PALETTE[2], edgecolor="none", alpha=0.85)
    axes[1].axvline(0, color=PALETTE[1], lw=2, linestyle="--")
    axes[1].set_xlabel("Residual (Actual − Predicted)")
    axes[1].set_ylabel("Count")
    axes[1].set_title("Residual Distribution")

    plt.tight_layout()
    save_fig("predicted_vs_actual")


def plot_age_recovery(df):
    set_style()
    fig, ax = plt.subplots(figsize=(10, 5))
    for cond, grp in df.groupby("Condition"):
        ax.scatter(grp["Age"], grp["RecoveryScore"], alpha=0.3, s=14, label=cond)
    ax.set_xlabel("Patient Age")
    ax.set_ylabel("Recovery Score")
    ax.set_title("Recovery Score vs Age by Condition", fontsize=13, fontweight="bold")
    ax.legend(fontsize=8, framealpha=0.3)
    plt.tight_layout()
    save_fig("age_recovery_analysis")


# ─────────────────────────────────────────────────────────────────────────────
# 6. MAIN
# ─────────────────────────────────────────────────────────────────────────────

if __name__ == "__main__":
    print("=" * 55)
    print("  GenCare – Healthcare Predictive Analytics")
    print("=" * 55)

    print("\n[1/6] Generating synthetic patient dataset …")
    df = generate_dataset(n=2000)
    print(f"      Dataset shape: {df.shape}")
    print(f"      High-risk patients: {df['HighRisk'].sum()} ({df['HighRisk'].mean()*100:.1f}%)")

    print("\n[2/6] Preprocessing …")
    X, y_reg, y_cls, feature_cols, scaler, imputer, le_g, le_c = preprocess(df)

    print("\n[3/6] Training Random Forest models …")
    rf_reg, rf_cls, X_tr, X_te, yr_tr, yr_te, yc_tr, yc_te = train_models(X, y_reg, y_cls)

    print("\n[4/6] Evaluating …")
    reg_metrics, cls_metrics, yr_pred, yc_pred, yc_prob = evaluate(
        rf_reg, rf_cls, X_te, yr_te, yc_te
    )

    print("\n[5/6] Generating visualizations …")
    plot_recovery_distribution(df)
    plot_risk_distribution(df)
    plot_correlation_heatmap(df)
    plot_feature_importance(rf_reg, feature_cols)
    plot_confusion_matrix(cls_metrics["CM"])
    plot_roc_curve(cls_metrics["fpr"], cls_metrics["tpr"], cls_metrics["ROC_AUC"])
    plot_predicted_vs_actual(yr_te, yr_pred)
    plot_age_recovery(df)

    print("\n[6/6] Saving models …")
    joblib.dump({"reg": rf_reg, "cls": rf_cls,
                 "scaler": scaler, "imputer": imputer,
                 "le_gender": le_g, "le_condition": le_c,
                 "features": feature_cols}, "gencare_model.pkl")
    df.to_csv("patient_data.csv", index=False)
    print("      ✓ gencare_model.pkl")
    print("      ✓ patient_data.csv")

    print("\n✅  Training complete!")
    print(f"   Recovery R²:  {reg_metrics['R2']}")
    print(f"   Risk ROC-AUC: {cls_metrics['ROC_AUC']}")

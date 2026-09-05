# =============================================================================
#  CodeAlpha ML Internship — Task 1: Credit Scoring Model
#  Author  : [Your Name]
#  Program : Machine Learning Internship — CodeAlpha
#  Desc    : Predict creditworthiness using classification algorithms
# =============================================================================

# ── IMPORTS ──────────────────────────────────────────────────────────────────
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import matplotlib.gridspec as gridspec
import seaborn as sns
import warnings
warnings.filterwarnings("ignore")

from sklearn.model_selection       import train_test_split, cross_val_score, StratifiedKFold
from sklearn.preprocessing         import StandardScaler, LabelEncoder
from sklearn.linear_model          import LogisticRegression
from sklearn.tree                  import DecisionTreeClassifier
from sklearn.ensemble              import RandomForestClassifier
from sklearn.metrics               import (
    accuracy_score, precision_score, recall_score,
    f1_score, roc_auc_score, confusion_matrix,
    classification_report, roc_curve
)
from sklearn.pipeline              import Pipeline
from sklearn.impute                import SimpleImputer


# ─────────────────────────────────────────────────────────────────────────────
#  STEP 1 — SYNTHETIC DATASET GENERATION
#  (Replace this section with your real CSV using pd.read_csv())
# ─────────────────────────────────────────────────────────────────────────────

def generate_dataset(n: int = 10_000, seed: int = 42) -> pd.DataFrame:
    """
    Generates a realistic synthetic credit dataset.
    Replace with:  df = pd.read_csv('your_credit_data.csv')
    """
    rng = np.random.default_rng(seed)

    # ── Core financial features ──────────────────────────────────────────────
    age              = rng.integers(21, 70, n)
    annual_income    = rng.normal(700_000, 250_000, n).clip(100_000, 3_000_000)
    monthly_debt     = rng.normal(15_000, 8_000, n).clip(0, 150_000)
    credit_score     = rng.integers(300, 851, n)
    loan_amount      = rng.normal(500_000, 300_000, n).clip(10_000, 5_000_000)
    loan_tenure_mo   = rng.choice([12, 24, 36, 48, 60, 84, 120], n)
    num_open_accounts= rng.integers(1, 15, n)
    num_credit_cards = rng.integers(0, 8, n)
    hard_inquiries   = rng.integers(0, 10, n)

    # ── Payment & history features ───────────────────────────────────────────
    payment_history_pct  = rng.beta(8, 2, n) * 100           # skew toward high %
    credit_utilization   = rng.beta(2, 5, n) * 100           # skew toward low %
    credit_age_months    = rng.integers(6, 300, n)
    derogatory_marks     = rng.choice([0,0,0,1,1,2,3], n)    # most have none
    bankruptcies         = rng.choice([0,0,0,0,1], n)
    employment_type      = rng.choice(
        ['Salaried','Self-employed','Freelance','Business'], n,
        p=[0.55, 0.25, 0.10, 0.10]
    )
    income_volatility    = rng.beta(2, 8, n) * 100           # % std/mean income

    # ── Engineered features (computed) ───────────────────────────────────────
    dti = (monthly_debt / (annual_income / 12)) * 100         # Debt-to-Income %
    emi = (loan_amount * 0.009) / (1 - (1.009 ** -loan_tenure_mo))
    emi_income_ratio = (emi / (annual_income / 12)) * 100

    # ── Target: default (1) or not (0) ───────────────────────────────────────
    # Risk score drives class label (mimics real-world patterns)
    risk = (
        (850 - credit_score) / 550 * 30 +
        np.clip(dti, 0, 80) / 80 * 25 +
        credit_utilization / 100 * 20 +
        (100 - payment_history_pct) / 100 * 15 +
        derogatory_marks * 4 +
        bankruptcies * 10 +
        hard_inquiries * 1.5 +
        income_volatility * 0.2 +
        np.where(employment_type == 'Freelance', 4, 0) +
        np.where(employment_type == 'Self-employed', 2, 0)
    )
    noise      = rng.normal(0, 5, n)
    threshold  = np.percentile(risk + noise, 78)             # ~22% default rate
    default    = ((risk + noise) > threshold).astype(int)

    df = pd.DataFrame({
        "age"                 : age,
        "annual_income"       : annual_income.astype(int),
        "monthly_debt"        : monthly_debt.astype(int),
        "credit_score"        : credit_score,
        "loan_amount"         : loan_amount.astype(int),
        "loan_tenure_months"  : loan_tenure_mo,
        "num_open_accounts"   : num_open_accounts,
        "num_credit_cards"    : num_credit_cards,
        "hard_inquiries_12m"  : hard_inquiries,
        "payment_history_pct" : payment_history_pct.round(2),
        "credit_utilization"  : credit_utilization.round(2),
        "credit_age_months"   : credit_age_months,
        "derogatory_marks"    : derogatory_marks,
        "bankruptcies"        : bankruptcies,
        "employment_type"     : employment_type,
        "income_volatility_pct": income_volatility.round(2),
        "debt_to_income_pct"  : dti.round(2),
        "emi_income_ratio_pct": emi_income_ratio.round(2),
        "default"             : default
    })
    return df


# ─────────────────────────────────────────────────────────────────────────────
#  STEP 2 — FEATURE ENGINEERING
# ─────────────────────────────────────────────────────────────────────────────

def engineer_features(df: pd.DataFrame) -> pd.DataFrame:
    """Adds derived/transformed features to improve model signal."""
    df = df.copy()

    # Log-transform right-skewed columns
    df["log_annual_income"] = np.log1p(df["annual_income"])
    df["log_loan_amount"]   = np.log1p(df["loan_amount"])
    df["log_derogatory"]    = np.log1p(df["derogatory_marks"])  # compresses outliers

    # Weighted credit age (gives more weight to older accounts)
    df["weighted_credit_age"] = df["credit_age_months"] * 0.6 + (
        df["credit_age_months"] / (df["num_open_accounts"] + 1)
    ) * 0.4

    # Risk composite: high DTI + high utilization = danger signal
    df["risk_composite"] = (
        df["debt_to_income_pct"] * 0.4 +
        df["credit_utilization"] * 0.3 +
        (100 - df["payment_history_pct"]) * 0.3
    )

    # Credit score band (ordinal)
    df["credit_band"] = pd.cut(
        df["credit_score"],
        bins=[299, 579, 669, 739, 799, 851],
        labels=[0, 1, 2, 3, 4]          # Very Poor → Exceptional
    ).astype(int)

    # Debt burden flag
    df["high_dti_flag"]  = (df["debt_to_income_pct"] > 43).astype(int)
    df["high_util_flag"] = (df["credit_utilization"] > 30).astype(int)
    df["miss_payment_flag"] = (df["payment_history_pct"] < 80).astype(int)

    # Encode categorical
    le = LabelEncoder()
    df["employment_enc"] = le.fit_transform(df["employment_type"])

    return df


# ─────────────────────────────────────────────────────────────────────────────
#  STEP 3 — DATA PREPROCESSING
# ─────────────────────────────────────────────────────────────────────────────

FEATURE_COLS = [
    "age", "log_annual_income", "monthly_debt", "credit_score",
    "log_loan_amount", "loan_tenure_months", "num_open_accounts",
    "num_credit_cards", "hard_inquiries_12m", "payment_history_pct",
    "credit_utilization", "weighted_credit_age", "log_derogatory",
    "bankruptcies", "employment_enc", "income_volatility_pct",
    "debt_to_income_pct", "emi_income_ratio_pct", "risk_composite",
    "credit_band", "high_dti_flag", "high_util_flag", "miss_payment_flag"
]

TARGET_COL = "default"


def preprocess(df: pd.DataFrame):
    """Split, impute, and scale the dataset."""
    X = df[FEATURE_COLS]
    y = df[TARGET_COL]

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.20, random_state=42, stratify=y
    )

    print(f"\n{'─'*55}")
    print(f"  Dataset split")
    print(f"{'─'*55}")
    print(f"  Train set : {X_train.shape[0]:,} rows")
    print(f"  Test  set : {X_test.shape[0]:,} rows")
    print(f"  Features  : {X_train.shape[1]}")
    print(f"  Default % : {y.mean()*100:.1f}%  (class imbalance ~{(1/y.mean()-1):.1f}:1)")

    imputer = SimpleImputer(strategy="median")
    scaler  = StandardScaler()

    X_train_s = scaler.fit_transform(imputer.fit_transform(X_train))
    X_test_s  = scaler.transform(imputer.transform(X_test))

    return X_train_s, X_test_s, y_train, y_test, X_train, X_test


# ─────────────────────────────────────────────────────────────────────────────
#  STEP 4 — MODEL DEFINITIONS
# ─────────────────────────────────────────────────────────────────────────────

def get_models() -> dict:
    """Returns the three classifier models as a dict."""
    return {
        "Logistic Regression": LogisticRegression(
            C=1.0, solver="lbfgs", max_iter=1000,
            class_weight="balanced", random_state=42
        ),
        "Decision Tree": DecisionTreeClassifier(
            max_depth=8, min_samples_leaf=20,
            criterion="gini", class_weight="balanced",
            random_state=42
        ),
        "Random Forest": RandomForestClassifier(
            n_estimators=200, max_depth=12,
            min_samples_leaf=10, max_features="sqrt",
            class_weight="balanced", n_jobs=-1,
            random_state=42
        ),
    }


# ─────────────────────────────────────────────────────────────────────────────
#  STEP 5 — TRAINING & EVALUATION
# ─────────────────────────────────────────────────────────────────────────────

def evaluate_model(name, model, X_train, X_test, y_train, y_test) -> dict:
    """Train, predict, and compute all evaluation metrics."""
    model.fit(X_train, y_train)
    y_pred  = model.predict(X_test)
    y_proba = model.predict_proba(X_test)[:, 1]

    # Cross-validation F1
    cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)
    cv_f1 = cross_val_score(model, X_train, y_train, cv=cv,
                             scoring="f1", n_jobs=-1).mean()

    metrics = {
        "name"      : name,
        "model"     : model,
        "y_pred"    : y_pred,
        "y_proba"   : y_proba,
        "accuracy"  : accuracy_score(y_test, y_pred),
        "precision" : precision_score(y_test, y_pred),
        "recall"    : recall_score(y_test, y_pred),
        "f1"        : f1_score(y_test, y_pred),
        "roc_auc"   : roc_auc_score(y_test, y_proba),
        "cv_f1"     : cv_f1,
        "cm"        : confusion_matrix(y_test, y_pred),
    }
    return metrics


def print_report(results: list):
    """Pretty-print comparison table for all models."""
    print(f"\n{'═'*75}")
    print("  MODEL EVALUATION RESULTS")
    print(f"{'═'*75}")
    header = f"  {'Model':<22} {'Accuracy':>9} {'Precision':>10} {'Recall':>8} {'F1':>8} {'AUC-ROC':>9} {'CV-F1':>8}"
    print(header)
    print(f"  {'─'*71}")
    for r in results:
        print(
            f"  {r['name']:<22} "
            f"{r['accuracy']*100:>8.2f}% "
            f"{r['precision']*100:>9.2f}% "
            f"{r['recall']*100:>7.2f}% "
            f"{r['f1']*100:>7.2f}% "
            f"{r['roc_auc']:>9.4f} "
            f"{r['cv_f1']*100:>7.2f}%"
        )
    print(f"{'═'*75}")

    # Detailed classification reports
    for r in results:
        print(f"\n  ── {r['name']} — Classification Report ──")
        # We need original y_test — pass it through result dict
        print(classification_report(r["y_test"], r["y_pred"],
                                    target_names=["No Default", "Default"],
                                    digits=4))


# ─────────────────────────────────────────────────────────────────────────────
#  STEP 6 — VISUALIZATIONS
# ─────────────────────────────────────────────────────────────────────────────

PALETTE = {
    "Logistic Regression": "#00c9a0",
    "Decision Tree"      : "#ffb347",
    "Random Forest"      : "#00d4ff",
}

def plot_all(results: list, df: pd.DataFrame, feature_names: list):
    """Generates a comprehensive 3×3 visualization dashboard."""
    plt.style.use("dark_background")
    fig = plt.figure(figsize=(20, 17), facecolor="#0a1628")
    fig.suptitle(
        "CreditIQ — Credit Scoring Model  |  CodeAlpha ML Internship Task 1",
        fontsize=16, fontweight="bold", color="white", y=0.98
    )
    gs = gridspec.GridSpec(3, 3, figure=fig, hspace=0.42, wspace=0.35)

    # ── 1. ROC Curves ────────────────────────────────────────────────────────
    ax1 = fig.add_subplot(gs[0, 0])
    ax1.set_facecolor("#112240")
    ax1.plot([0,1],[0,1],"--", color="#4a6891", linewidth=1, label="Random (0.50)")
    for r in results:
        fpr, tpr, _ = roc_curve(r["y_test"], r["y_proba"])
        ax1.plot(fpr, tpr, color=PALETTE[r["name"]], linewidth=2,
                 label=f"{r['name']} ({r['roc_auc']:.3f})")
    ax1.set_title("ROC Curves", color="white", fontsize=11, pad=8)
    ax1.set_xlabel("False Positive Rate", color="#8ba3c7", fontsize=9)
    ax1.set_ylabel("True Positive Rate", color="#8ba3c7", fontsize=9)
    ax1.tick_params(colors="#8ba3c7", labelsize=8)
    ax1.legend(fontsize=8, facecolor="#162d4a", labelcolor="white",
               edgecolor="#2a4a6a")
    ax1.spines[:].set_color("#2a4a6a")

    # ── 2. Metrics Bar Chart ─────────────────────────────────────────────────
    ax2 = fig.add_subplot(gs[0, 1])
    ax2.set_facecolor("#112240")
    metrics_names = ["Accuracy", "Precision", "Recall", "F1", "AUC-ROC"]
    x = np.arange(len(metrics_names))
    width = 0.25
    for i, r in enumerate(results):
        vals = [r["accuracy"], r["precision"], r["recall"],
                r["f1"], r["roc_auc"]]
        bars = ax2.bar(x + i*width, vals, width,
                       color=PALETTE[r["name"]], alpha=0.88,
                       label=r["name"], zorder=3)
        for bar, v in zip(bars, vals):
            ax2.text(bar.get_x()+bar.get_width()/2, bar.get_height()+0.005,
                     f"{v:.2f}", ha="center", va="bottom",
                     fontsize=6.5, color="white")
    ax2.set_xticks(x + width)
    ax2.set_xticklabels(metrics_names, fontsize=9, color="#8ba3c7")
    ax2.set_ylim(0, 1.12)
    ax2.set_title("Evaluation Metrics — All Models", color="white", fontsize=11, pad=8)
    ax2.tick_params(colors="#8ba3c7", labelsize=8)
    ax2.legend(fontsize=8, facecolor="#162d4a", labelcolor="white",
               edgecolor="#2a4a6a")
    ax2.spines[:].set_color("#2a4a6a")
    ax2.set_facecolor("#112240")
    ax2.yaxis.grid(True, color="#1e3a5f", linewidth=0.5, zorder=0)

    # ── 3. Feature Importance (Random Forest) ────────────────────────────────
    ax3 = fig.add_subplot(gs[0, 2])
    ax3.set_facecolor("#112240")
    rf_model  = next(r["model"] for r in results if r["name"]=="Random Forest")
    importances = rf_model.feature_importances_
    idx         = np.argsort(importances)[-12:]           # top 12
    colors_fi   = ["#00d4ff" if importances[i] > np.median(importances) else "#378ADD"
                   for i in idx]
    ax3.barh(np.array(feature_names)[idx], importances[idx],
             color=colors_fi, alpha=0.9)
    ax3.set_title("Feature Importance (Random Forest)", color="white", fontsize=11, pad=8)
    ax3.tick_params(colors="#8ba3c7", labelsize=8)
    ax3.spines[:].set_color("#2a4a6a")
    ax3.xaxis.grid(True, color="#1e3a5f", linewidth=0.5, zorder=0)

    # ── 4, 5, 6 — Confusion Matrices ─────────────────────────────────────────
    for col_idx, r in enumerate(results):
        ax = fig.add_subplot(gs[1, col_idx])
        ax.set_facecolor("#112240")
        cm   = r["cm"]
        norm = cm.astype("float") / cm.sum(axis=1)[:, np.newaxis]
        cmap = sns.diverging_palette(230, 20, as_cmap=True)
        sns.heatmap(norm, annot=cm, fmt="d", cmap="Blues",
                    linewidths=0.5, linecolor="#1a3a5e",
                    cbar=False, ax=ax,
                    xticklabels=["No Default","Default"],
                    yticklabels=["No Default","Default"],
                    annot_kws={"size": 11, "weight": "bold", "color": "white"})
        ax.set_title(f"Confusion Matrix\n{r['name']}", color="white", fontsize=10, pad=6)
        ax.set_xlabel("Predicted", color="#8ba3c7", fontsize=9)
        ax.set_ylabel("Actual", color="#8ba3c7", fontsize=9)
        ax.tick_params(colors="#8ba3c7", labelsize=8)

    # ── 7. Default probability distribution ──────────────────────────────────
    ax7 = fig.add_subplot(gs[2, 0])
    ax7.set_facecolor("#112240")
    rf_res = next(r for r in results if r["name"]=="Random Forest")
    proba_no_def = rf_res["y_proba"][rf_res["y_test"]==0]
    proba_def    = rf_res["y_proba"][rf_res["y_test"]==1]
    ax7.hist(proba_no_def, bins=40, alpha=0.7, color="#00ff9d",
             label="No Default", density=True)
    ax7.hist(proba_def,    bins=40, alpha=0.7, color="#ff5c5c",
             label="Default",    density=True)
    ax7.axvline(0.5, color="white", linewidth=1.2, linestyle="--", alpha=0.7)
    ax7.set_title("Predicted Probability Distribution (RF)", color="white", fontsize=11, pad=8)
    ax7.set_xlabel("Default Probability", color="#8ba3c7", fontsize=9)
    ax7.set_ylabel("Density", color="#8ba3c7", fontsize=9)
    ax7.tick_params(colors="#8ba3c7", labelsize=8)
    ax7.legend(fontsize=8, facecolor="#162d4a", labelcolor="white",
               edgecolor="#2a4a6a")
    ax7.spines[:].set_color("#2a4a6a")

    # ── 8. Credit score vs Default rate ──────────────────────────────────────
    ax8 = fig.add_subplot(gs[2, 1])
    ax8.set_facecolor("#112240")
    df["score_bin"] = pd.cut(df["credit_score"], bins=10)
    default_rate    = df.groupby("score_bin", observed=True)["default"].mean() * 100
    ax8.bar(range(len(default_rate)), default_rate.values,
            color=["#ff5c5c" if v > 30 else "#ffb347" if v > 15 else "#00ff9d"
                   for v in default_rate.values],
            alpha=0.88, width=0.75)
    ax8.set_xticks(range(len(default_rate)))
    ax8.set_xticklabels(
        [str(b.left.astype(int)) for b in default_rate.index],
        rotation=45, ha="right", fontsize=7.5, color="#8ba3c7"
    )
    ax8.set_title("Default Rate by Credit Score Band", color="white", fontsize=11, pad=8)
    ax8.set_xlabel("Credit Score (lower bound)", color="#8ba3c7", fontsize=9)
    ax8.set_ylabel("Default Rate (%)", color="#8ba3c7", fontsize=9)
    ax8.tick_params(colors="#8ba3c7", labelsize=8)
    ax8.spines[:].set_color("#2a4a6a")
    ax8.yaxis.grid(True, color="#1e3a5f", linewidth=0.5, zorder=0)

    # ── 9. Cross-validation F1 with error bars ───────────────────────────────
    ax9 = fig.add_subplot(gs[2, 2])
    ax9.set_facecolor("#112240")
    model_names = [r["name"] for r in results]
    cv_means    = [r["cv_f1"] for r in results]
    colors_cv   = [PALETTE[n] for n in model_names]
    bars9 = ax9.bar(model_names, cv_means, color=colors_cv, alpha=0.88, width=0.5)
    for bar, v in zip(bars9, cv_means):
        ax9.text(bar.get_x()+bar.get_width()/2, bar.get_height()+0.005,
                 f"{v*100:.2f}%", ha="center", va="bottom",
                 fontsize=10, color="white", fontweight="bold")
    ax9.set_title("5-Fold Cross-Validation F1", color="white", fontsize=11, pad=8)
    ax9.set_ylim(0, 1.1)
    ax9.tick_params(colors="#8ba3c7", labelsize=8)
    ax9.spines[:].set_color("#2a4a6a")
    ax9.yaxis.grid(True, color="#1e3a5f", linewidth=0.5, zorder=0)
    for label in ax9.get_xticklabels():
        label.set_color("#8ba3c7")
        label.set_fontsize(8)

    plt.savefig("credit_scoring_results.png", dpi=150,
                bbox_inches="tight", facecolor="#0a1628")
    print("\n  ✅  Visualization saved → credit_scoring_results.png")
    plt.show()


# ─────────────────────────────────────────────────────────────────────────────
#  STEP 7 — LIVE PREDICTION FUNCTION
# ─────────────────────────────────────────────────────────────────────────────

def predict_applicant(model, scaler_fn, applicant: dict) -> dict:
    """
    Predict default risk for a single new applicant.

    Usage:
        applicant = {
            "credit_score": 680, "annual_income": 800000,
            "monthly_debt": 15000, "loan_amount": 500000,
            ...
        }
        result = predict_applicant(best_model, X_train_scaled, applicant)
    """
    # Build a minimal feature row matching FEATURE_COLS
    cs      = applicant.get("credit_score", 680)
    income  = applicant.get("annual_income", 700000)
    debt    = applicant.get("monthly_debt", 15000)
    loan    = applicant.get("loan_amount", 500000)
    tenure  = applicant.get("loan_tenure_months", 36)
    util    = applicant.get("credit_utilization", 30)
    pay_h   = applicant.get("payment_history_pct", 90)
    dti     = (debt / (income / 12)) * 100
    ca      = applicant.get("credit_age_months", 60)
    inq     = applicant.get("hard_inquiries_12m", 1)
    der     = applicant.get("derogatory_marks", 0)
    bankr   = applicant.get("bankruptcies", 0)
    emp     = applicant.get("employment_enc", 0)  # 0=Business,1=Freelance,...
    iv      = applicant.get("income_volatility_pct", 10)
    emi     = (loan * 0.009) / (1 - (1.009 ** -tenure))
    emi_ir  = (emi / (income / 12)) * 100
    rc      = dti * 0.4 + util * 0.3 + (100 - pay_h) * 0.3
    cb      = min(4, max(0, int((cs - 300) / 110)))

    row = np.array([[
        applicant.get("age", 35),
        np.log1p(income),
        debt,
        cs,
        np.log1p(loan),
        tenure,
        applicant.get("num_open_accounts", 3),
        applicant.get("num_credit_cards", 2),
        inq,
        pay_h,
        util,
        ca * 0.6 + (ca / 4) * 0.4,
        np.log1p(der),
        bankr,
        emp,
        iv,
        dti,
        emi_ir,
        rc,
        cb,
        int(dti > 43),
        int(util > 30),
        int(pay_h < 80),
    ]])

    prob    = model.predict_proba(row)[0][1]
    label   = "DEFAULT" if prob >= 0.5 else "NO DEFAULT"
    risk_tier = (
        "Low"       if prob < 0.20 else
        "Moderate"  if prob < 0.40 else
        "High"      if prob < 0.60 else
        "Very High"
    )
    decision = (
        "✅ APPROVE"  if prob < 0.20 else
        "⚠️  REVIEW"  if prob < 0.40 else
        "🔶 CAUTION"  if prob < 0.60 else
        "❌ DECLINE"
    )
    return {
        "default_probability": round(prob * 100, 2),
        "prediction"         : label,
        "risk_tier"          : risk_tier,
        "decision"           : decision,
    }


# ─────────────────────────────────────────────────────────────────────────────
#  MAIN PIPELINE
# ─────────────────────────────────────────────────────────────────────────────

def main():
    print("\n" + "═"*55)
    print("  CreditIQ — Credit Scoring Model")
    print("  CodeAlpha ML Internship  |  Task 1")
    print("═"*55)

    # ── 1. Data ───────────────────────────────────────────────────────────────
    print("\n[1/6] Generating dataset …")
    df_raw = generate_dataset(n=10_000)
    print(f"      Shape: {df_raw.shape} | Default rate: {df_raw['default'].mean()*100:.1f}%")

    # ── 2. Feature Engineering ────────────────────────────────────────────────
    print("[2/6] Engineering features …")
    df = engineer_features(df_raw)
    print(f"      Total features after engineering: {len(FEATURE_COLS)}")

    # ── 3. Preprocessing ──────────────────────────────────────────────────────
    print("[3/6] Preprocessing & splitting …")
    X_train, X_test, y_train, y_test, _, _ = preprocess(df)

    # ── 4. Train & Evaluate ───────────────────────────────────────────────────
    print("\n[4/6] Training models …")
    models  = get_models()
    results = []
    for name, model in models.items():
        print(f"      → {name} …", end=" ", flush=True)
        r = evaluate_model(name, model, X_train, X_test, y_train, y_test)
        r["y_test"] = y_test               # attach for report printing
        results.append(r)
        print(f"F1={r['f1']*100:.2f}%  AUC={r['roc_auc']:.4f}")

    # ── 5. Reports ────────────────────────────────────────────────────────────
    print("\n[5/6] Evaluation reports …")
    print_report(results)

    # ── 6. Plots ──────────────────────────────────────────────────────────────
    print("\n[6/6] Generating visualizations …")
    plot_all(results, df_raw, FEATURE_COLS)

    # ── Best model ─────────────────────────────────────────────────────────────
    best = max(results, key=lambda r: r["roc_auc"])
    print(f"\n  🏆  Best model: {best['name']}  (AUC-ROC = {best['roc_auc']:.4f})")

    # ── Sample prediction ──────────────────────────────────────────────────────
    print("\n" + "─"*55)
    print("  SAMPLE LIVE PREDICTION")
    print("─"*55)
    sample = {
        "age": 34, "annual_income": 720_000, "monthly_debt": 18_000,
        "credit_score": 640, "loan_amount": 400_000, "loan_tenure_months": 36,
        "num_open_accounts": 4, "num_credit_cards": 2,
        "hard_inquiries_12m": 3, "payment_history_pct": 82,
        "credit_utilization": 42, "credit_age_months": 48,
        "derogatory_marks": 1, "bankruptcies": 0,
        "employment_enc": 1,   # 1 = Freelance
        "income_volatility_pct": 18,
    }
    pred = predict_applicant(best["model"], None, sample)
    print(f"  Applicant profile   : Credit score {sample['credit_score']}, "
          f"DTI {(sample['monthly_debt']/(sample['annual_income']/12))*100:.1f}%")
    print(f"  Default probability : {pred['default_probability']}%")
    print(f"  Risk tier           : {pred['risk_tier']}")
    print(f"  Decision            : {pred['decision']}")
    print("─"*55)
    print("\n  ✅  Pipeline complete.\n")


if __name__ == "__main__":
    main()
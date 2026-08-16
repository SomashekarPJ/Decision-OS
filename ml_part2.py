"""
DecisionOS v2 — Part 2: ML Models & Evaluation
================================================
Model 1 : Churn Classification
         Baseline (Dummy) vs Logistic Regression vs Gradient Boosting (XGBoost-equivalent)
         Metrics  : Accuracy, Precision, Recall, F1, AUC-ROC, Confusion Matrix
         Extras   : Cross-validation, Feature Importance, ROC Curve, PR Curve

Model 2 : Sales Regression
         Baseline (Mean) vs Ridge Regression vs Gradient Boosting Regressor
         Metrics  : RMSE, MAE, R², RMSPE
         Extras   : Residual plot, Prediction vs Actual, Feature Importance

All charts saved to : ml_outputs/
"""

import warnings
warnings.filterwarnings("ignore")

import pandas as pd
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.gridspec as gridspec
import seaborn as sns
from pathlib import Path

from sklearn.ensemble import GradientBoostingClassifier, GradientBoostingRegressor, RandomForestClassifier
from sklearn.linear_model import LogisticRegression, Ridge
from sklearn.dummy import DummyClassifier, DummyRegressor
from sklearn.metrics import (
    accuracy_score, f1_score, roc_auc_score, precision_score,
    recall_score, confusion_matrix, classification_report,
    mean_squared_error, mean_absolute_error, r2_score,
    roc_curve, precision_recall_curve, average_precision_score
)
from sklearn.model_selection import (
    cross_val_score, StratifiedKFold, train_test_split
)
from sklearn.preprocessing import LabelEncoder, StandardScaler
from sklearn.inspection import permutation_importance

# ── Paths ──────────────────────────────────────────────────────────────────
BASE = Path(r"C:\Users\soma2\OneDrive\Desktop\decisionos_v2")
DATA = BASE / "data"
OUT  = BASE / "ml_outputs"
OUT.mkdir(exist_ok=True)

# ── Style ──────────────────────────────────────────────────────────────────
PAL = {
    "primary":   "#4F46E5",
    "secondary": "#06B6D4",
    "danger":    "#EF4444",
    "success":   "#10B981",
    "warn":      "#F59E0B",
    "muted":     "#6B7280",
    "purple":    "#7C3AED",
    "bg":        "#F9FAFB",
    "white":     "#FFFFFF",
}
plt.rcParams.update({
    "figure.facecolor":  PAL["bg"],
    "axes.facecolor":    PAL["white"],
    "axes.edgecolor":    "#E5E7EB",
    "axes.spines.top":   False,
    "axes.spines.right": False,
    "axes.titlesize":    13,
    "axes.titleweight":  "bold",
    "axes.titlepad":     12,
    "axes.labelsize":    11,
    "xtick.labelsize":   9,
    "ytick.labelsize":   9,
    "font.family":       "DejaVu Sans",
    "grid.color":        "#F3F4F6",
    "grid.linewidth":    0.8,
})

def save(fig, name):
    path = OUT / name
    fig.savefig(path, dpi=150, bbox_inches="tight", facecolor=PAL["bg"])
    plt.close(fig)
    print(f"  ✓  {path.name}")

# ══════════════════════════════════════════════════════════════════════════
# SECTION 1 — LOAD & PREPROCESS CHURN DATA
# ══════════════════════════════════════════════════════════════════════════
print("\n" + "="*60)
print("  DecisionOS v2 — Part 2: ML Models & Evaluation")
print("="*60)
print("\n[1/6] Loading & preprocessing Churn data …")

churn = pd.read_excel(DATA / "Telco_customer_churn.xlsx")
churn["Total Charges"] = pd.to_numeric(churn["Total Charges"], errors="coerce")
churn.dropna(subset=["Total Charges"], inplace=True)

# Drop non-modelling columns
drop_cols = ["CustomerID", "Count", "Country", "State", "City",
             "Zip Code", "Lat Long", "Latitude", "Longitude",
             "Churn Label", "Churn Score", "Churn Reason", "CLTV"]
churn.drop(columns=[c for c in drop_cols if c in churn.columns], inplace=True)

# Encode binary Yes/No columns
binary_cols = ["Partner", "Dependents", "Phone Service", "Paperless Billing",
               "Online Security", "Online Backup", "Device Protection",
               "Tech Support", "Streaming TV", "Streaming Movies"]
for col in binary_cols:
    if col in churn.columns:
        churn[col] = churn[col].map({"Yes": 1, "No": 0,
                                      "No internet service": 0,
                                      "No phone service": 0})

# Encode multi-class categoricals
le = LabelEncoder()
cat_cols = ["Gender", "Senior Citizen", "Multiple Lines",
            "Internet Service", "Contract", "Payment Method"]
for col in cat_cols:
    if col in churn.columns:
        churn[col] = le.fit_transform(churn[col].astype(str))

target_col = "Churn Value"
feature_cols = [c for c in churn.columns if c != target_col]
X = churn[feature_cols]
y = churn[target_col]

# Train / Test split — stratified to preserve class ratio
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42, stratify=y
)

# Scale for Logistic Regression
scaler = StandardScaler()
X_train_sc = scaler.fit_transform(X_train)
X_test_sc  = scaler.transform(X_test)

# Class imbalance weight
neg, pos = np.bincount(y_train)
scale_pos = neg / pos
print(f"     Train size  : {len(X_train):,}  |  Test size : {len(X_test):,}")
print(f"     Class ratio : {neg} neg / {pos} pos  (scale_pos_weight = {scale_pos:.2f})")

# ══════════════════════════════════════════════════════════════════════════
# SECTION 2 — TRAIN CHURN MODELS
# ══════════════════════════════════════════════════════════════════════════
print("\n[2/6] Training Churn models …")

# Model A — Dummy Baseline
dummy_clf = DummyClassifier(strategy="most_frequent", random_state=42)
dummy_clf.fit(X_train, y_train)

# Model B — Logistic Regression
lr_clf = LogisticRegression(
    max_iter=1000, random_state=42,
    class_weight="balanced", C=0.1
)
lr_clf.fit(X_train_sc, y_train)

# Model C — Gradient Boosting (XGBoost-equivalent)
gb_clf = GradientBoostingClassifier(
    n_estimators=300,
    learning_rate=0.05,
    max_depth=4,
    subsample=0.8,
    min_samples_leaf=20,
    random_state=42
)
gb_clf.fit(X_train, y_train)
print("     All 3 churn models trained ✓")

# ── Churn Predictions ──────────────────────────────────────────────────
dummy_pred  = dummy_clf.predict(X_test)
lr_pred     = lr_clf.predict(X_test_sc)
gb_pred     = gb_clf.predict(X_test)

dummy_prob  = dummy_clf.predict_proba(X_test)[:, 1]
lr_prob     = lr_clf.predict_proba(X_test_sc)[:, 1]
gb_prob     = gb_clf.predict_proba(X_test)[:, 1]

# ── Cross-Validation on best model ────────────────────────────────────
cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)
cv_f1  = cross_val_score(gb_clf, X, y, cv=cv, scoring="f1")
cv_auc = cross_val_score(gb_clf, X, y, cv=cv, scoring="roc_auc")
print(f"     GB CV F1   : {cv_f1.mean():.4f} ± {cv_f1.std():.4f}")
print(f"     GB CV AUC  : {cv_auc.mean():.4f} ± {cv_auc.std():.4f}")

# ── Metrics dictionary ─────────────────────────────────────────────────
def clf_metrics(y_true, y_pred, y_prob, name):
    return {
        "Model":     name,
        "Accuracy":  round(accuracy_score(y_true, y_pred) * 100, 2),
        "Precision": round(precision_score(y_true, y_pred, zero_division=0) * 100, 2),
        "Recall":    round(recall_score(y_true, y_pred, zero_division=0) * 100, 2),
        "F1":        round(f1_score(y_true, y_pred, zero_division=0) * 100, 2),
        "AUC-ROC":   round(roc_auc_score(y_true, y_prob) * 100, 2),
    }

churn_results = [
    clf_metrics(y_test, dummy_pred, dummy_prob, "Dummy Baseline"),
    clf_metrics(y_test, lr_pred,    lr_prob,    "Logistic Regression"),
    clf_metrics(y_test, gb_pred,    gb_prob,    "Gradient Boosting"),
]
churn_df = pd.DataFrame(churn_results)

print("\n  ── Churn Model Comparison ──")
print(churn_df.to_string(index=False))

# ══════════════════════════════════════════════════════════════════════════
# SECTION 3 — LOAD & PREPROCESS SALES DATA
# ══════════════════════════════════════════════════════════════════════════
print("\n[3/6] Loading & preprocessing Sales data …")

train_raw = pd.read_csv(DATA / "train.csv", low_memory=False, parse_dates=["Date"])
store     = pd.read_csv(DATA / "store.csv")
sales     = train_raw.merge(store, on="Store", how="left")
sales     = sales[sales["Open"] == 1].copy()
sales["CompetitionDistance"].fillna(sales["CompetitionDistance"].median(), inplace=True)

# Feature engineering
sales["Year"]       = sales["Date"].dt.year
sales["Month"]      = sales["Date"].dt.month
sales["Week"]       = sales["Date"].dt.isocalendar().week.astype(int)
sales["DayOfMonth"] = sales["Date"].dt.day

# Encode categoricals
for col in ["StoreType", "Assortment", "StateHoliday", "PromoInterval"]:
    if col in sales.columns:
        sales[col] = le.fit_transform(sales[col].astype(str))

# Fill remaining NaN
sales.fillna(0, inplace=True)

sales_features = ["Store", "DayOfWeek", "Promo", "StateHoliday", "SchoolHoliday",
                  "StoreType", "Assortment", "CompetitionDistance", "Promo2",
                  "Year", "Month", "Week", "DayOfMonth"]
sales_features = [f for f in sales_features if f in sales.columns]

Xs = sales[sales_features]
ys = sales["Sales"]

# TIME-AWARE split: train on 2013-2014, test on 2015
train_mask = sales["Year"].isin([2013, 2014])
test_mask  = sales["Year"] == 2015

Xs_train, Xs_test = Xs[train_mask], Xs[test_mask]
ys_train, ys_test = ys[train_mask], ys[test_mask]
print(f"     Train rows : {len(Xs_train):,}  |  Test rows : {len(Xs_test):,}")

scaler_s = StandardScaler()
Xs_train_sc = scaler_s.fit_transform(Xs_train)
Xs_test_sc  = scaler_s.transform(Xs_test)

# ══════════════════════════════════════════════════════════════════════════
# SECTION 4 — TRAIN SALES MODELS
# ══════════════════════════════════════════════════════════════════════════
print("\n[4/6] Training Sales models …")

dummy_reg = DummyRegressor(strategy="mean")
dummy_reg.fit(Xs_train, ys_train)

ridge_reg = Ridge(alpha=1.0)
ridge_reg.fit(Xs_train_sc, ys_train)

gb_reg = GradientBoostingRegressor(
    n_estimators=300,
    learning_rate=0.05,
    max_depth=5,
    subsample=0.8,
    min_samples_leaf=50,
    random_state=42
)
gb_reg.fit(Xs_train, ys_train)
print("     All 3 sales models trained ✓")

# ── Sales Predictions ──────────────────────────────────────────────────
dummy_reg_pred = dummy_reg.predict(Xs_test)
ridge_pred     = ridge_reg.predict(Xs_test_sc)
gb_reg_pred    = gb_reg.predict(Xs_test)

def reg_metrics(y_true, y_pred, name):
    rmse  = np.sqrt(mean_squared_error(y_true, y_pred))
    mae   = mean_absolute_error(y_true, y_pred)
    r2    = r2_score(y_true, y_pred)
    # RMSPE — Root Mean Squared Percentage Error (Rossmann competition metric)
    mask  = y_true > 0
    rmspe = np.sqrt(np.mean(((y_true[mask] - y_pred[mask]) / y_true[mask]) ** 2)) * 100
    return {"Model": name,
            "RMSE":  round(rmse, 2),
            "MAE":   round(mae, 2),
            "R²":    round(r2, 4),
            "RMSPE (%)": round(rmspe, 2)}

sales_results = [
    reg_metrics(ys_test, dummy_reg_pred, "Dummy Baseline (Mean)"),
    reg_metrics(ys_test, ridge_pred,     "Ridge Regression"),
    reg_metrics(ys_test, gb_reg_pred,    "Gradient Boosting"),
]
sales_df = pd.DataFrame(sales_results)

print("\n  ── Sales Model Comparison ──")
print(sales_df.to_string(index=False))

# ══════════════════════════════════════════════════════════════════════════
# SECTION 5 — CHARTS
# ══════════════════════════════════════════════════════════════════════════
print("\n[5/6] Generating evaluation charts …")

# ── CHART 1: Model Comparison Bar Chart (Churn) ───────────────────────
metrics_to_plot = ["Accuracy", "Precision", "Recall", "F1", "AUC-ROC"]
fig, axes = plt.subplots(1, 5, figsize=(18, 5), facecolor=PAL["bg"])
fig.suptitle("Churn Model Comparison — All Metrics", fontsize=14, fontweight="bold")

colors = [PAL["muted"], PAL["secondary"], PAL["primary"]]
for ax, metric in zip(axes, metrics_to_plot):
    vals = churn_df[metric].values
    bars = ax.bar(["Dummy", "Logistic\nReg", "Gradient\nBoosting"],
                  vals, color=colors, edgecolor="white", linewidth=1.5, width=0.5)
    ax.set_title(metric)
    ax.set_ylabel("Score (%)")
    ax.set_ylim(0, 110)
    ax.yaxis.grid(True); ax.set_axisbelow(True)
    for bar, val in zip(bars, vals):
        ax.text(bar.get_x() + bar.get_width()/2, bar.get_height() + 1,
                f"{val:.1f}%", ha="center", fontsize=9, fontweight="bold")

plt.tight_layout()
save(fig, "01_churn_model_comparison.png")

# ── CHART 2: Confusion Matrix (best churn model) ──────────────────────
fig, axes = plt.subplots(1, 3, figsize=(15, 4), facecolor=PAL["bg"])
fig.suptitle("Churn — Confusion Matrices (All Models)", fontsize=14, fontweight="bold")

for ax, (preds, name) in zip(axes, [
    (dummy_pred, "Dummy Baseline"),
    (lr_pred,    "Logistic Regression"),
    (gb_pred,    "Gradient Boosting"),
]):
    cm = confusion_matrix(y_test, preds)
    sns.heatmap(cm, annot=True, fmt="d", ax=ax,
                cmap="Blues", linewidths=0.5, linecolor="#E5E7EB",
                annot_kws={"size": 14, "weight": "bold"},
                xticklabels=["Pred: Stay", "Pred: Churn"],
                yticklabels=["Act: Stay", "Act: Churn"],
                cbar=False)
    ax.set_title(name)
    # Annotations
    tn, fp, fn, tp = cm.ravel()
    ax.set_xlabel(f"TP={tp}  TN={tn}  FP={fp}  FN={fn}", fontsize=9)

plt.tight_layout()
save(fig, "02_churn_confusion_matrices.png")

# ── CHART 3: ROC Curve ────────────────────────────────────────────────
fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(13, 5), facecolor=PAL["bg"])
fig.suptitle("Churn — ROC Curve & Precision-Recall Curve", fontsize=14, fontweight="bold")

for prob, name, color in [
    (dummy_prob, "Dummy Baseline",       PAL["muted"]),
    (lr_prob,    "Logistic Regression",  PAL["secondary"]),
    (gb_prob,    "Gradient Boosting",    PAL["primary"]),
]:
    fpr, tpr, _ = roc_curve(y_test, prob)
    auc = roc_auc_score(y_test, prob)
    ax1.plot(fpr, tpr, color=color, linewidth=2, label=f"{name} (AUC={auc:.3f})")

ax1.plot([0,1],[0,1], "k--", linewidth=1, alpha=0.5, label="Random (AUC=0.500)")
ax1.fill_between(*roc_curve(y_test, gb_prob)[:2],
                 alpha=0.08, color=PAL["primary"])
ax1.set_xlabel("False Positive Rate"); ax1.set_ylabel("True Positive Rate")
ax1.set_title("ROC Curve"); ax1.legend(fontsize=9)
ax1.yaxis.grid(True); ax1.set_axisbelow(True)

for prob, name, color in [
    (dummy_prob, "Dummy",               PAL["muted"]),
    (lr_prob,    "Logistic Regression", PAL["secondary"]),
    (gb_prob,    "Gradient Boosting",   PAL["primary"]),
]:
    prec, rec, _ = precision_recall_curve(y_test, prob)
    ap = average_precision_score(y_test, prob)
    ax2.plot(rec, prec, color=color, linewidth=2, label=f"{name} (AP={ap:.3f})")

ax2.set_xlabel("Recall"); ax2.set_ylabel("Precision")
ax2.set_title("Precision-Recall Curve"); ax2.legend(fontsize=9)
ax2.yaxis.grid(True); ax2.set_axisbelow(True)

plt.tight_layout()
save(fig, "03_churn_roc_pr_curves.png")

# ── CHART 4: Feature Importance (Churn) ──────────────────────────────
fi_clf = pd.Series(gb_clf.feature_importances_, index=feature_cols).sort_values(ascending=True)
top15  = fi_clf.tail(15)

fig, ax = plt.subplots(figsize=(10, 7), facecolor=PAL["bg"])
fig.suptitle("Churn — Feature Importance (Gradient Boosting)", fontsize=14, fontweight="bold")
colors_fi = [PAL["primary"] if v > top15.mean() else PAL["secondary"] for v in top15.values]
ax.barh(top15.index, top15.values, color=colors_fi, edgecolor="white", linewidth=1)
ax.set_xlabel("Feature Importance Score")
ax.xaxis.grid(True); ax.set_axisbelow(True)
for i, (val, name) in enumerate(zip(top15.values, top15.index)):
    ax.text(val + 0.001, i, f"{val:.4f}", va="center", fontsize=9)
plt.tight_layout()
save(fig, "04_churn_feature_importance.png")

# ── CHART 5: Cross-Validation Results ────────────────────────────────
fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12, 4), facecolor=PAL["bg"])
fig.suptitle("Churn — 5-Fold Cross-Validation Results (Gradient Boosting)",
             fontsize=14, fontweight="bold")

for ax, scores, metric, color in [
    (ax1, cv_f1,  "F1 Score",  PAL["primary"]),
    (ax2, cv_auc, "AUC-ROC",   PAL["secondary"]),
]:
    ax.bar(range(1, 6), scores, color=color, edgecolor="white", linewidth=1.5, alpha=0.85)
    ax.axhline(scores.mean(), color=PAL["danger"], linestyle="--", linewidth=2,
               label=f"Mean = {scores.mean():.4f}")
    ax.fill_between(range(1, 6),
                    scores.mean()-scores.std(), scores.mean()+scores.std(),
                    alpha=0.15, color=PAL["danger"])
    ax.set_title(f"CV {metric}")
    ax.set_xlabel("Fold"); ax.set_ylabel(metric)
    ax.set_xticks(range(1, 6))
    ax.set_ylim(scores.min() - 0.05, scores.max() + 0.05)
    ax.legend(fontsize=10)
    ax.yaxis.grid(True); ax.set_axisbelow(True)
    for i, v in enumerate(scores):
        ax.text(i+1, v+0.002, f"{v:.4f}", ha="center", fontsize=9, fontweight="bold")

plt.tight_layout()
save(fig, "05_churn_cross_validation.png")

# ── CHART 6: Sales Model Comparison ──────────────────────────────────
fig, axes = plt.subplots(1, 4, figsize=(17, 5), facecolor=PAL["bg"])
fig.suptitle("Sales Model Comparison — All Metrics", fontsize=14, fontweight="bold")

for ax, metric, lower_better in zip(axes,
    ["RMSE", "MAE", "R²", "RMSPE (%)"],
    [True, True, False, True]
):
    vals = sales_df[metric].values
    bar_colors = []
    if lower_better:
        best_idx = np.argmin(vals)
    else:
        best_idx = np.argmax(vals)
    for i in range(len(vals)):
        bar_colors.append(PAL["primary"] if i == best_idx else PAL["muted"])
    bars = ax.bar(["Dummy", "Ridge", "Gradient\nBoosting"],
                  vals, color=bar_colors, edgecolor="white", linewidth=1.5, width=0.5)
    ax.set_title(metric)
    ax.yaxis.grid(True); ax.set_axisbelow(True)
    for bar, val in zip(bars, vals):
        ax.text(bar.get_x() + bar.get_width()/2, bar.get_height() * 1.02,
                f"{val:,.2f}", ha="center", fontsize=9, fontweight="bold")
    ax.set_ylim(0, max(vals) * 1.2)

plt.tight_layout()
save(fig, "06_sales_model_comparison.png")

# ── CHART 7: Residual Plot (Sales GB) ────────────────────────────────
residuals = ys_test.values - gb_reg_pred
pct_error = (residuals / ys_test.values) * 100

fig, axes = plt.subplots(1, 3, figsize=(16, 5), facecolor=PAL["bg"])
fig.suptitle("Sales Regression — Residual Analysis (Gradient Boosting)",
             fontsize=14, fontweight="bold")

# Residuals vs predicted
axes[0].scatter(gb_reg_pred, residuals, alpha=0.2, s=8, color=PAL["primary"])
axes[0].axhline(0, color=PAL["danger"], linewidth=1.5, linestyle="--")
axes[0].set_xlabel("Predicted Sales (€)"); axes[0].set_ylabel("Residual (€)")
axes[0].set_title("Residuals vs Predicted")
axes[0].yaxis.grid(True); axes[0].set_axisbelow(True)

# Residual distribution
axes[1].hist(residuals, bins=80, color=PAL["primary"], alpha=0.8,
             edgecolor="white", linewidth=0.3)
axes[1].axvline(0, color=PAL["danger"], linewidth=2, linestyle="--", label="Zero error")
axes[1].axvline(residuals.mean(), color=PAL["warn"], linewidth=1.5,
                linestyle="--", label=f"Mean residual: €{residuals.mean():,.0f}")
axes[1].set_title("Residual Distribution")
axes[1].set_xlabel("Residual (€)"); axes[1].set_ylabel("Count")
axes[1].legend(fontsize=9); axes[1].yaxis.grid(True); axes[1].set_axisbelow(True)

# Predicted vs actual (sample 3000)
idx = np.random.choice(len(ys_test), size=min(3000, len(ys_test)), replace=False)
axes[2].scatter(ys_test.values[idx], gb_reg_pred[idx],
                alpha=0.25, s=8, color=PAL["secondary"])
max_val = max(ys_test.max(), gb_reg_pred.max())
axes[2].plot([0, max_val], [0, max_val], color=PAL["danger"],
             linewidth=2, linestyle="--", label="Perfect prediction")
axes[2].set_xlabel("Actual Sales (€)"); axes[2].set_ylabel("Predicted Sales (€)")
axes[2].set_title("Predicted vs Actual (sample n=3,000)")
axes[2].legend(fontsize=9); axes[2].yaxis.grid(True); axes[2].set_axisbelow(True)

plt.tight_layout()
save(fig, "07_sales_residual_analysis.png")

# ── CHART 8: Feature Importance (Sales) ──────────────────────────────
fi_reg = pd.Series(gb_reg.feature_importances_, index=sales_features).sort_values(ascending=True)

fig, ax = plt.subplots(figsize=(10, 6), facecolor=PAL["bg"])
fig.suptitle("Sales — Feature Importance (Gradient Boosting)", fontsize=14, fontweight="bold")
colors_fi2 = [PAL["success"] if v > fi_reg.mean() else PAL["secondary"] for v in fi_reg.values]
ax.barh(fi_reg.index, fi_reg.values, color=colors_fi2, edgecolor="white", linewidth=1)
ax.set_xlabel("Feature Importance Score")
ax.xaxis.grid(True); ax.set_axisbelow(True)
for i, val in enumerate(fi_reg.values):
    ax.text(val + 0.001, i, f"{val:.4f}", va="center", fontsize=9)
plt.tight_layout()
save(fig, "08_sales_feature_importance.png")

# ── CHART 9: Sales Prediction — Monthly Trend ────────────────────────
sales_test_df = sales[test_mask].copy()
sales_test_df["Predicted"] = gb_reg_pred
monthly = sales_test_df.groupby("Month").agg(
    Actual=("Sales", "mean"),
    Predicted=("Predicted", "mean")
).reset_index()

fig, ax = plt.subplots(figsize=(11, 5), facecolor=PAL["bg"])
fig.suptitle("Sales — Actual vs Predicted by Month (2015 Test Set)",
             fontsize=14, fontweight="bold")
month_labels = ["Jan","Feb","Mar","Apr","May","Jun","Jul"]
x = np.arange(len(monthly))
w = 0.35
ax.bar(x - w/2, monthly["Actual"],    w, color=PAL["primary"], alpha=0.85,
       label="Actual", edgecolor="white")
ax.bar(x + w/2, monthly["Predicted"], w, color=PAL["success"], alpha=0.85,
       label="Predicted", edgecolor="white")
ax.set_xticks(x)
ax.set_xticklabels(month_labels[:len(monthly)])
ax.set_ylabel("Avg Daily Sales (€)")
ax.legend(fontsize=10); ax.yaxis.grid(True); ax.set_axisbelow(True)
plt.tight_layout()
save(fig, "09_sales_monthly_actual_vs_predicted.png")

# ── CHART 10: Full Summary Dashboard ─────────────────────────────────
fig = plt.figure(figsize=(16, 10), facecolor=PAL["bg"])
fig.suptitle("DecisionOS v2 — Part 2: Complete Model Evaluation Summary",
             fontsize=15, fontweight="bold", y=1.01)
gs = gridspec.GridSpec(2, 3, figure=fig, wspace=0.4, hspace=0.5)

# Churn metrics table
ax0 = fig.add_subplot(gs[0, :2])
ax0.axis("off")
tbl_data = churn_df[["Model","Accuracy","Precision","Recall","F1","AUC-ROC"]].values
cols = ["Model","Accuracy %","Precision %","Recall %","F1 %","AUC-ROC %"]
tbl = ax0.table(cellText=tbl_data, colLabels=cols, loc="center", cellLoc="center")
tbl.auto_set_font_size(False); tbl.set_fontsize(10); tbl.scale(1, 1.8)
for (r, c), cell in tbl.get_celld().items():
    if r == 0:
        cell.set_facecolor(PAL["primary"]); cell.set_text_props(color="white", fontweight="bold")
    elif r == 3:
        cell.set_facecolor("#EEF2FF")
    cell.set_edgecolor("#E5E7EB")
ax0.set_title("Churn Classification — Model Comparison", fontsize=12, fontweight="bold", pad=12)

# AUC-ROC bar
ax1 = fig.add_subplot(gs[0, 2])
aucs = churn_df["AUC-ROC"].values
ax1.barh(churn_df["Model"].values, aucs,
         color=[PAL["muted"], PAL["secondary"], PAL["primary"]],
         edgecolor="white", linewidth=1)
ax1.set_title("AUC-ROC by Model"); ax1.set_xlabel("AUC-ROC (%)")
ax1.xaxis.grid(True); ax1.set_axisbelow(True)
for i, v in enumerate(aucs):
    ax1.text(v+0.3, i, f"{v:.1f}%", va="center", fontsize=10, fontweight="bold")

# Sales metrics table
ax2 = fig.add_subplot(gs[1, :2])
ax2.axis("off")
tbl2_data = sales_df.values
cols2 = ["Model", "RMSE (€)", "MAE (€)", "R²", "RMSPE (%)"]
tbl2 = ax2.table(cellText=tbl2_data, colLabels=cols2, loc="center", cellLoc="center")
tbl2.auto_set_font_size(False); tbl2.set_fontsize(10); tbl2.scale(1, 1.8)
for (r, c), cell in tbl2.get_celld().items():
    if r == 0:
        cell.set_facecolor(PAL["success"]); cell.set_text_props(color="white", fontweight="bold")
    elif r == 3:
        cell.set_facecolor("#ECFDF5")
    cell.set_edgecolor("#E5E7EB")
ax2.set_title("Sales Regression — Model Comparison", fontsize=12, fontweight="bold", pad=12)

# R² bar
ax3 = fig.add_subplot(gs[1, 2])
r2s = sales_df["R²"].values
ax3.barh(sales_df["Model"].values, r2s,
         color=[PAL["muted"], PAL["secondary"], PAL["success"]],
         edgecolor="white", linewidth=1)
ax3.set_title("R² Score by Model"); ax3.set_xlabel("R²")
ax3.xaxis.grid(True); ax3.set_axisbelow(True)
for i, v in enumerate(r2s):
    ax3.text(v+0.003, i, f"{v:.4f}", va="center", fontsize=10, fontweight="bold")

plt.tight_layout()
save(fig, "10_full_evaluation_summary.png")

# ══════════════════════════════════════════════════════════════════════════
# SECTION 6 — FINAL PRINT SUMMARY
# ══════════════════════════════════════════════════════════════════════════
print("\n[6/6] Final summary …")
print("\n" + "="*60)
print("  PART 2 — FINAL EVALUATION RESULTS")
print("="*60)

print("\n── CHURN CLASSIFICATION (Best: Gradient Boosting) ─────────")
gb_row = churn_df[churn_df["Model"] == "Gradient Boosting"].iloc[0]
print(f"  Accuracy  : {gb_row['Accuracy']}%")
print(f"  Precision : {gb_row['Precision']}%")
print(f"  Recall    : {gb_row['Recall']}%")
print(f"  F1 Score  : {gb_row['F1']}%")
print(f"  AUC-ROC   : {gb_row['AUC-ROC']}%")
print(f"  CV F1     : {cv_f1.mean()*100:.2f}% ± {cv_f1.std()*100:.2f}% (5-fold)")
print(f"  CV AUC    : {cv_auc.mean()*100:.2f}% ± {cv_auc.std()*100:.2f}% (5-fold)")
print(f"  vs Dummy  : +{gb_row['F1'] - churn_df.iloc[0]['F1']:.1f}% F1 improvement")

cm_gb = confusion_matrix(y_test, gb_pred)
tn, fp, fn, tp = cm_gb.ravel()
print(f"  Confusion : TP={tp}  TN={tn}  FP={fp}  FN={fn}")

print("\n── SALES REGRESSION (Best: Gradient Boosting) ──────────────")
gb_reg_row = sales_df[sales_df["Model"] == "Gradient Boosting"].iloc[0]
print(f"  RMSE      : €{gb_reg_row['RMSE']:,.2f}")
print(f"  MAE       : €{gb_reg_row['MAE']:,.2f}")
print(f"  R²        : {gb_reg_row['R²']} ({gb_reg_row['R²']*100:.1f}% variance explained)")
print(f"  RMSPE     : {gb_reg_row['RMSPE (%)']:.2f}%")
print(f"  vs Dummy  : R² improvement from {sales_df.iloc[0]['R²']} → {gb_reg_row['R²']}")

top_clf_feat = fi_clf.tail(3).index.tolist()[::-1]
top_reg_feat = fi_reg.tail(3).index.tolist()[::-1]
print(f"\n── TOP FEATURES ─────────────────────────────────────────────")
print(f"  Churn Top 3: {', '.join(top_clf_feat)}")
print(f"  Sales Top 3: {', '.join(top_reg_feat)}")

print(f"\n  ✓  All 10 charts saved to: {OUT}")
print("="*60 + "\n")

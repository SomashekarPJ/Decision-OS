"""
DecisionOS v2 — Part 1: Exploratory Data Analysis
===================================================
Dataset 1 : IBM Telco Customer Churn  (7043 rows × 33 cols)
Dataset 2 : Rossmann Store Sales      (1,017,209 rows × 9 cols)

Outputs   : /eda_outputs/*.png  (10 publication-quality charts)
            Console summary printed at end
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

# ── Paths ──────────────────────────────────────────────────────────────────────
BASE   = Path(r"C:\Users\soma2\OneDrive\Desktop\decisionos_v2")
DATA   = BASE / "data"
OUT    = BASE / "eda_outputs"
OUT.mkdir(exist_ok=True)

# ── Style ──────────────────────────────────────────────────────────────────────
PALETTE = {
    "primary":   "#4F46E5",   # indigo
    "secondary": "#06B6D4",   # cyan
    "danger":    "#EF4444",   # red
    "success":   "#10B981",   # green
    "warn":      "#F59E0B",   # amber
    "muted":     "#6B7280",   # gray
    "bg":        "#F9FAFB",
    "white":     "#FFFFFF",
}
CHURN_PALETTE = [PALETTE["success"], PALETTE["danger"]]

plt.rcParams.update({
    "figure.facecolor":  PALETTE["bg"],
    "axes.facecolor":    PALETTE["white"],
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
    fig.savefig(path, dpi=150, bbox_inches="tight", facecolor=PALETTE["bg"])
    plt.close(fig)
    print(f"  ✓  saved → {path.name}")


# ══════════════════════════════════════════════════════════════════════════════
# 1.  LOAD & CLEAN — CHURN
# ══════════════════════════════════════════════════════════════════════════════
print("\n" + "="*60)
print("  DecisionOS v2 — Part 1: EDA")
print("="*60)

print("\n[1/5] Loading & cleaning Churn dataset …")

churn = pd.read_excel(DATA / "Telco_customer_churn.xlsx")

# --- cleaning decisions (documented for interview answers) ---
# 1. TotalCharges is object → coerce to numeric; blanks become NaN
churn["Total Charges"] = pd.to_numeric(churn["Total Charges"], errors="coerce")

# 2. Drop rows where TotalCharges is NaN (only 11 rows = 0.15%)
missing_tc = churn["Total Charges"].isna().sum()
churn.dropna(subset=["Total Charges"], inplace=True)

# 3. Drop columns not useful for modelling
drop_cols = ["Count", "Country", "State", "Lat Long", "Churn Score",
             "Churn Reason", "Zip Code"]
churn.drop(columns=drop_cols, inplace=True)

# 4. Binary target: 1 = Churned, 0 = Stayed
churn["ChurnBinary"] = (churn["Churn Label"] == "Yes").astype(int)

print(f"     Shape after cleaning : {churn.shape}")
print(f"     Dropped NaN rows     : {missing_tc}")
print(f"     Churn rate           : {churn['ChurnBinary'].mean()*100:.1f}%")

# ══════════════════════════════════════════════════════════════════════════════
# 2.  LOAD & CLEAN — SALES
# ══════════════════════════════════════════════════════════════════════════════
print("\n[2/5] Loading & cleaning Sales dataset …")

train = pd.read_csv(DATA / "train.csv", low_memory=False, parse_dates=["Date"])
store = pd.read_csv(DATA / "store.csv")
sales = train.merge(store, on="Store", how="left")

# Remove rows where store was closed (Sales=0 on closed days adds noise)
sales = sales[sales["Open"] == 1].copy()

# Fill missing CompetitionDistance with median (only 3 rows)
sales["CompetitionDistance"].fillna(sales["CompetitionDistance"].median(), inplace=True)

# Feature engineering
sales["Year"]  = sales["Date"].dt.year
sales["Month"] = sales["Date"].dt.month
sales["Week"]  = sales["Date"].dt.isocalendar().week.astype(int)

print(f"     Shape after cleaning : {sales.shape}")
print(f"     Date range           : {sales['Date'].min().date()} → {sales['Date'].max().date()}")
print(f"     Stores               : {sales['Store'].nunique()}")
print(f"     Avg daily sales      : €{sales['Sales'].mean():,.0f}")


# ══════════════════════════════════════════════════════════════════════════════
# CHART 1 — Dataset Overview (2-panel summary card)
# ══════════════════════════════════════════════════════════════════════════════
print("\n[3/5] Generating charts …")

fig = plt.figure(figsize=(14, 5), facecolor=PALETTE["bg"])
fig.suptitle("DecisionOS v2 — Dataset Overview", fontsize=15, fontweight="bold", y=1.02)
gs = gridspec.GridSpec(1, 2, figure=fig, wspace=0.35)

# --- Churn class balance ---
ax1 = fig.add_subplot(gs[0])
counts = churn["Churn Label"].value_counts()
bars = ax1.bar(counts.index, counts.values, color=CHURN_PALETTE,
               width=0.5, edgecolor="white", linewidth=1.5)
ax1.set_title("Churn Dataset — Class Balance\n(IBM Telco, n = 7,032)")
ax1.set_ylabel("Customer Count")
ax1.yaxis.grid(True); ax1.set_axisbelow(True)
for bar, val in zip(bars, counts.values):
    pct = val / counts.sum() * 100
    ax1.text(bar.get_x() + bar.get_width()/2, bar.get_height() + 60,
             f"{val:,}\n({pct:.1f}%)", ha="center", va="bottom",
             fontsize=10, fontweight="bold")
ax1.set_ylim(0, counts.max() * 1.2)
ax1.tick_params(axis="x", labelsize=11)

# --- Sales monthly trend ---
ax2 = fig.add_subplot(gs[1])
monthly = sales.groupby(["Year","Month"])["Sales"].mean().reset_index()
monthly["Period"] = pd.to_datetime(monthly.assign(Day=1)[["Year","Month","Day"]])
monthly.sort_values("Period", inplace=True)
ax2.plot(monthly["Period"], monthly["Sales"], color=PALETTE["primary"],
         linewidth=2, marker="o", markersize=3)
ax2.fill_between(monthly["Period"], monthly["Sales"],
                 alpha=0.12, color=PALETTE["primary"])
ax2.set_title("Sales Dataset — Avg Daily Sales Over Time\n(Rossmann, 1,115 stores)")
ax2.set_ylabel("Avg Daily Sales (€)")
ax2.yaxis.grid(True); ax2.set_axisbelow(True)
ax2.tick_params(axis="x", rotation=30)

save(fig, "01_dataset_overview.png")

# ══════════════════════════════════════════════════════════════════════════════
# CHART 2 — Churn: Numerical Feature Distributions
# ══════════════════════════════════════════════════════════════════════════════
num_cols = ["Tenure Months", "Monthly Charges", "Total Charges", "CLTV"]

fig, axes = plt.subplots(2, 2, figsize=(14, 9), facecolor=PALETTE["bg"])
fig.suptitle("Churn Dataset — Numerical Feature Distributions by Churn Status",
             fontsize=14, fontweight="bold")

for ax, col in zip(axes.flatten(), num_cols):
    for label, color in zip(["No", "Yes"], CHURN_PALETTE):
        subset = churn[churn["Churn Label"] == label][col].dropna()
        ax.hist(subset, bins=40, alpha=0.65, color=color,
                label=f"Churn={label}", edgecolor="white", linewidth=0.3,
                density=True)
    ax.set_title(col)
    ax.set_ylabel("Density")
    ax.yaxis.grid(True); ax.set_axisbelow(True)
    ax.legend(fontsize=9)

    # annotation: mean lines
    for label, color in zip(["No", "Yes"], CHURN_PALETTE):
        m = churn[churn["Churn Label"] == label][col].mean()
        ax.axvline(m, color=color, linestyle="--", linewidth=1.2, alpha=0.8)

plt.tight_layout()
save(fig, "02_churn_numerical_distributions.png")

# ══════════════════════════════════════════════════════════════════════════════
# CHART 3 — Churn: Top Categorical Feature Churn Rates
# ══════════════════════════════════════════════════════════════════════════════
cat_features = {
    "Contract":         "Contract Type",
    "Internet Service": "Internet Service",
    "Payment Method":   "Payment Method",
    "Tech Support":     "Tech Support",
}

fig, axes = plt.subplots(2, 2, figsize=(14, 9), facecolor=PALETTE["bg"])
fig.suptitle("Churn Dataset — Churn Rate by Key Categorical Features",
             fontsize=14, fontweight="bold")

for ax, (col, title) in zip(axes.flatten(), cat_features.items()):
    rates = (churn.groupby(col)["ChurnBinary"].mean() * 100).sort_values(ascending=True)
    colors = [PALETTE["danger"] if r > 30 else
              PALETTE["warn"] if r > 15 else
              PALETTE["success"] for r in rates.values]
    bars = ax.barh(rates.index, rates.values, color=colors,
                   edgecolor="white", linewidth=1)
    ax.set_title(title)
    ax.set_xlabel("Churn Rate (%)")
    ax.xaxis.grid(True); ax.set_axisbelow(True)
    ax.axvline(churn["ChurnBinary"].mean()*100, color=PALETTE["muted"],
               linestyle="--", linewidth=1.2, label="Overall avg")
    ax.legend(fontsize=8)
    for bar, val in zip(bars, rates.values):
        ax.text(val + 0.5, bar.get_y() + bar.get_height()/2,
                f"{val:.1f}%", va="center", fontsize=9, fontweight="bold")
    ax.set_xlim(0, rates.max() * 1.25)

plt.tight_layout()
save(fig, "03_churn_categorical_rates.png")

# ══════════════════════════════════════════════════════════════════════════════
# CHART 4 — Churn: Correlation Heatmap (numerical features)
# ══════════════════════════════════════════════════════════════════════════════
corr_cols = ["Tenure Months", "Monthly Charges", "Total Charges",
             "CLTV", "ChurnBinary"]
corr = churn[corr_cols].corr()

fig, ax = plt.subplots(figsize=(8, 6), facecolor=PALETTE["bg"])
fig.suptitle("Churn Dataset — Correlation Matrix", fontsize=14, fontweight="bold")

mask = np.triu(np.ones_like(corr, dtype=bool), k=1)
cmap = sns.diverging_palette(220, 10, as_cmap=True)
sns.heatmap(corr, mask=mask, annot=True, fmt=".2f", cmap=cmap,
            center=0, vmin=-1, vmax=1, ax=ax,
            linewidths=0.5, linecolor="#E5E7EB",
            annot_kws={"size": 10, "weight": "bold"},
            cbar_kws={"shrink": 0.8})
ax.set_xticklabels(ax.get_xticklabels(), rotation=30, ha="right", fontsize=9)
ax.set_yticklabels(ax.get_yticklabels(), rotation=0, fontsize=9)
plt.tight_layout()
save(fig, "04_churn_correlation_heatmap.png")

# ══════════════════════════════════════════════════════════════════════════════
# CHART 5 — Churn: Tenure vs Monthly Charges (scatter coloured by churn)
# ══════════════════════════════════════════════════════════════════════════════
fig, ax = plt.subplots(figsize=(10, 6), facecolor=PALETTE["bg"])
fig.suptitle("Churn Dataset — Tenure vs Monthly Charges (coloured by Churn)",
             fontsize=14, fontweight="bold")

for label, color, marker in zip(["No","Yes"], CHURN_PALETTE, ["o","^"]):
    sub = churn[churn["Churn Label"] == label]
    ax.scatter(sub["Tenure Months"], sub["Monthly Charges"],
               c=color, label=f"Churn = {label}", alpha=0.35,
               s=18, edgecolors="none", marker=marker)
ax.set_xlabel("Tenure (Months)")
ax.set_ylabel("Monthly Charges (USD)")
ax.legend(fontsize=10, markerscale=2)
ax.yaxis.grid(True); ax.xaxis.grid(True); ax.set_axisbelow(True)
# annotation box
ax.annotate("High churn zone:\nshort tenure + high charges",
            xy=(6, 95), xytext=(22, 108),
            fontsize=9, color=PALETTE["danger"], fontweight="bold",
            arrowprops=dict(arrowstyle="->", color=PALETTE["danger"]))
plt.tight_layout()
save(fig, "05_churn_tenure_vs_charges.png")

# ══════════════════════════════════════════════════════════════════════════════
# CHART 6 — Churn: Churn Rate by Tenure Band (box + bar combo)
# ══════════════════════════════════════════════════════════════════════════════
churn["TenureBand"] = pd.cut(churn["Tenure Months"],
                             bins=[0,12,24,36,48,60,72],
                             labels=["0-12m","12-24m","24-36m","36-48m","48-60m","60-72m"])

fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(14, 5), facecolor=PALETTE["bg"])
fig.suptitle("Churn Dataset — Churn Rate & Monthly Charges by Tenure Band",
             fontsize=14, fontweight="bold")

# Churn rate per band
band_rate = churn.groupby("TenureBand", observed=True)["ChurnBinary"].mean() * 100
colors_band = [PALETTE["danger"] if r > 30 else PALETTE["warn"] if r > 15 else PALETTE["success"]
               for r in band_rate]
bars = ax1.bar(band_rate.index, band_rate.values, color=colors_band,
               edgecolor="white", linewidth=1.5)
ax1.set_title("Churn Rate by Tenure Band")
ax1.set_ylabel("Churn Rate (%)")
ax1.set_xlabel("Tenure Band")
ax1.yaxis.grid(True); ax1.set_axisbelow(True)
for bar, val in zip(bars, band_rate.values):
    ax1.text(bar.get_x() + bar.get_width()/2, bar.get_height() + 0.5,
             f"{val:.1f}%", ha="center", fontsize=9, fontweight="bold")

# Monthly charges boxplot per band
data_by_band = [churn[churn["TenureBand"] == b]["Monthly Charges"].dropna()
                for b in band_rate.index]
bp = ax2.boxplot(data_by_band, labels=band_rate.index, patch_artist=True,
                 medianprops={"color": PALETTE["primary"], "linewidth": 2},
                 whiskerprops={"color": PALETTE["muted"]},
                 flierprops={"marker": ".", "color": PALETTE["muted"], "alpha": 0.3})
for patch in bp["boxes"]:
    patch.set_facecolor(PALETTE["secondary"])
    patch.set_alpha(0.6)
ax2.set_title("Monthly Charges Distribution by Tenure Band")
ax2.set_ylabel("Monthly Charges (USD)")
ax2.set_xlabel("Tenure Band")
ax2.yaxis.grid(True); ax2.set_axisbelow(True)

plt.tight_layout()
save(fig, "06_churn_tenure_band_analysis.png")

# ══════════════════════════════════════════════════════════════════════════════
# CHART 7 — Sales: Daily Sales Distribution + Outlier Analysis
# ══════════════════════════════════════════════════════════════════════════════
fig, axes = plt.subplots(1, 3, figsize=(15, 5), facecolor=PALETTE["bg"])
fig.suptitle("Sales Dataset — Distribution & Outlier Analysis", fontsize=14, fontweight="bold")

# Histogram
axes[0].hist(sales["Sales"], bins=60, color=PALETTE["primary"], alpha=0.8,
             edgecolor="white", linewidth=0.3)
axes[0].axvline(sales["Sales"].mean(), color=PALETTE["danger"],
                linestyle="--", linewidth=1.5, label=f"Mean €{sales['Sales'].mean():,.0f}")
axes[0].axvline(sales["Sales"].median(), color=PALETTE["warn"],
                linestyle="--", linewidth=1.5, label=f"Median €{sales['Sales'].median():,.0f}")
axes[0].set_title("Sales Distribution")
axes[0].set_xlabel("Daily Sales (€)"); axes[0].set_ylabel("Frequency")
axes[0].yaxis.grid(True); axes[0].set_axisbelow(True)
axes[0].legend(fontsize=9)

# Sales by day of week
dow_sales = sales.groupby("DayOfWeek")["Sales"].mean()
dow_labels = ["Mon","Tue","Wed","Thu","Fri","Sat","Sun"]
axes[1].bar(dow_labels, dow_sales.values, color=PALETTE["secondary"],
            edgecolor="white", linewidth=1)
axes[1].set_title("Avg Sales by Day of Week")
axes[1].set_xlabel("Day"); axes[1].set_ylabel("Avg Sales (€)")
axes[1].yaxis.grid(True); axes[1].set_axisbelow(True)
for i, val in enumerate(dow_sales.values):
    axes[1].text(i, val + 50, f"€{val:,.0f}", ha="center", fontsize=8, fontweight="bold")

# Sales by store type
type_sales = sales.groupby("StoreType")["Sales"].mean().sort_values(ascending=False)
colors_type = [PALETTE["primary"], PALETTE["secondary"], PALETTE["warn"], PALETTE["success"]]
axes[2].bar(type_sales.index, type_sales.values, color=colors_type[:len(type_sales)],
            edgecolor="white", linewidth=1)
axes[2].set_title("Avg Sales by Store Type")
axes[2].set_xlabel("Store Type"); axes[2].set_ylabel("Avg Sales (€)")
axes[2].yaxis.grid(True); axes[2].set_axisbelow(True)
for i, (st, val) in enumerate(type_sales.items()):
    axes[2].text(i, val + 50, f"€{val:,.0f}", ha="center", fontsize=9, fontweight="bold")

plt.tight_layout()
save(fig, "07_sales_distribution_analysis.png")

# ══════════════════════════════════════════════════════════════════════════════
# CHART 8 — Sales: Promo Impact Analysis
# ══════════════════════════════════════════════════════════════════════════════
fig, axes = plt.subplots(1, 2, figsize=(13, 5), facecolor=PALETTE["bg"])
fig.suptitle("Sales Dataset — Promotion Impact Analysis", fontsize=14, fontweight="bold")

# Promo vs no-promo distribution
for promo_val, color, label in [(0, PALETTE["muted"], "No Promo"),
                                 (1, PALETTE["primary"], "Promo Active")]:
    subset = sales[sales["Promo"] == promo_val]["Sales"]
    axes[0].hist(subset, bins=50, alpha=0.65, color=color, label=label,
                 density=True, edgecolor="white", linewidth=0.3)
axes[0].set_title("Sales Distribution: Promo vs No Promo")
axes[0].set_xlabel("Daily Sales (€)"); axes[0].set_ylabel("Density")
axes[0].legend(fontsize=10)
axes[0].yaxis.grid(True); axes[0].set_axisbelow(True)

# Promo lift by store type
promo_lift = sales.groupby(["StoreType","Promo"])["Sales"].mean().unstack()
promo_lift["Lift %"] = ((promo_lift[1] - promo_lift[0]) / promo_lift[0] * 100).round(1)
x = np.arange(len(promo_lift))
w = 0.35
axes[1].bar(x - w/2, promo_lift[0], w, label="No Promo",
            color=PALETTE["muted"], edgecolor="white")
axes[1].bar(x + w/2, promo_lift[1], w, label="Promo",
            color=PALETTE["primary"], edgecolor="white")
axes[1].set_title("Avg Sales by Store Type: Promo Effect")
axes[1].set_xlabel("Store Type"); axes[1].set_ylabel("Avg Sales (€)")
axes[1].set_xticks(x); axes[1].set_xticklabels(promo_lift.index)
axes[1].legend(fontsize=10)
axes[1].yaxis.grid(True); axes[1].set_axisbelow(True)
for i, (_, row) in enumerate(promo_lift.iterrows()):
    axes[1].text(i + w/2, row[1] + 100, f"+{row['Lift %']}%",
                 ha="center", fontsize=9, fontweight="bold", color=PALETTE["primary"])

plt.tight_layout()
save(fig, "08_sales_promo_impact.png")

# ══════════════════════════════════════════════════════════════════════════════
# CHART 9 — Sales: Seasonality Heatmap
# ══════════════════════════════════════════════════════════════════════════════
pivot = sales[sales["Year"].isin([2013,2014,2015])].groupby(["Year","Month"])["Sales"].mean().unstack()

fig, ax = plt.subplots(figsize=(12, 4), facecolor=PALETTE["bg"])
fig.suptitle("Sales Dataset — Monthly Sales Seasonality Heatmap",
             fontsize=14, fontweight="bold")

month_labels = ["Jan","Feb","Mar","Apr","May","Jun","Jul","Aug","Sep","Oct","Nov","Dec"]
sns.heatmap(pivot, annot=True, fmt=".0f", cmap="YlOrRd", ax=ax,
            linewidths=0.5, linecolor="#E5E7EB",
            cbar_kws={"label": "Avg Daily Sales (€)"},
            annot_kws={"size": 9})
ax.set_xticklabels(month_labels[:pivot.shape[1]], rotation=0)
ax.set_ylabel("Year"); ax.set_xlabel("")
plt.tight_layout()
save(fig, "09_sales_seasonality_heatmap.png")

# ══════════════════════════════════════════════════════════════════════════════
# CHART 10 — Missing Values & Data Quality Summary
# ══════════════════════════════════════════════════════════════════════════════
fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(13, 5), facecolor=PALETTE["bg"])
fig.suptitle("Data Quality Summary — Both Datasets", fontsize=14, fontweight="bold")

# Churn missing values (post-clean)
churn_null = churn.isnull().sum() / len(churn) * 100
churn_null = churn_null[churn_null > 0].sort_values(ascending=True)
if len(churn_null) == 0:
    ax1.text(0.5, 0.5, "No missing values\nafter cleaning ✓",
             ha="center", va="center", fontsize=14,
             color=PALETTE["success"], fontweight="bold", transform=ax1.transAxes)
    ax1.set_xlim(0,1); ax1.set_ylim(0,1)
else:
    ax1.barh(churn_null.index, churn_null.values, color=PALETTE["danger"])
ax1.set_title("Churn Dataset — Missing Values (%)")
ax1.set_xlabel("% Missing")
ax1.xaxis.grid(True); ax1.set_axisbelow(True)

# Sales missing values (post-clean)
sales_null = sales.isnull().sum() / len(sales) * 100
sales_null = sales_null[sales_null > 0].sort_values(ascending=True)
if len(sales_null) > 0:
    bars = ax2.barh(sales_null.index, sales_null.values,
                    color=[PALETTE["warn"] if v < 10 else PALETTE["danger"]
                           for v in sales_null.values])
    for bar, val in zip(bars, sales_null.values):
        ax2.text(val + 0.3, bar.get_y() + bar.get_height()/2,
                 f"{val:.1f}%", va="center", fontsize=9)
else:
    ax2.text(0.5, 0.5, "No missing values ✓",
             ha="center", va="center", fontsize=14,
             color=PALETTE["success"], fontweight="bold", transform=ax2.transAxes)
ax2.set_title("Sales Dataset — Missing Values (% post-clean)")
ax2.set_xlabel("% Missing")
ax2.xaxis.grid(True); ax2.set_axisbelow(True)

plt.tight_layout()
save(fig, "10_data_quality_summary.png")


# ══════════════════════════════════════════════════════════════════════════════
# FINAL SUMMARY PRINT
# ══════════════════════════════════════════════════════════════════════════════
print("\n" + "="*60)
print("  EDA SUMMARY — KEY FINDINGS")
print("="*60)

print("\n── CHURN DATASET ──────────────────────────────────────────")
print(f"  Rows           : {len(churn):,}")
print(f"  Features       : {churn.shape[1]-2} (after drop + target)")
print(f"  Churn rate     : {churn['ChurnBinary'].mean()*100:.1f}%  → CLASS IMBALANCE (73/27 split)")
print(f"  Avg tenure     : {churn['Tenure Months'].mean():.1f} months")
print(f"  Avg M. charges : ${churn['Monthly Charges'].mean():.2f}")
print(f"  Top churn risk : Month-to-month contract  ({churn[churn['Contract']=='Month-to-month']['ChurnBinary'].mean()*100:.1f}%)")
print(f"  Lowest risk    : Two year contract        ({churn[churn['Contract']=='Two year']['ChurnBinary'].mean()*100:.1f}%)")
print(f"  Tenure vs churn: r = {churn[['Tenure Months','ChurnBinary']].corr().iloc[0,1]:.3f}  (longer tenure = less churn)")

print("\n── SALES DATASET ───────────────────────────────────────────")
print(f"  Rows (open)    : {len(sales):,}")
print(f"  Stores         : {sales['Store'].nunique()}")
print(f"  Date range     : {sales['Date'].min().date()} → {sales['Date'].max().date()}")
print(f"  Avg daily sales: €{sales['Sales'].mean():,.2f}")
print(f"  Sales std dev  : €{sales['Sales'].std():,.2f}  (high variance)")
print(f"  Promo lift     : {((sales[sales['Promo']==1]['Sales'].mean() - sales[sales['Promo']==0]['Sales'].mean()) / sales[sales['Promo']==0]['Sales'].mean() * 100):.1f}%  avg uplift when promo active")
best_day = ["Mon","Tue","Wed","Thu","Fri","Sat","Sun"][sales.groupby("DayOfWeek")["Sales"].mean().idxmax()-1]
print(f"  Best sales day : {best_day}")

print("\n── DATA PREPROCESSING DECISIONS ───────────────────────────")
print("  [Churn]  TotalCharges: coerced object → float; 11 NaN rows dropped (0.15%)")
print("  [Churn]  7 non-modelling cols dropped (geography, score, reason)")
print("  [Churn]  Class imbalance noted → will use SMOTE or scale_pos_weight in Part 2")
print("  [Sales]  Closed-store rows removed (Sales=0 adds noise to regression)")
print("  [Sales]  CompetitionDistance NaN (3 rows) filled with median")
print("  [Sales]  Feature engineered: Year, Month, Week from Date")

print(f"\n  ✓  All 10 charts saved to: {OUT}")
print("="*60 + "\n")

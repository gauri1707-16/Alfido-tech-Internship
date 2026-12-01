from pathlib import Path
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns

# ==========================================
# 1. LOAD & CLEAN DATASET
# ==========================================
file_path = Path(__file__).parent / "ecommerce_customer_data_custom_ratios.csv"

try:
    df = pd.read_csv(file_path)
except UnicodeDecodeError:
    df = pd.read_csv(file_path, encoding="latin1")

df.columns = df.columns.str.strip()
df = df.drop_duplicates()

# Convert Purchase Date to datetime
df["Purchase Date"] = pd.to_datetime(df["Purchase Date"], errors="coerce")
df = df.dropna(subset=["Purchase Date", "Customer ID", "Total Purchase Amount"])

# Feature engineering: Month, Year, and Return flag
df["Purchase_Month"] = df["Purchase Date"].dt.to_period("M").astype(str)
df["Purchase_Year"] = df["Purchase Date"].dt.year
if "Returns" in df.columns:
    df["Returns"] = pd.to_numeric(df["Returns"], errors="coerce").fillna(0)
    df["Has_Return"] = (df["Returns"] > 0).astype(int)

# Standardize Churn column if present (0/1 or Yes/No)
if "Churn" in df.columns:
    if df["Churn"].dtype == object:
        df["Churn_Flag"] = df["Churn"].astype(str).str.strip().str.lower().map(
            {"1": 1, "yes": 1, "true": 1, "churned": 1, "0": 0, "no": 0, "false": 0, "active": 0}
        )
    else:
        df["Churn_Flag"] = pd.to_numeric(df["Churn"], errors="coerce")


# ==========================================
# 2. RFM SEGMENTATION (RECENCY, FREQUENCY, MONETARY)
# ==========================================
# Reference date = dataset ki latest purchase date + 1 din
snapshot_date = df["Purchase Date"].max() + pd.Timedelta(days=1)

rfm = df.groupby("Customer ID").agg(
    Recency=("Purchase Date", lambda x: (snapshot_date - x.max()).days),
    Frequency=("Purchase Date", "count"),
    Monetary=("Total Purchase Amount", "sum"),
    Avg_Order_Value=("Total Purchase Amount", "mean"),
    Churn_Rate=("Churn_Flag", "mean") if "Churn_Flag" in df.columns else ("Total Purchase Amount", "count")
).reset_index()

# Score R, F, M on a 1-4 scale (R: lower days = higher score 4)
rfm["R_Score"] = pd.qcut(rfm["Recency"], q=4, labels=[4, 3, 2, 1], duplicates="drop").astype(int)
rfm["F_Score"] = pd.qcut(rfm["Frequency"].rank(method="first"), q=4, labels=[1, 2, 3, 4]).astype(int)
rfm["M_Score"] = pd.qcut(rfm["Monetary"].rank(method="first"), q=4, labels=[1, 2, 3, 4]).astype(int)

rfm["RFM_Score"] = rfm["R_Score"] + rfm["F_Score"] + rfm["M_Score"]


def label_segment(row):
    if row["R_Score"] >= 3 and row["F_Score"] >= 3 and row["M_Score"] >= 3:
        return "Champions"
    elif row["F_Score"] >= 3 and row["M_Score"] >= 2:
        return "Loyal Customers"
    elif row["R_Score"] >= 3 and row["F_Score"] <= 2:
        return "Promising / New"
    elif row["R_Score"] <= 2 and row["F_Score"] >= 3:
        return "At Risk"
    else:
        return "Hibernating / Lost"


rfm["Segment"] = rfm.apply(label_segment, axis=1)

print("\n--- SEGMENT SUMMARY ---")
seg_summary = rfm.groupby("Segment").agg(
    Customers=("Customer ID", "count"),
    Avg_Recency_Days=("Recency", "mean"),
    Avg_Frequency=("Frequency", "mean"),
    Avg_Monetary=("Monetary", "mean"),
    Total_Revenue=("Monetary", "sum")
).round(2).sort_values(by="Total_Revenue", ascending=False)
print(seg_summary)


# ==========================================
# 3. VISUALIZATIONS FOR TASK 1
# ==========================================
sns.set_theme(style="whitegrid")

# Chart 1: Revenue & Customer Count by RFM Segment
fig, axes = plt.subplots(1, 2, figsize=(14, 5))

sns.barplot(
    data=seg_summary.reset_index(),
    x="Total_Revenue",
    y="Segment",
    palette="Blues_d",
    ax=axes[0]
)
axes[0].set_title("Total Revenue by Customer Segment", fontweight="bold")
axes[0].set_xlabel("Total Revenue")

sns.barplot(
    data=seg_summary.reset_index(),
    x="Customers",
    y="Segment",
    palette="Greens_d",
    ax=axes[1]
)
axes[1].set_title("Customer Count by RFM Segment", fontweight="bold")
axes[1].set_xlabel("Number of Customers")

plt.tight_layout()
plt.savefig("task1_rfm_segments.png", dpi=150)
plt.show()

# Chart 2: Purchase Pattern by Product Category
if "Product Category" in df.columns:
    plt.figure(figsize=(9, 5))
    cat_perf = df.groupby("Product Category")["Total Purchase Amount"].sum().sort_values(ascending=False)
    sns.barplot(x=cat_perf.values, y=cat_perf.index, palette="magma")
    plt.title("Total Spend by Product Category", fontsize=13, fontweight="bold")
    plt.xlabel("Total Purchase Amount")
    plt.ylabel("Product Category")
    plt.tight_layout()
    plt.savefig("task1_category_spend.png", dpi=150)
    plt.show()

# Chart 3: Monthly Purchase Trend
plt.figure(figsize=(12, 5))
monthly_spend = df.groupby("Purchase_Month")["Total Purchase Amount"].sum().sort_index()
plt.plot(monthly_spend.index, monthly_spend.values, marker="o", linewidth=2, color="#1d4ed8")
plt.title("Monthly Purchase Trend", fontsize=13, fontweight="bold")
plt.xlabel("Month")
plt.ylabel("Total Purchase Amount")
step = max(1, len(monthly_spend) // 12)
plt.xticks(ticks=range(0, len(monthly_spend), step), labels=monthly_spend.index[::step], rotation=45)
plt.tight_layout()
plt.savefig("task1_monthly_trend.png", dpi=150)
plt.show()

# Chart 4: Churn Rate by Segment (if Churn column exists)
if "Churn_Flag" in df.columns and df["Churn_Flag"].notna().any():
    plt.figure(figsize=(9, 5))
    churn_by_seg = rfm.groupby("Segment")["Churn_Rate"].mean().sort_values(ascending=False) * 100
    sns.barplot(x=churn_by_seg.values, y=churn_by_seg.index, palette="Reds_d")
    plt.title("Average Churn Rate (%) by RFM Segment", fontsize=13, fontweight="bold")
    plt.xlabel("Churn Rate (%)")
    plt.ylabel("Segment")
    plt.tight_layout()
    plt.savefig("task1_churn_by_segment.png", dpi=150)
    plt.show()
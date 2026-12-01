from pathlib import Path
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns

# ==========================================
# 1. LOAD & CLEAN SALES DATASET
# ==========================================
base_dir = Path(__file__).parent
csv_files = [p for p in base_dir.glob("*.csv") if "ecommerce_customer_data" not in p.name.lower()]

if not csv_files:
    raise FileNotFoundError("Superstore sales CSV file not found in the script folder.")

csv_path = csv_files[0]
try:
    df = pd.read_csv(csv_path)
except UnicodeDecodeError:
    df = pd.read_csv(csv_path, encoding="latin1")

df.columns = df.columns.str.strip()
df = df.drop_duplicates()

# Flexible column detection (handles slight naming differences in Kaggle datasets)
def find_col(candidates, numeric=False):
    lower_map = {c.lower().replace("_", " ").strip(): c for c in df.columns}
    for cand in candidates:
        key = cand.lower().replace("_", " ").strip()
        if key in lower_map:
            col = lower_map[key]
            if not numeric or pd.api.types.is_numeric_dtype(df[col]):
                return col
    if numeric:
        num_cols = df.select_dtypes(include=[np.number]).columns.tolist()
        return num_cols[0] if num_cols else None
    return None

sales_col = find_col(["Sales", "Revenue", "Total Sales", "Amount"], numeric=True)
profit_col = find_col(["Profit", "Net Profit", "Margin"], numeric=True)
order_col = find_col(["Order ID", "Invoice ID", "Order_ID"])
date_col = find_col(["Order Date", "Date", "Ship Date"])
region_col = find_col(["Region", "Area", "Territory"])
cat_col = find_col(["Category", "Product Category"])
subcat_col = find_col(["Sub-Category", "Sub Category", "Sub_Category"])
prod_col = find_col(["Product Name", "Product", "Item"])

# Clean numeric columns
for col in [c for c in [sales_col, profit_col] if c is not None]:
    if df[col].dtype == object:
        df[col] = df[col].astype(str).str.replace(r"[$,₹,\s]", "", regex=True)
    df[col] = pd.to_numeric(df[col], errors="coerce")

if sales_col:
    df = df.dropna(subset=[sales_col])

if date_col:
    df[date_col] = pd.to_datetime(df[date_col], errors="coerce")
    df["Year_Month"] = df[date_col].dt.to_period("M").astype(str)


# ==========================================
# 2. KEY PERFORMANCE INDICATORS (KPIs)
# ==========================================
total_revenue = df[sales_col].sum() if sales_col else 0
total_profit = df[profit_col].sum() if profit_col else np.nan
profit_margin_pct = (total_profit / total_revenue * 100) if (profit_col and total_revenue) else np.nan

if order_col and sales_col:
    aov = df.groupby(order_col)[sales_col].sum().mean()
elif sales_col:
    aov = df[sales_col].mean()
else:
    aov = np.nan

total_orders = df[order_col].nunique() if order_col else len(df)

print("\n=== SALES KPIs ===")
print(f"Total Revenue       : {total_revenue:,.2f}")
if pd.notna(total_profit):
    print(f"Total Profit        : {total_profit:,.2f}")
    print(f"Profit Margin (%)   : {profit_margin_pct:.2f}%")
print(f"Total Orders / Rows : {total_orders:,}")
print(f"Average Order Value : {aov:,.2f}")


# ==========================================
# 3. TOP & WORST PERFORMERS
# ==========================================
if prod_col and sales_col:
    prod_perf = df.groupby(prod_col).agg(
        Revenue=(sales_col, "sum"),
        Profit=(profit_col, "sum") if profit_col else (sales_col, "count")
    ).round(2)

    print("\n--- TOP 10 PRODUCTS BY REVENUE ---")
    print(prod_perf.sort_values("Revenue", ascending=False).head(10))

    if profit_col:
        print("\n--- WORST 10 PRODUCTS BY PROFIT ---")
        print(prod_perf.sort_values("Profit", ascending=True).head(10))


# ==========================================
# 4. VISUALIZATIONS
# ==========================================
sns.set_theme(style="whitegrid")

# Chart 1: Sales & Profit by Region or Category
group_dim = region_col or cat_col
if group_dim and sales_col:
    plt.figure(figsize=(9, 5))
    reg_sales = df.groupby(group_dim)[sales_col].sum().sort_values(ascending=False)
    sns.barplot(x=reg_sales.values, y=reg_sales.index, palette="Blues_d")
    plt.title(f"Total {sales_col} by {group_dim}", fontsize=13, fontweight="bold")
    plt.xlabel(f"Total {sales_col}")
    plt.ylabel(group_dim)
    plt.tight_layout()
    plt.savefig("task2_sales_by_group.png", dpi=150)
    plt.show()

# Chart 2: Category Performance (Sales vs Profit)
if cat_col and sales_col:
    plt.figure(figsize=(9, 5))
    cat_sales = df.groupby(cat_col)[sales_col].sum().sort_values(ascending=False)
    sns.barplot(x=cat_sales.index, y=cat_sales.values, palette="viridis")
    plt.title(f"Total {sales_col} by {cat_col}", fontsize=13, fontweight="bold")
    plt.xlabel(cat_col)
    plt.ylabel(f"Total {sales_col}")
    plt.xticks(rotation=15)
    plt.tight_layout()
    plt.savefig("task2_sales_by_category.png", dpi=150)
    plt.show()

# Chart 3: Monthly Sales Trend
if date_col and sales_col:
    plt.figure(figsize=(12, 5))
    monthly = df.dropna(subset=["Year_Month"]).groupby("Year_Month")[sales_col].sum().sort_index()
    plt.plot(monthly.index, monthly.values, marker="o", linewidth=2, color="#0f766e")
    plt.title(f"Monthly {sales_col} Trend", fontsize=13, fontweight="bold")
    plt.xlabel("Year-Month")
    plt.ylabel(f"Total {sales_col}")
    step = max(1, len(monthly) // 12)
    plt.xticks(ticks=range(0, len(monthly), step), labels=monthly.index[::step], rotation=45)
    plt.tight_layout()
    plt.savefig("task2_monthly_sales.png", dpi=150)
    plt.show()
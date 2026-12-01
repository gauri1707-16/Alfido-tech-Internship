from pathlib import Path
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns

# ==========================================
# 1. PARSE & CLEAN TRAFFIC LOG DATA
# ==========================================
base_dir = Path(__file__).parent
excluded = {"ecommerce_customer_data_custom_ratios.csv", "superstore.csv"}
csv_files = [
    p for p in base_dir.glob("*.csv")
    if p.name.lower() not in excluded
    and "customer_data" not in p.name.lower()
    and "superstore" not in p.name.lower()
]

if not csv_files:
    raise FileNotFoundError("Website traffic CSV file not found in the folder.")

csv_path = csv_files[0]
try:
    df = pd.read_csv(csv_path)
except UnicodeDecodeError:
    df = pd.read_csv(csv_path, encoding="latin1")

df.columns = df.columns.str.strip()
df = df.drop_duplicates()

print("Loaded:", csv_path.name, "| Shape:", df.shape)
print("Columns:", df.columns.tolist())


def find_col(candidates, numeric=False):
    lower_map = {c.lower().replace("_", " ").strip(): c for c in df.columns}
    for cand in candidates:
        key = cand.lower().replace("_", " ").strip()
        if key in lower_map:
            col = lower_map[key]
            if not numeric or pd.api.types.is_numeric_dtype(df[col]):
                return col
    for cand in candidates:
        key = cand.lower().replace("_", " ").strip()
        for k, col in lower_map.items():
            if key in k and (not numeric or pd.api.types.is_numeric_dtype(df[col])):
                return col
    return None


user_col = find_col(["User ID", "Visitor ID", "Client ID", "Users"])
session_col = find_col(["Session ID", "Visit ID", "Sessions"])
date_col = find_col(["Timestamp", "Date", "Visit Date", "Session Date", "Time"])
duration_col = find_col(["Session Duration", "Duration", "Time on Page", "Avg Session Duration"], numeric=True)
bounce_col = find_col(["Bounce Rate", "Bounce", "Bounced"])
referral_col = find_col(["Referral Source", "Traffic Source", "Source", "Channel", "Referrer"])
landing_col = find_col(["Landing Page", "Entry Page", "Page", "URL"])
exit_col = find_col(["Exit Page", "Destination Page"])

if date_col:
    df[date_col] = pd.to_datetime(df[date_col], errors="coerce")
    df["Date_Only"] = df[date_col].dt.date

if duration_col and df[duration_col].dtype == object:
    df[duration_col] = pd.to_numeric(
        df[duration_col].astype(str).str.replace(r"[^\d.]", "", regex=True),
        errors="coerce"
    )


# ==========================================
# 2. COMPUTE TRAFFIC METRICS
# ==========================================
total_users = df[user_col].nunique() if user_col else len(df)
total_sessions = df[session_col].nunique() if session_col else len(df)
avg_duration = df[duration_col].mean() if duration_col else np.nan

if bounce_col:
    if pd.api.types.is_numeric_dtype(df[bounce_col]):
        max_b = df[bounce_col].max()
        bounce_rate_pct = (df[bounce_col].mean() * 100) if (pd.notna(max_b) and max_b <= 1.0) else df[bounce_col].mean()
    else:
        b_series = df[bounce_col].astype(str).str.strip().str.lower()
        bounce_rate_pct = b_series.isin(["1", "true", "yes", "bounced"]).mean() * 100
else:
    bounce_rate_pct = np.nan

print("\n=== TRAFFIC METRICS ===")
print(f"Users                : {total_users:,}")
print(f"Sessions             : {total_sessions:,}")
if pd.notna(bounce_rate_pct):
    print(f"Bounce Rate (%)      : {bounce_rate_pct:.2f}%")
if pd.notna(avg_duration):
    print(f"Avg Session Duration : {avg_duration:.2f}")


# ==========================================
# 3. VISUALIZATIONS (SOURCES, ENTRY/EXIT, FLOW)
# ==========================================
sns.set_theme(style="whitegrid")

if referral_col:
    plt.figure(figsize=(9, 5))
    ref_counts = df[referral_col].astype(str).value_counts().head(10)
    sns.barplot(x=ref_counts.values, y=ref_counts.index, hue=ref_counts.index, palette="Blues_d", legend=False)
    plt.title(f"Top {referral_col} Distribution", fontsize=13, fontweight="bold")
    plt.xlabel("Visits / Sessions")
    plt.ylabel(referral_col)
    plt.tight_layout()
    plt.savefig("task3_referral_sources.png", dpi=150)
    plt.show()

page_col = landing_col or exit_col
if page_col:
    plt.figure(figsize=(9, 5))
    top_pages = df[page_col].astype(str).value_counts().head(10)
    sns.barplot(x=top_pages.values, y=top_pages.index, hue=top_pages.index, palette="viridis", legend=False)
    plt.title(f"Top 10 {page_col}", fontsize=13, fontweight="bold")
    plt.xlabel("Visits")
    plt.ylabel(page_col)
    plt.tight_layout()
    plt.savefig("task3_top_pages.png", dpi=150)
    plt.show()

if landing_col and exit_col:
    flow_df = (
        df.groupby([landing_col, exit_col])
        .size()
        .reset_index(name="Visits")
        .sort_values("Visits", ascending=False)
        .head(10)
    )
    flow_df["Flow"] = flow_df[landing_col].astype(str) + " -> " + flow_df[exit_col].astype(str)
    plt.figure(figsize=(10, 5))
    sns.barplot(data=flow_df, x="Visits", y="Flow", hue="Flow", palette="magma", legend=False)
    plt.title("Top User Journeys (Entry -> Exit)", fontsize=13, fontweight="bold")
    plt.xlabel("Visits")
    plt.ylabel("User Flow")
    plt.tight_layout()
    plt.savefig("task3_user_flow.png", dpi=150)
    plt.show()
elif date_col:
    plt.figure(figsize=(11, 5))
    daily = df.dropna(subset=["Date_Only"]).groupby("Date_Only").size()
    plt.plot(daily.index.astype(str), daily.values, marker="o", linewidth=2, color="#1d4ed8")
    plt.title("Daily Traffic Trend", fontsize=13, fontweight="bold")
    plt.xlabel("Date")
    plt.ylabel("Visits")
    step = max(1, len(daily) // 12)
    plt.xticks(ticks=range(0, len(daily), step), labels=daily.index.astype(str)[::step], rotation=45)
    plt.tight_layout()
    plt.savefig("task3_traffic_trend.png", dpi=150)
    plt.show()
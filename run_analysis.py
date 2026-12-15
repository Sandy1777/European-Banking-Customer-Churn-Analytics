from pathlib import Path
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns

ROOT = Path(__file__).resolve().parent
DATA = ROOT / "data" / "European_Bank.csv"
OUT = ROOT / "outputs"
OUT.mkdir(exist_ok=True)

df = pd.read_csv(DATA)

# Validation
required = {
    "Year", "CustomerId", "Surname", "CreditScore", "Geography", "Gender",
    "Age", "Tenure", "Balance", "NumOfProducts", "HasCrCard",
    "IsActiveMember", "EstimatedSalary", "Exited"
}
missing_cols = required - set(df.columns)
if missing_cols:
    raise ValueError(f"Missing required columns: {sorted(missing_cols)}")
if df["CustomerId"].duplicated().any():
    raise ValueError("CustomerId is not unique.")
for col in ["HasCrCard", "IsActiveMember", "Exited"]:
    if not set(df[col].dropna().unique()).issubset({0, 1}):
        raise ValueError(f"{col} must contain only 0/1 values.")

# Derived segments (boundaries are explicit and documented)
df["AgeGroup"] = pd.cut(
    df["Age"], bins=[0, 29, 45, 60, np.inf],
    labels=["Under 30", "30-45", "46-60", "60+"]
)
df["CreditBand"] = pd.cut(
    df["CreditScore"], bins=[-np.inf, 579, 699, np.inf],
    labels=["Low (<580)", "Medium (580-699)", "High (700+)"]
)
df["TenureGroup"] = pd.cut(
    df["Tenure"], bins=[-1, 3, 7, 10],
    labels=["New (0-3)", "Mid-term (4-7)", "Long-term (8-10)"]
)
positive_balances = df.loc[df["Balance"] > 0, "Balance"]
balance_high_threshold = positive_balances.quantile(0.75)
df["BalanceSegment"] = np.select(
    [df["Balance"].eq(0), df["Balance"].le(balance_high_threshold)],
    ["Zero balance", "Low balance"],
    default="High balance"
)
df["HighValueCustomer"] = df["Balance"].ge(balance_high_threshold) & df["Balance"].gt(0)

def summarize(group_cols, filename):
    result = (
        df.groupby(group_cols, observed=False, dropna=False)
          .agg(Customers=("CustomerId", "count"),
               Churned=("Exited", "sum"),
               Churn_Rate=("Exited", "mean"))
          .reset_index()
    )
    result["Churn_Rate"] = result["Churn_Rate"] * 100
    result["Churn_Contribution"] = result["Churned"] / df["Exited"].sum() * 100
    result.to_csv(OUT / filename, index=False)
    return result

overall = pd.DataFrame([{
    "Customers": len(df),
    "Churned": int(df["Exited"].sum()),
    "Retained": int((df["Exited"] == 0).sum()),
    "Churn_Rate": df["Exited"].mean() * 100,
    "Year": ", ".join(map(str, sorted(df["Year"].dropna().unique())))
}])
overall.to_csv(OUT / "overall_kpis.csv", index=False)

summarize(["Geography"], "geography_churn.csv")
summarize(["AgeGroup"], "age_churn.csv")
summarize(["Gender"], "gender_churn.csv")
summarize(["TenureGroup"], "tenure_churn.csv")
summarize(["CreditBand"], "credit_band_churn.csv")
summarize(["BalanceSegment"], "balance_segment_churn.csv")
summarize(["IsActiveMember"], "activity_churn.csv")
summarize(["NumOfProducts"], "product_count_churn.csv")
summarize(["HasCrCard"], "credit_card_churn.csv")
summarize(["HighValueCustomer"], "high_value_churn.csv")

geo_age = (
    df.pivot_table(index="Geography", columns="AgeGroup", values="Exited",
                   aggfunc="mean", observed=False) * 100
)
geo_age.to_csv(OUT / "geography_age_churn.csv")

profile = df.groupby("Exited").agg(
    Customers=("CustomerId", "count"),
    Avg_Age=("Age", "mean"),
    Avg_Tenure=("Tenure", "mean"),
    Avg_Balance=("Balance", "mean"),
    Median_Balance=("Balance", "median"),
    Avg_Salary=("EstimatedSalary", "mean"),
    Avg_CreditScore=("CreditScore", "mean"),
    Active_Share=("IsActiveMember", "mean")
).reset_index()
profile["Customer_Status"] = profile["Exited"].map({0: "Retained", 1: "Churned"})
profile.to_csv(OUT / "retained_vs_churned_profile.csv", index=False)

# Descriptive chart pack
sns.set_theme(style="whitegrid")
charts = [
    ("Geography", "Churn rate by geography", "geography_churn.png"),
    ("AgeGroup", "Churn rate by age group", "age_churn.png"),
    ("TenureGroup", "Churn rate by tenure group", "tenure_churn.png"),
    ("CreditBand", "Churn rate by credit score band", "credit_band_churn.png"),
    ("BalanceSegment", "Churn rate by balance segment", "balance_segment_churn.png"),
    ("IsActiveMember", "Churn rate by activity status", "activity_churn.png"),
    ("NumOfProducts", "Churn rate by number of products", "product_count_churn.png"),
]
for col, title, filename in charts:
    temp = df.groupby(col, observed=False)["Exited"].mean().mul(100).reset_index()
    temp[col] = temp[col].astype(str)
    plt.figure(figsize=(8, 4.8))
    plt.bar(temp[col].astype(str), temp["Exited"])
    plt.title(title)
    plt.xlabel(col)
    plt.ylabel("Churn rate (%)")
    plt.xticks(rotation=15, ha="right")
    plt.tight_layout()
    plt.savefig(OUT / filename, dpi=160)
    plt.close()

# Full enriched customer-level dataset for optional further work
df.to_csv(OUT / "customer_segments_enriched.csv", index=False)

print("Analysis completed.")
print(overall.to_string(index=False))
print(f"Positive-balance 75th percentile used for high-balance cutoff: {balance_high_threshold:,.2f}")
print(f"Outputs saved to: {OUT}")

from pathlib import Path
import pandas as pd
import numpy as np
import plotly.express as px
import streamlit as st

ROOT = Path(__file__).resolve().parent
DATA = ROOT / "data" / "European_Bank.csv"
st.set_page_config(page_title="European Banking | Churn Analytics", page_icon="🏦", layout="wide")

@st.cache_data
def load_data():
    d = pd.read_csv(DATA)
    d["AgeGroup"] = pd.cut(d["Age"], [0, 29, 45, 60, np.inf],
        labels=["Under 30", "30-45", "46-60", "60+"])
    d["CreditBand"] = pd.cut(d["CreditScore"], [-np.inf, 579, 699, np.inf],
        labels=["Low (<580)", "Medium (580-699)", "High (700+)"])
    d["TenureGroup"] = pd.cut(d["Tenure"], [-1, 3, 7, 10],
        labels=["New (0-3)", "Mid-term (4-7)", "Long-term (8-10)"])
    q = d.loc[d.Balance > 0, "Balance"].quantile(.75)
    d["BalanceSegment"] = np.select(
        [d.Balance.eq(0), d.Balance.le(q)],
        ["Zero balance", "Low balance"], default="High balance")
    d["HighValueCustomer"] = d.Balance.ge(q) & d.Balance.gt(0)
    return d, q

df, balance_cutoff = load_data()
st.title("European Banking Customer Segmentation & Churn Analytics")
st.caption("Descriptive analytics dashboard | Dataset year: " + ", ".join(map(str, sorted(df.Year.unique()))))
st.info("This dashboard describes associations in the supplied customer dataset. It does not establish causation or predict future churn.")

with st.sidebar:
    st.header("Segment filters")
    countries = st.multiselect("Geography", sorted(df.Geography.unique()), default=sorted(df.Geography.unique()))
    genders = st.multiselect("Gender", sorted(df.Gender.unique()), default=sorted(df.Gender.unique()))
    age_groups = st.multiselect("Age group", ["Under 30", "30-45", "46-60", "60+"],
                                default=["Under 30", "30-45", "46-60", "60+"])
    activity = st.multiselect("Activity", ["Active", "Inactive"], default=["Active", "Inactive"])
    tenure_groups = st.multiselect("Tenure", ["New (0-3)", "Mid-term (4-7)", "Long-term (8-10)"],
                                   default=["New (0-3)", "Mid-term (4-7)", "Long-term (8-10)"])
    min_age, max_age = st.slider("Age range", int(df.Age.min()), int(df.Age.max()),
                                 (int(df.Age.min()), int(df.Age.max())))

filtered = df[
    df.Geography.isin(countries) & df.Gender.isin(genders) &
    df.AgeGroup.astype(str).isin(age_groups) &
    df.IsActiveMember.map({1:"Active", 0:"Inactive"}).isin(activity) &
    df.TenureGroup.astype(str).isin(tenure_groups) &
    df.Age.between(min_age, max_age)
]
n = len(filtered)
churned = int(filtered.Exited.sum()) if n else 0
rate = filtered.Exited.mean()*100 if n else 0
retained = n-churned
avg_balance = filtered.Balance.mean() if n else 0

c1,c2,c3,c4 = st.columns(4)
c1.metric("Customers", f"{n:,}")
c2.metric("Churned customers", f"{churned:,}")
c3.metric("Churn rate", f"{rate:.2f}%")
c4.metric("Average balance", f"€{avg_balance:,.0f}")

tab1, tab2, tab3, tab4, tab5 = st.tabs([
    "Overview", "Geography", "Demographics & tenure", "Financial profile", "Customer explorer"
])
with tab1:
    st.subheader("Churn distribution")
    if n:
        left,right = st.columns(2)
        with left:
            fig = px.pie(filtered, names=filtered.Exited.map({0:"Retained",1:"Churned"}),
                         hole=.55, title="Retained vs churned")
            st.plotly_chart(fig, use_container_width=True)
        with right:
            g = filtered.groupby("IsActiveMember").Exited.mean().mul(100).rename(index={0:"Inactive",1:"Active"}).reset_index()
            g.columns=["Activity status","Churn rate"]
            st.plotly_chart(px.bar(g,x="Activity status",y="Churn rate",title="Churn by activity status"),use_container_width=True)
        st.caption(f"Churned customers represent {churned/n*100:.2f}% of the filtered population.")
    else:
        st.warning("No customers match the selected filters.")
with tab2:
    st.subheader("Country comparison")
    g = filtered.groupby("Geography").agg(Customers=("CustomerId","count"), Churn_Rate=("Exited","mean")).reset_index()
    g["Churn_Rate"] *= 100
    st.plotly_chart(px.bar(g,x="Geography",y="Churn_Rate",color="Geography",
                           hover_data=["Customers"],title="Churn rate by country"),use_container_width=True)
    st.dataframe(g.rename(columns={"Churn_Rate":"Churn rate (%)"}),use_container_width=True,hide_index=True)
    pivot = filtered.pivot_table(index="Geography",columns="AgeGroup",values="Exited",aggfunc="mean",observed=False)*100
    st.plotly_chart(px.imshow(pivot, text_auto=".1f", aspect="auto",
                              labels=dict(color="Churn rate (%)"),title="Geography × age churn heatmap"),
                    use_container_width=True)
with tab3:
    st.subheader("Age and tenure")
    a,b = st.columns(2)
    with a:
        g=filtered.groupby("AgeGroup",observed=False).Exited.mean().mul(100).reset_index()
        st.plotly_chart(px.bar(g,x="AgeGroup",y="Exited",title="Churn by age group"),use_container_width=True)
    with b:
        g=filtered.groupby("TenureGroup",observed=False).Exited.mean().mul(100).reset_index()
        st.plotly_chart(px.bar(g,x="TenureGroup",y="Exited",title="Churn by tenure group"),use_container_width=True)
    g=filtered.groupby("Gender").Exited.mean().mul(100).reset_index()
    st.plotly_chart(px.bar(g,x="Gender",y="Exited",title="Churn by gender"),use_container_width=True)
with tab4:
    st.subheader("Financial and product profile")
    a,b=st.columns(2)
    with a:
        g=filtered.groupby("BalanceSegment").Exited.mean().mul(100).reset_index()
        st.plotly_chart(px.bar(g,x="BalanceSegment",y="Exited",title="Churn by balance segment"),use_container_width=True)
    with b:
        g=filtered.groupby("CreditBand",observed=False).Exited.mean().mul(100).reset_index()
        st.plotly_chart(px.bar(g,x="CreditBand",y="Exited",title="Churn by credit score band"),use_container_width=True)
    g=filtered.groupby("NumOfProducts").agg(Customers=("CustomerId","count"),Churn_Rate=("Exited","mean")).reset_index()
    g["Churn_Rate"]*=100
    st.plotly_chart(px.bar(g,x="NumOfProducts",y="Churn_Rate",hover_data=["Customers"],
                           title="Churn by number of products"),use_container_width=True)
    st.caption(f"High-value cutoff: positive balance at or above the 75th percentile (€{balance_cutoff:,.2f}).")
    hv=filtered[filtered.HighValueCustomer]
    st.metric("High-value customers in current filter", f"{len(hv):,}",
              f"{hv.Exited.mean()*100:.2f}% churn rate" if len(hv) else "No matching customers")
with tab5:
    st.subheader("Customer-level drill-down")
    st.caption("Identifiers are included for internal exploration. Avoid publishing personal-level records.")
    cols=["CustomerId","Geography","Gender","Age","AgeGroup","CreditScore","CreditBand",
          "Tenure","TenureGroup","Balance","BalanceSegment","NumOfProducts",
          "IsActiveMember","EstimatedSalary","Exited"]
    st.dataframe(filtered[cols],use_container_width=True,hide_index=True)
    st.download_button("Download filtered records (CSV)",
        data=filtered[cols].to_csv(index=False).encode("utf-8"),
        file_name="filtered_customer_segments.csv",mime="text/csv",disabled=filtered.empty)

st.divider()
st.caption("Definitions: churn rate = exited customers / customers in segment. High-value is an analytical proxy based on balance, not customer profitability or revenue.")

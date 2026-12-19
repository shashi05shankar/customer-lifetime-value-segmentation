"""EDA, cohort retention, RFM scoring."""
import numpy as np, pandas as pd, seaborn as sns
from common import *

c = con()
cust = pd.read_sql("select * from customer_mart", c)
m = pd.read_sql("select * from monthly_kpis", c)
coh = pd.read_sql("select * from cohort_activity", c)

# --- monthly KPIs
fig, ax = plt.subplots(1, 2, figsize=(12, 3.8))
ax[0].plot(m.invoice_month, m.revenue / 1e3, marker="o", color="#2a6f97"); ax[0].set_title("Monthly revenue (k GBP)")
ax[1].plot(m.invoice_month, m.active_customers, marker="o", color="#bc4b51"); ax[1].set_title("Monthly active customers")
for a in ax: a.tick_params(axis="x", rotation=90)
plt.tight_layout(); plt.savefig(FIG / "01_monthly_kpis.png"); plt.close()

# --- distributions
fig, ax = plt.subplots(1, 3, figsize=(13, 3.6))
for a, col in zip(ax, ["recency_days", "frequency", "monetary"]):
    x = cust[col]; a.hist(np.log1p(x), bins=40, color="#5b8e7d"); a.set_title(f"log1p({col})")
plt.tight_layout(); plt.savefig(FIG / "02_rfm_distributions.png"); plt.close()

# --- cohort retention
first = coh[coh.month_index == 0].set_index("cohort_month").active_customers
piv = coh.pivot(index="cohort_month", columns="month_index", values="active_customers")
ret = piv.div(first, axis=0)
ret.to_csv(TAB / "cohort_retention.csv")
plt.figure(figsize=(13, 7))
sns.heatmap(ret.iloc[:, :25], annot=True, fmt=".0%", cmap="YlGnBu", annot_kws={"size": 6}, cbar_kws={"label": "retention"})
plt.title("Monthly cohort retention"); plt.tight_layout(); plt.savefig(FIG / "03_cohort_retention.png"); plt.close()
avg_ret = ret.iloc[:, 1:13].mean()
print("avg retention m1..m12:\n", avg_ret.round(3).to_string())

# repeat rate
rep = (cust.n_invoices > 1).mean()
print(f"repeat customers: {rep:.1%}")

# --- RFM quintile scoring (for classic business view)
cust["R"] = pd.qcut(cust.recency_days.rank(method="first"), 5, labels=[5, 4, 3, 2, 1]).astype(int)
cust["F"] = pd.qcut(cust.frequency.rank(method="first"), 5, labels=[1, 2, 3, 4, 5]).astype(int)
cust["M"] = pd.qcut(cust.monetary.rank(method="first"), 5, labels=[1, 2, 3, 4, 5]).astype(int)
cust["RFM_score"] = cust.R + cust.F + cust.M
def rule(r):
    if r.R >= 4 and r.F >= 4: return "Champions"
    if r.R >= 3 and r.F >= 3: return "Loyal"
    if r.R >= 4 and r.F <= 2: return "New / Promising"
    if r.R <= 2 and r.F >= 4: return "At Risk"
    if r.R <= 2 and r.F <= 2: return "Lost / Hibernating"
    return "Needs Attention"
cust["rfm_rule_segment"] = cust.apply(rule, axis=1)
s = cust.groupby("rfm_rule_segment").agg(customers=("customer_id", "count"), revenue=("monetary", "sum"),
        avg_recency=("recency_days", "mean"), avg_freq=("frequency", "mean")).round(1)
s["revenue_share"] = (s.revenue / s.revenue.sum()).round(3)
s.to_csv(TAB / "rfm_rule_segments.csv"); print(s)
cust[["customer_id", "R", "F", "M", "RFM_score", "rfm_rule_segment"]].to_sql("rfm_scores", c, index=False, if_exists="replace")

# Pareto
v = cust.monetary.sort_values(ascending=False).cumsum() / cust.monetary.sum()
top20 = v.iloc[int(len(v) * .2) - 1]; print(f"top 20% customers -> {top20:.1%} of revenue")
c.commit()

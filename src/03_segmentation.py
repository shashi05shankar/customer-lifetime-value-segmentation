"""RFM-based K-Means, stability (ARI), ANOVA effect sizes, revenue profile."""
import json, numpy as np, pandas as pd, seaborn as sns
from scipy import stats
from sklearn.preprocessing import StandardScaler
from sklearn.cluster import KMeans
from sklearn.metrics import silhouette_score, adjusted_rand_score
from common import *

c = con()
cust = pd.read_sql("select * from customer_mart", c)
X = np.log1p(cust[["recency_days", "frequency", "monetary"]].to_numpy())
Xs = StandardScaler().fit_transform(X)

# --- choose k
rows = []
for k in range(2, 9):
    km = KMeans(k, n_init=20, random_state=SEED).fit(Xs)
    rows.append(dict(k=k, inertia=km.inertia_, silhouette=silhouette_score(Xs, km.labels_, sample_size=None)))
sel = pd.DataFrame(rows); sel.to_csv(TAB / "kmeans_k_selection.csv", index=False); print(sel.round(4))
fig, ax = plt.subplots(1, 2, figsize=(10, 3.5))
ax[0].plot(sel.k, sel.inertia, marker="o"); ax[0].set_title("Elbow (inertia)")
ax[1].plot(sel.k, sel.silhouette, marker="o", color="#bc4b51"); ax[1].set_title("Silhouette")
plt.tight_layout(); plt.savefig(FIG / "04_k_selection.png"); plt.close()

# k=2 is a trivial active/inactive split; require >=3 segments to be actionable
K = int(sel[sel.k >= 3].sort_values("silhouette").iloc[-1].k)
km = KMeans(K, n_init=50, random_state=SEED).fit(Xs)
sil = silhouette_score(Xs, km.labels_)

# --- stability: refit on 80% subsamples, assign everyone, compare to reference labels
rng = np.random.default_rng(SEED); aris = []
for i in range(30):
    idx = rng.choice(len(Xs), int(.8 * len(Xs)), replace=False)
    k2 = KMeans(K, n_init=10, random_state=i).fit(Xs[idx])
    aris.append(adjusted_rand_score(km.labels_, k2.predict(Xs)))
ari = float(np.mean(aris))
print(f"K={K} silhouette={sil:.3f}  stability ARI={ari:.3f} (min {min(aris):.3f})")

# --- name segments by centroid ordering (value = high frequency/monetary, low recency)
cust["cluster"] = km.labels_
prof = cust.groupby("cluster").agg(customers=("customer_id", "count"), recency=("recency_days", "median"),
        frequency=("frequency", "median"), monetary=("monetary", "median"), revenue=("monetary", "sum"))
prof["score"] = prof.monetary.rank() + prof.frequency.rank() - prof.recency.rank()
order = prof.sort_values("score", ascending=False).index
names_pool = ["Champions", "Lapsing Regulars", "New / Developing", "Lost / One-off", "Segment 5", "Segment 6", "Segment 7", "Segment 8"]
name_map = {cl: names_pool[i] for i, cl in enumerate(order)}
cust["segment"] = cust.cluster.map(name_map)
prof["segment"] = prof.index.map(name_map); prof["revenue_share"] = prof.revenue / prof.revenue.sum()
prof["customer_share"] = prof.customers / prof.customers.sum()
prof = prof.sort_values("score", ascending=False).drop(columns="score").round(3); print(prof)
prof.to_csv(TAB / "segment_profile.csv")

# --- ANOVA + eta^2 on log-RFM and on revenue
res = []
feats = {"log_recency": X[:, 0], "log_frequency": X[:, 1], "log_monetary": X[:, 2]}
for name, v in feats.items():
    g = [v[cust.cluster == k] for k in range(K)]
    F, p = stats.f_oneway(*g)
    ssb = sum(len(a) * (a.mean() - v.mean()) ** 2 for a in g); sst = ((v - v.mean()) ** 2).sum()
    res.append(dict(variable=name, F=F, p_value=p, eta_sq=ssb / sst))
for name in ["avg_order_value", "total_units"]:
    v = np.log1p(cust[name].to_numpy()); g = [v[cust.cluster == k] for k in range(K)]
    F, p = stats.f_oneway(*g)
    ssb = sum(len(a) * (a.mean() - v.mean()) ** 2 for a in g); sst = ((v - v.mean()) ** 2).sum()
    res.append(dict(variable="log_" + name, F=F, p_value=p, eta_sq=ssb / sst))
an = pd.DataFrame(res); an.to_csv(TAB / "anova_effect_sizes.csv", index=False); print(an)
kw = stats.kruskal(*[cust.monetary[cust.cluster == k] for k in range(K)])
print("Kruskal-Wallis on raw monetary:", kw)

json.dump(dict(k=K, silhouette=sil, ari_stability_mean=ari, ari_stability_min=float(min(aris)),
               eta_sq=an.set_index("variable").eta_sq.to_dict(), kruskal_monetary_p=float(kw.pvalue)),
          open(TAB / "segmentation_metrics.json", "w"), indent=1)

# --- plots
order_names = [name_map[o] for o in order]
cust["segment"] = pd.Categorical(cust.segment, order_names, ordered=True)
fig, ax = plt.subplots(1, 3, figsize=(14, 3.8))
for a, col in zip(ax, ["recency_days", "frequency", "monetary"]):
    sns.boxplot(data=cust, x="segment", y=col, ax=a, showfliers=False, hue="segment", legend=False, palette="viridis"); a.set_yscale("log"); a.tick_params(axis="x", rotation=40); a.set_xlabel("")
plt.tight_layout(); plt.savefig(FIG / "05_segment_rfm_boxplots.png"); plt.close()
rs = cust.groupby("segment", observed=True).agg(rev=("monetary", "sum"), n=("customer_id", "count"))
rs = rs / rs.sum()
rs.plot.bar(figsize=(8, 3.8), color=["#bc4b51", "#5b8e7d"]); plt.title("Share of customers vs. share of revenue"); plt.xticks(rotation=30, ha="right"); plt.xlabel("")
plt.tight_layout(); plt.savefig(FIG / "06_segment_revenue_share.png"); plt.close()
from sklearn.decomposition import PCA
P = PCA(2, random_state=SEED).fit_transform(Xs)
plt.figure(figsize=(6.5, 5)); sns.scatterplot(x=P[:, 0], y=P[:, 1], hue=cust.segment, s=8, linewidth=0, palette="viridis")
plt.title("K-Means segments (PCA of log-RFM)"); plt.tight_layout(); plt.savefig(FIG / "07_segments_pca.png"); plt.close()

cust[["customer_id", "cluster", "segment"]].astype({"segment": str}).to_sql("segments", c, index=False, if_exists="replace"); c.commit()

"""12-month CLV: BG/NBD (purchase counts) x Gamma-Gamma (order value), with a holdout evaluation.
Implemented from scratch (Fader, Hardie & Lee 2005; Fader & Hardie 2013) with scipy."""
import json, numpy as np, pandas as pd
from scipy.optimize import minimize
from scipy.special import gammaln, hyp2f1
from sklearn.metrics import r2_score
from scipy import stats
from common import *

c = con()
inv = pd.read_sql("select customer_id, invoice_date, invoice_revenue from invoice_mart", c, parse_dates=["invoice_date"])
# purchase "occasions" = distinct customer-days
day = inv.groupby(["customer_id", "invoice_date"], as_index=False).invoice_revenue.sum()

CAL_END = pd.Timestamp("2010-12-09"); HOLD_END = CAL_END + pd.Timedelta(days=364)   # 12m calibration + 12m holdout
cal = day[day.invoice_date <= CAL_END]; hold = day[(day.invoice_date > CAL_END) & (day.invoice_date <= HOLD_END)]
W = 7.0  # weekly time unit

g = cal.groupby("customer_id")
s = pd.DataFrame({"first": g.invoice_date.min(), "last": g.invoice_date.max(), "n": g.size(), "rev": g.invoice_revenue.sum()})
s["x"] = s.n - 1                                           # repeat purchases
s["t_x"] = (s["last"] - s["first"]).dt.days / W
s["T"] = (CAL_END - s["first"]).dt.days / W
s["m"] = np.where(s.x > 0, (s.rev - cal.sort_values("invoice_date").groupby("customer_id").invoice_revenue.first().reindex(s.index)) / s.x.replace(0, np.nan), np.nan)
s["m"] = s.m.where(s.m > 0)       # avg value of repeat purchases
h = hold.groupby("customer_id").agg(h_n=("invoice_date", "size"), h_rev=("invoice_revenue", "sum"))
s = s.join(h).fillna({"h_n": 0, "h_rev": 0}); print("calibration customers:", len(s))

# ---------------- BG/NBD
def bgnbd_nll(p, x, tx, T):
    r, a, al, b = np.exp(p)
    A1 = gammaln(r + x) - gammaln(r) + r * np.log(al)
    A2 = gammaln(a + b) + gammaln(b + x) - gammaln(b) - gammaln(a + b + x)
    A3 = -(r + x) * np.log(al + T)
    A4 = np.log(a) - np.log(b + np.maximum(x, 1) - 1) - (r + x) * np.log(al + tx)
    ll = A1 + A2 + np.logaddexp(A3, np.where(x > 0, A4, -np.inf))
    return -ll.sum()
x, tx, T = s.x.values, s.t_x.values, s["T"].values
fit = minimize(bgnbd_nll, np.log([.5, 1., 10., 1.]), args=(x, tx, T), method="L-BFGS-B")
r, a, alpha, b = np.exp(fit.x); print(f"BG/NBD  r={r:.3f} alpha={alpha:.3f} a={a:.3f} b={b:.3f}  converged={fit.success}")

def exp_purchases(t, x, tx, T):
    a_ = a if abs(a - 1) > 1e-6 else a + 1e-6   # formula is analytic for a<1 as well; only a==1 is singular
    h2 = hyp2f1(r + x, b + x, a_ + b + x - 1, t / (alpha + T + t))
    num = (a_ + b + x - 1) / (a_ - 1) * (1 - ((alpha + T) / (alpha + T + t)) ** (r + x) * h2)
    den = 1 + (x > 0) * (a_ / (b + np.maximum(x, 1) - 1)) * ((alpha + T) / (alpha + tx)) ** (r + x)
    return num / den
def p_alive(x, tx, T):
    return 1 / (1 + (x > 0) * (a / (b + np.maximum(x, 1) - 1)) * ((alpha + T) / (alpha + tx)) ** (r + x))

HW = 52.0   # 12 months in weeks
s["pred_n_12m"] = exp_purchases(HW, x, tx, T); s["p_alive"] = p_alive(x, tx, T)

# ---------------- Gamma-Gamma (repeat customers only)
rep = s[(s.x > 0) & s.m.notna()]
print("corr(freq, monetary) among repeaters:", round(np.corrcoef(rep.x, rep.m)[0, 1], 3), "(GG assumes ~0)")
def gg_nll(p, x, m):
    pp, q, v = np.exp(p)
    return -np.sum(gammaln(pp * x + q) - gammaln(pp * x) - gammaln(q) + q * np.log(v) + (pp * x - 1) * np.log(m)
                   + pp * x * np.log(x) - (pp * x + q) * np.log(v + x * m))
f2 = minimize(gg_nll, np.log([2., 3., 15.]), args=(rep.x.values, rep.m.values), method="L-BFGS-B")
pp, q, v = np.exp(f2.x); print(f"Gamma-Gamma p={pp:.3f} q={q:.3f} v={v:.3f}")
pop_mean = pp * v / (q - 1)
s["exp_value"] = pop_mean
mk = s.x > 0 & s.m.notna() if False else (s.x > 0) & s.m.notna()
s.loc[mk, "exp_value"] = (q - 1) / (pp * s.x[mk] + q - 1) * pop_mean + (pp * s.x[mk]) / (pp * s.x[mk] + q - 1) * s.m[mk]

# ---------------- 12-month CLV and evaluation on the holdout year
s["clv_12m"] = s.pred_n_12m * s.exp_value
eval_ = s.copy()
r2_rev = r2_score(eval_.h_rev, eval_.clv_12m)
r2_cnt = r2_score(eval_.h_n, eval_.pred_n_12m)
rho_rev = stats.spearmanr(eval_.h_rev, eval_.clv_12m).statistic
# robust view: winsorise the top 1% of holdout revenue
cap = eval_.h_rev.quantile(.99); r2_w = r2_score(eval_.h_rev.clip(upper=cap), eval_.clv_12m.clip(upper=cap))
tot_pred, tot_act = eval_.clv_12m.sum(), eval_.h_rev.sum()
print(f"Holdout R2 (CLV vs actual 12m revenue) = {r2_rev:.3f} | R2 purchase count = {r2_cnt:.3f} | Spearman = {rho_rev:.3f}")
print(f"R2 with 1%-winsorised revenue = {r2_w:.3f} | total predicted {tot_pred:,.0f} vs actual {tot_act:,.0f}")

eval_["decile"] = pd.qcut(eval_.clv_12m.rank(method="first"), 10, labels=range(1, 11))
dec = eval_.groupby("decile", observed=True).agg(pred=("clv_12m", "mean"), actual=("h_rev", "mean"), n=("clv_12m", "size")).round(1)
dec.to_csv(TAB / "clv_decile_calibration.csv"); print(dec)
fig, ax = plt.subplots(1, 2, figsize=(11, 4))
ax[0].plot(dec.index.astype(int), dec.pred, marker="o", label="predicted"); ax[0].plot(dec.index.astype(int), dec.actual, marker="s", label="actual")
ax[0].set_title("Holdout calibration by predicted-CLV decile"); ax[0].set_xlabel("decile"); ax[0].set_ylabel("mean 12m revenue (GBP)"); ax[0].legend()
ax[1].scatter(eval_.clv_12m, eval_.h_rev, s=5, alpha=.4); lim = [1, max(eval_.clv_12m.max(), eval_.h_rev.max())]
ax[1].plot(lim, lim, "r--", lw=1); ax[1].set_xscale("symlog"); ax[1].set_yscale("symlog"); ax[1].set_xlabel("predicted CLV"); ax[1].set_ylabel("actual")
ax[1].set_title(f"Predicted vs actual (R²={r2_rev:.3f})"); plt.tight_layout(); plt.savefig(FIG / "08_clv_holdout.png"); plt.close()

# ---------------- production CLV: refit on ALL data, predict next 12m (discounted 1%/month)
ALL_END = day.invoice_date.max(); gA = day.groupby("customer_id")
sa = pd.DataFrame({"first": gA.invoice_date.min(), "last": gA.invoice_date.max(), "n": gA.size()})
sa["x"] = sa.n - 1; sa["t_x"] = (sa["last"] - sa["first"]).dt.days / W; sa["T"] = (ALL_END - sa["first"]).dt.days / W
firstrev = day.sort_values("invoice_date").groupby("customer_id").invoice_revenue.first(); totrev = gA.invoice_revenue.sum()
sa["m"] = ((totrev - firstrev) / sa.x.replace(0, np.nan)).where(lambda z: z > 0)
fitA = minimize(bgnbd_nll, fit.x, args=(sa.x.values, sa.t_x.values, sa["T"].values), method="L-BFGS-B")
r, a, alpha, b = np.exp(fitA.x)
repA = sa[(sa.x > 0) & sa.m.notna()]; f2A = minimize(gg_nll, f2.x, args=(repA.x.values, repA.m.values), method="L-BFGS-B")
pp, q, v = np.exp(f2A.x); pop_mean = pp * v / (q - 1)
sa["exp_value"] = pop_mean; mk = (sa.x > 0) & sa.m.notna()
sa.loc[mk, "exp_value"] = (q - 1) / (pp * sa.x[mk] + q - 1) * pop_mean + pp * sa.x[mk] / (pp * sa.x[mk] + q - 1) * sa.m[mk]
sa["p_alive"] = p_alive(sa.x.values, sa.t_x.values, sa["T"].values)
cum = lambda w: exp_purchases(w, sa.x.values, sa.t_x.values, sa["T"].values)
sa["pred_n_12m"] = cum(52.0)
sa["clv_12m"] = sa.pred_n_12m * sa.exp_value
mon = [cum(52.0 * i / 12) - cum(52.0 * (i - 1) / 12) for i in range(1, 13)]
sa["clv_12m_disc"] = sum(mon[i - 1] * sa.exp_value / (1.01) ** i for i in range(1, 13))
out = sa.reset_index()[["customer_id", "x", "t_x", "T", "m", "p_alive", "pred_n_12m", "exp_value", "clv_12m", "clv_12m_disc"]]
seg = pd.read_sql("select customer_id, segment from segments", c); out = out.merge(seg, on="customer_id", how="left")
out.round(3).to_csv(TAB / "customer_clv_predictions.csv", index=False)
out.to_sql("customer_clv", c, index=False, if_exists="replace"); c.commit()
sg = out.groupby("segment").agg(customers=("customer_id", "count"), mean_p_alive=("p_alive", "mean"),
        mean_clv_12m=("clv_12m", "mean"), total_clv_12m=("clv_12m", "sum")).round(2)
sg["clv_share"] = (sg.total_clv_12m / sg.total_clv_12m.sum()).round(3); sg = sg.sort_values("mean_clv_12m", ascending=False)
sg.to_csv(TAB / "clv_by_segment.csv"); print(sg)
top = out.sort_values("clv_12m", ascending=False); print(f"top 10% customers hold {top.clv_12m.head(len(top)//10).sum()/top.clv_12m.sum():.1%} of predicted 12m CLV")
fig, ax = plt.subplots(figsize=(7, 3.8)); sg.mean_clv_12m.plot.bar(ax=ax, color="#2a6f97"); ax.set_ylabel("mean predicted 12m CLV (GBP)")
plt.xticks(rotation=25, ha="right"); plt.xlabel(""); plt.tight_layout(); plt.savefig(FIG / "09_clv_by_segment.png"); plt.close()

json.dump(dict(calibration_customers=int(len(s)), holdout_r2_revenue=r2_rev, holdout_r2_revenue_winsor99=r2_w,
               holdout_r2_purchase_count=r2_cnt, spearman=float(rho_rev), total_pred=float(tot_pred), total_actual=float(tot_act),
               bgnbd=dict(r=float(np.exp(fit.x[0])), a=float(np.exp(fit.x[1])), alpha=float(np.exp(fit.x[2])), b=float(np.exp(fit.x[3]))),
               gamma_gamma=dict(p=float(np.exp(f2.x[0])), q=float(np.exp(f2.x[1])), v=float(np.exp(f2.x[2])))),
          open(TAB / "clv_metrics.json", "w"), indent=1)

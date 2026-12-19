# Customer Lifetime Value & Behavioral Segmentation

End-to-end customer analytics on the **Online Retail II** dataset (UK online gift retailer, Dec 2009 – Dec 2011, 1.07M transaction lines): SQL customer marts → cohort & retention analysis → RFM → K-Means segmentation → statistical profiling → 12-month CLV forecasting with **BG/NBD + Gamma-Gamma**, validated on a true 12-month holdout.

**Skills shown:** SQL (CTEs, window functions), pandas, cohort/retention analysis, feature engineering, unsupervised learning (K-Means, silhouette, ARI stability), ANOVA & effect sizes, probabilistic modeling (BG/NBD, Gamma-Gamma, MLE), temporal validation without leakage, honest model evaluation.

## Key results

| Area | Result |
|---|---|
| Data | 1,067,371 lines → 802,904 clean lines, 36,600 orders, **5,853 customers**, £17.4M revenue |
| Concentration | Top 20% of customers = **77%** of revenue; 72% are repeat buyers |
| Segmentation | K-Means (log + standardized RFM), **K = 4**, silhouette **0.37**, refit stability ARI **0.97** (30 refits on 80% subsamples) |
| Profiling | ANOVA, all p < 0.001; η² 0.70–0.74 on log-RFM (large effects) |
| CLV model | BG/NBD + Gamma-Gamma, 12-month calibration / 12-month holdout: **R² 0.71**, Spearman 0.58, top-decile customers capture **~61%** of real revenue |

| Segment | % customers | % revenue | Median recency | Median orders |
|---|---|---|---|---|
| Champions | 20% | 73% | 17 days | 13 |
| Lapsing Regulars | 25% | 17% | 184 days | 5 |
| New / Developing | 21% | 6% | 24 days | 3 |
| Lost / One-off | 33% | 4% | 403 days | 1 |

![Segments](outputs/figures/06_segment_revenue_share.png)
![CLV holdout](outputs/figures/08_clv_holdout.png)
![Cohort retention](outputs/figures/03_cohort_retention.png)

## Pipeline

| Step | File | What it does |
|---|---|---|
| 1 | `sql/*.sql`, `src/01_build_marts.py` | Loads raw data into SQLite; builds cleaned-transaction, invoice, customer and cohort marts |
| 2 | `src/02_eda_cohort_rfm.py` | KPIs, distributions, cohort retention heatmap, RFM rules, Pareto analysis |
| 3 | `src/03_segmentation.py` | K selection, K-Means, stability (ARI), ANOVA + η², revenue profile |
| 4 | `src/04_clv.py` | BG/NBD + Gamma-Gamma implemented from scratch with SciPy; holdout evaluation; per-customer CLV |

Cleaning rules: drop missing Customer ID, cancellations (`C…` invoices), non-positive quantity/price, and non-product codes (POST, M, BANK CHARGES, …).

## Run it
```bash
pip install -r requirements.txt
# place the dataset (UCI "Online Retail II", both sheets combined) as data/online_retail_ii.parquet
python run_all.py
```
Dataset: https://archive.ics.uci.edu/dataset/502/online+retail+ii (not included in the repo). Outputs are written to `outputs/figures` and `outputs/tables`.

## Limitations (stated up front)
- **Totals are over-predicted** (~£9.4M predicted vs £6.7M actual): BG/NBD estimates very low dropout and does not model seasonality or drift. The model *ranks* customers well, but totals need recalibration.
- R² is dominated by a few large wholesale accounts; winsorising the top 1% of revenue lowers it to ~0.48.
- BG/NBD treats one-time buyers as "alive" (P(alive)=1), which overstates their survival probability.
- Gamma-Gamma assumes frequency and order value are independent (observed correlation ≈ 0.17).
- ANOVA on the same variables used for clustering is descriptive profiling, not independent validation.
- Revenue-based CLV only (no margins in the data); returns are excluded.

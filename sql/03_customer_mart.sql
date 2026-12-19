-- One row per customer: RFM + behavioural features. Snapshot = day after last transaction.
DROP TABLE IF EXISTS customer_mart;
CREATE TABLE customer_mart AS
WITH snap AS (SELECT date(MAX(invoice_date), '+1 day') AS snapshot_date FROM invoice_mart),
per_cust AS (
    SELECT
        customer_id,
        MIN(country)                               AS country,
        MIN(invoice_date)                          AS first_purchase_date,
        MAX(invoice_date)                          AS last_purchase_date,
        COUNT(DISTINCT invoice)                    AS n_invoices,
        COUNT(DISTINCT invoice_date)               AS n_purchase_days,
        SUM(invoice_revenue)                       AS total_revenue,
        SUM(n_units)                               AS total_units,
        SUM(n_lines)                               AS total_lines
    FROM invoice_mart GROUP BY customer_id
)
SELECT
    p.*,
    CAST(julianday(s.snapshot_date) - julianday(p.last_purchase_date)  AS INTEGER) AS recency_days,
    CAST(julianday(p.last_purchase_date) - julianday(p.first_purchase_date) AS INTEGER) AS tenure_days,
    p.n_invoices                                  AS frequency,
    ROUND(p.total_revenue, 2)                     AS monetary,
    ROUND(p.total_revenue * 1.0 / p.n_invoices, 2) AS avg_order_value,
    strftime('%Y-%m', p.first_purchase_date)      AS cohort_month
FROM per_cust p CROSS JOIN snap s;
CREATE UNIQUE INDEX idx_cm_cust ON customer_mart(customer_id);

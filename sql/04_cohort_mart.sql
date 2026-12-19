-- Customer-month activity with cohort index (months since first purchase).
DROP TABLE IF EXISTS cohort_activity;
CREATE TABLE cohort_activity AS
SELECT
    c.cohort_month,
    i.invoice_month,
    (CAST(substr(i.invoice_month,1,4) AS INTEGER) - CAST(substr(c.cohort_month,1,4) AS INTEGER)) * 12
      + (CAST(substr(i.invoice_month,6,2) AS INTEGER) - CAST(substr(c.cohort_month,6,2) AS INTEGER)) AS month_index,
    COUNT(DISTINCT i.customer_id) AS active_customers,
    ROUND(SUM(i.invoice_revenue),2) AS revenue
FROM invoice_mart i
JOIN customer_mart c USING (customer_id)
GROUP BY c.cohort_month, i.invoice_month;

DROP VIEW IF EXISTS monthly_kpis;
CREATE VIEW monthly_kpis AS
SELECT invoice_month,
       COUNT(DISTINCT customer_id) AS active_customers,
       COUNT(*)                    AS invoices,
       ROUND(SUM(invoice_revenue),2) AS revenue,
       ROUND(AVG(invoice_revenue),2) AS aov
FROM invoice_mart GROUP BY invoice_month ORDER BY invoice_month;

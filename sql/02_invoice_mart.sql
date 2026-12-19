-- One row per invoice.
DROP TABLE IF EXISTS invoice_mart;
CREATE TABLE invoice_mart AS
SELECT
    invoice,
    customer_id,
    MIN(invoice_ts)            AS invoice_ts,
    MIN(invoice_date)          AS invoice_date,
    MIN(invoice_month)         AS invoice_month,
    MIN(country)               AS country,
    COUNT(*)                   AS n_lines,
    SUM(quantity)              AS n_units,
    ROUND(SUM(line_revenue),2) AS invoice_revenue
FROM transactions_clean
GROUP BY invoice, customer_id;
CREATE INDEX idx_im_cust ON invoice_mart(customer_id);

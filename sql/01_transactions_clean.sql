-- Clean transaction mart: valid, customer-identified sales lines only.
DROP TABLE IF EXISTS transactions_clean;
CREATE TABLE transactions_clean AS
SELECT
    Invoice                                   AS invoice,
    StockCode                                 AS stock_code,
    Quantity                                  AS quantity,
    Price                                     AS unit_price,
    CAST(`Customer ID` AS INTEGER)            AS customer_id,
    Country                                   AS country,
    substr(InvoiceDate, 1, 19)                AS invoice_ts,
    substr(InvoiceDate, 1, 10)                AS invoice_date,
    substr(InvoiceDate, 1, 7)                 AS invoice_month,
    ROUND(Quantity * Price, 2)                AS line_revenue
FROM raw_transactions
WHERE `Customer ID` IS NOT NULL
  AND Invoice NOT LIKE 'C%'                   -- cancellations / returns
  AND Quantity > 0
  AND Price > 0
  AND StockCode NOT IN ('POST','D','M','BANK CHARGES','ADJUST','ADJUST2','AMAZONFEE','DOT','CRUK','S','B','TEST001','TEST002')
  AND StockCode NOT LIKE 'gift_%';
CREATE INDEX idx_tc_cust ON transactions_clean(customer_id);
CREATE INDEX idx_tc_date ON transactions_clean(invoice_date);

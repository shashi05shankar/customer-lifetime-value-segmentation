"""Load Online Retail II (1.07M rows) into SQLite and build SQL marts."""
import sys, json, pandas as pd
from common import *

SRC = sys.argv[1] if len(sys.argv) > 1 else ROOT / "data" / "online_retail_ii.parquet"
df = pd.read_parquet(SRC)
df["InvoiceDate"] = df["InvoiceDate"].dt.strftime("%Y-%m-%d %H:%M:%S")
df["Invoice"] = df["Invoice"].astype(str); df["StockCode"] = df["StockCode"].astype(str)
print("raw rows:", len(df))

DB.unlink(missing_ok=True)
c = con()
df.to_sql("raw_transactions", c, index=False, chunksize=100_000)
for f in sorted((ROOT / "sql").glob("*.sql")):
    print("running", f.name); c.executescript(f.read_text())
c.commit()

q = lambda s: c.execute(s).fetchone()[0]
stats = dict(raw_rows=q("select count(*) from raw_transactions"),
             clean_lines=q("select count(*) from transactions_clean"),
             invoices=q("select count(*) from invoice_mart"),
             customers=q("select count(*) from customer_mart"),
             revenue=q("select round(sum(invoice_revenue),0) from invoice_mart"),
             first_date=q("select min(invoice_date) from invoice_mart"),
             last_date=q("select max(invoice_date) from invoice_mart"))
print(stats); (TAB / "data_summary.json").write_text(json.dumps(stats, indent=1))

"""Run the full pipeline: python run_all.py [path/to/online_retail_ii.parquet]"""
import subprocess, sys
from pathlib import Path
src = Path(__file__).parent / "src"
extra = sys.argv[1:]
for i, s in enumerate(["01_build_marts.py", "02_eda_cohort_rfm.py", "03_segmentation.py", "04_clv.py"]):
    subprocess.run([sys.executable, s] + (extra if i == 0 else []), cwd=src, check=True)

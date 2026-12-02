# Rebuild every result with one command:
#     python src/run_all.py
#
# Step 1: download the data (backfill.py)
# Step 2: run the whole notebook from top to bottom
#         (the finished copy is saved as karachi_air_quality_full_run.ipynb)
# Then start the dashboard with:  python -m streamlit run app.py
#
# This can take several minutes because of the SARIMA steps.

import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
NOTEBOOK = ROOT / "notebooks" / "karachi_air_quality_full.ipynb"
EXECUTED_DIR = ROOT / "notebooks" / "executed"
EXECUTED_DIR.mkdir(parents=True, exist_ok=True)

steps = [
    [sys.executable, str(ROOT / "src" / "backfill.py")],
    [
        sys.executable, "-m", "jupyter", "nbconvert",
        "--to", "notebook",
        "--execute", str(NOTEBOOK),
        "--output", "karachi_air_quality_full_run.ipynb",
        "--output-dir", str(EXECUTED_DIR),
        "--ExecutePreprocessor.timeout=3600",
    ],
]

for step in steps:
    print("Running:", " ".join(step))
    result = subprocess.run(step, cwd=ROOT)
    if result.returncode != 0:
        print("This step failed, so I stopped. Fix the error above and run again.")
        sys.exit(1)

print("")
print("Done. Now start the dashboard with:  python -m streamlit run app.py")

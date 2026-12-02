"""Shared paths for the air-quality project.

All paths are rooted at the repository, so scripts work regardless of the
directory from which they are launched.
"""

from pathlib import Path


ROOT = Path(__file__).resolve().parent.parent
DATA_RAW = ROOT / "data" / "raw"
DATA_PROCESSED = ROOT / "data" / "processed"
RESULTS = ROOT / "results"
MODELS = ROOT / "models"

HISTORY_CSV = DATA_RAW / "karachi_aq_history.csv"
LIVE_CSV = DATA_RAW / "live_data.csv"
FORECAST_LOG_CSV = DATA_RAW / "forecast_log.csv"
CLEAN_CSV = DATA_PROCESSED / "clean_data.csv"
SPIKE_FLAGS_CSV = DATA_PROCESSED / "spike_flags.csv"
MODEL_FILE = MODELS / "model.pkl"


def ensure_project_dirs():
    """Create the writable data and artifact folders when needed."""
    for folder in (DATA_RAW, DATA_PROCESSED, RESULTS, MODELS):
        folder.mkdir(parents=True, exist_ok=True)

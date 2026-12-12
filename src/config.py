"""
Central settings for the whole project.

LEARN: Keeping paths and constants in ONE place means every script agrees on
where data lives. If you change a folder name, you change it here only.
`pathlib.Path` is the modern way to handle file paths in Python: you join
paths with `/` instead of string concatenation, and it works on Mac,
Windows and Linux alike.
"""
import os
from pathlib import Path

# Project root = the folder that contains `src/`
ROOT = Path(__file__).resolve().parents[1]

DATA_DIR = ROOT / "data"
RAW_DIR = DATA_DIR / "raw"              # untouched downloads from SBA
INTERIM_DIR = DATA_DIR / "interim"      # cleaned + labeled loans
PROCESSED_DIR = DATA_DIR / "processed"  # model-ready features

MODEL_DIR = Path(os.getenv("MODEL_DIR", ROOT / "models"))
GUIDELINES_DIR = ROOT / "docs" / "sba_guidelines"   # put SBA SOP PDFs here
VECTORSTORE_DIR = ROOT / "vectorstore"
REPORTS_DIR = ROOT / "reports"

for d in (RAW_DIR, INTERIM_DIR, PROCESSED_DIR, MODEL_DIR, REPORTS_DIR):
    d.mkdir(parents=True, exist_ok=True)

# SBA open-data portal (CKAN). The API lists every file in the dataset, so we
# never hard-code file names that change every quarter.
SBA_DATASET_API = "https://data.sba.gov/api/3/action/package_show?id=7a-504-foia"

# ---- Labels -----------------------------------------------------------------
# LoanStatus values in the FOIA files:
#   PIF    = paid in full          -> good outcome (0)
#   CHGOFF = charged off           -> default (1)
#   EXEMPT / COMMIT / CANCLD       -> outcome unknown or loan never funded -> DROP
POSITIVE_STATUS = "CHGOFF"
NEGATIVE_STATUS = "PIF"

# ---- Time-based split (by approval fiscal year) -----------------------------
# LEARN: We train on the past and test on the "future". A random split would
# let the model peek at loans from the same years it is tested on, which
# inflates AUC and is not how a bank would actually use the model.
# Recent cohorts are mostly still active (unknown outcome), so the test window
# ends a few years before today.
TRAIN_YEARS = (1991, 2010)
VALID_YEARS = (2011, 2013)
TEST_YEARS = (2014, 2017)

RANDOM_STATE = 42

MLFLOW_TRACKING_URI = os.getenv("MLFLOW_TRACKING_URI", f"file:{ROOT / 'mlruns'}")
MLFLOW_EXPERIMENT = "sba-default-risk"

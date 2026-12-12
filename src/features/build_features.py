"""
Step 3 - Feature engineering.

Run:  python -m src.features.build_features

The SAME `FeatureBuilder` is used in training AND in the API, so a loan typed
into the Streamlit form is transformed exactly like the training data.
(If training and serving compute features differently, that is called
"training/serving skew" - a classic production ML bug.)

LEARN:
- A class with `fit()` and `transform()` follows the scikit-learn pattern:
  `fit` LEARNS something from training data only (here: which category values
  are common enough to keep); `transform` APPLIES it to any data.
  Learning from test data would be leakage.
- `np.log1p(x)` = log(1 + x). Loan amounts are very skewed ($5K to $5M);
  the log squashes them so a linear model (logistic regression) can use them.
- Pandas "category" dtype stores repeated strings efficiently, and XGBoost
  can split on categories directly (`enable_categorical=True`).

LEAKAGE - columns we must NEVER use as features, because they are only known
AFTER the loan's outcome (or reveal it directly):
    loanstatus, paidinfulldate, chargeoffdate, grossChargeOffAmount,
    asofdate, firstdisbursementdate, soldsecmrktind
Also excluded: borrower name/address (identifiers, not risk drivers, and a
fairness concern).
"""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd

from src.config import INTERIM_DIR, MODEL_DIR, PROCESSED_DIR, TEST_YEARS, TRAIN_YEARS, VALID_YEARS
from src.utils.io import load_frame, save_frame

LEAKAGE_COLUMNS = {
    "loanstatus", "paidinfulldate", "chargeoffdate", "grosschargeoffamount",
    "asofdate", "firstdisbursementdate", "soldsecmrktind", "default",
}

NUMERIC_FEATURES = [
    "log_amount", "guarantee_pct", "term_months", "interest_rate",
    "log_jobs", "thirdparty_share",
]
BINARY_FEATURES = [
    "is_real_estate", "is_variable_rate", "is_franchise", "same_state_lender",
    "is_revolver", "is_504",
]
CATEGORICAL_FEATURES = [
    "naics_sector", "business_type", "business_age", "project_state",
    "subprogram", "delivery_method",
]
ALL_FEATURES = NUMERIC_FEATURES + BINARY_FEATURES + CATEGORICAL_FEATURES

# Human-readable names, used by SHAP explanations and the RAG agent
FEATURE_LABELS = {
    "log_amount": "Loan amount",
    "guarantee_pct": "SBA guaranty percentage",
    "term_months": "Loan term",
    "interest_rate": "Interest rate",
    "log_jobs": "Jobs supported",
    "thirdparty_share": "Third-party lender share (504)",
    "is_real_estate": "Real-estate-length term (20+ yrs)",
    "is_variable_rate": "Variable interest rate",
    "is_franchise": "Franchise business",
    "same_state_lender": "Lender in same state",
    "is_revolver": "Revolving line of credit",
    "is_504": "504 program",
    "naics_sector": "Industry (NAICS sector)",
    "business_type": "Legal business type",
    "business_age": "Business age / maturity",
    "project_state": "Project state",
    "subprogram": "SBA sub-program",
    "delivery_method": "Delivery method",
}


def _col(df: pd.DataFrame, name: str, default=np.nan) -> pd.Series:
    """Return a column if it exists, else a column of `default`.
    7(a) and 504 files don't share every column, so this avoids KeyErrors."""
    if name in df.columns:
        return df[name]
    return pd.Series(default, index=df.index)


def _num(df: pd.DataFrame, name: str) -> pd.Series:
    return pd.to_numeric(_col(df, name), errors="coerce")


def _clean_text(s: pd.Series) -> pd.Series:
    return s.astype("string").str.strip().str.upper().fillna("UNKNOWN").replace("", "UNKNOWN")


def _business_age(s: pd.Series) -> pd.Series:
    """Collapse SBA's long free-text business-age labels into 5 buckets."""
    s = _clean_text(s)
    out = pd.Series("UNKNOWN", index=s.index, dtype="object")
    out[s.str.contains("STARTUP|START-UP|OPEN BUSINESS", regex=True, na=False)] = "STARTUP"
    out[s.str.contains("NEW BUSINESS|2 YEARS OR LESS", regex=True, na=False)] = "NEW_LE_2Y"
    out[s.str.contains("EXISTING|MORE THAN 2", regex=True, na=False)] = "EXISTING_GT_2Y"
    out[s.str.contains("CHANGE OF OWNERSHIP", regex=False, na=False)] = "CHANGE_OF_OWNERSHIP"
    return out


def raw_to_features(df: pd.DataFrame) -> pd.DataFrame:
    """Turn raw FOIA-style columns into model features (no fitting needed)."""
    gross = _num(df, "grossapproval")
    guaranteed = _num(df, "sbaguaranteedapproval")
    third_party = _num(df, "thirdpartydollars")
    term = _num(df, "terminmonths")
    program = _clean_text(_col(df, "program_type", "7A"))

    naics = _col(df, "naicscode").astype("string").str.replace(r"\.0$", "", regex=True).str.strip()
    sector = naics.str[:2].fillna("UNKNOWN")
    sector = sector.replace({"32": "31", "33": "31", "45": "44", "49": "48"})  # NAICS ranges 31-33, 44-45, 48-49

    franchise = _clean_text(_col(df, "franchisecode")).str.replace(r"\.0$", "", regex=True)
    project_state = _clean_text(_col(df, "projectstate"))
    lender_state = _clean_text(_col(df, "bankstate")).where(
        _col(df, "bankstate").notna(), _clean_text(_col(df, "cdcstate"))
    )

    feats = pd.DataFrame(index=df.index)
    feats["log_amount"] = np.log1p(gross)
    feats["guarantee_pct"] = (guaranteed / gross).where(gross > 0)
    feats["term_months"] = term
    feats["interest_rate"] = _num(df, "initialinterestrate")
    feats["log_jobs"] = np.log1p(_num(df, "jobssupported").clip(lower=0))
    feats["thirdparty_share"] = (third_party / (third_party + gross)).where((third_party + gross) > 0)

    feats["is_real_estate"] = (term >= 240).astype("int8")
    feats["is_variable_rate"] = (_clean_text(_col(df, "fixedorvariableinterestind")) == "V").astype("int8")
    feats["is_franchise"] = (~franchise.isin(["UNKNOWN", "0", "00000", "1", "NAN"])).astype("int8")
    feats["same_state_lender"] = ((lender_state == project_state) & (project_state != "UNKNOWN")).astype("int8")
    feats["is_revolver"] = (_num(df, "revolverstatus").fillna(0) == 1).astype("int8")
    feats["is_504"] = (program == "504").astype("int8")

    feats["naics_sector"] = sector
    feats["business_type"] = _clean_text(_col(df, "businesstype"))
    feats["business_age"] = _business_age(_col(df, "businessage"))
    feats["project_state"] = project_state
    feats["subprogram"] = _clean_text(_col(df, "subpgmdesc"))
    feats["delivery_method"] = _clean_text(_col(df, "deliverymethod"))
    return feats[ALL_FEATURES]


class FeatureBuilder:
    """Learns which category values to keep (from TRAINING data only),
    then turns any raw loans into a consistent feature table."""

    def __init__(self, min_count: int = 200):
        self.min_count = min_count
        self.categories: dict[str, list[str]] = {}

    def fit(self, raw_train: pd.DataFrame) -> "FeatureBuilder":
        feats = raw_to_features(raw_train)
        for col in CATEGORICAL_FEATURES:
            counts = feats[col].value_counts()
            keep = sorted(counts[counts >= self.min_count].index.astype(str))
            self.categories[col] = keep + ["OTHER"]   # rare values get lumped together
        return self

    def transform(self, raw: pd.DataFrame) -> pd.DataFrame:
        if not self.categories:
            raise RuntimeError("Call fit() before transform().")
        feats = raw_to_features(raw)
        for col in CATEGORICAL_FEATURES:
            allowed = self.categories[col]
            vals = feats[col].astype(str).where(feats[col].astype(str).isin(allowed), "OTHER")
            feats[col] = pd.Categorical(vals, categories=allowed)
        return feats

    def save(self, path: Path) -> None:
        Path(path).write_text(json.dumps({"min_count": self.min_count, "categories": self.categories}, indent=2))

    @classmethod
    def load(cls, path: Path) -> "FeatureBuilder":
        data = json.loads(Path(path).read_text())
        fb = cls(min_count=data["min_count"])
        fb.categories = data["categories"]
        return fb


def time_split(df: pd.DataFrame) -> dict[str, pd.DataFrame]:
    fy = df["approvalfiscalyear"]
    return {
        "train": df[fy.between(*TRAIN_YEARS)],
        "valid": df[fy.between(*VALID_YEARS)],
        "test": df[fy.between(*TEST_YEARS)],
    }


def main() -> None:
    df = load_frame(INTERIM_DIR / "loans_labeled")
    leaked = [c for c in ALL_FEATURES if c in LEAKAGE_COLUMNS]
    assert not leaked, f"Leakage columns in features: {leaked}"

    splits = time_split(df)
    fb = FeatureBuilder().fit(splits["train"])
    fb.save(MODEL_DIR / "feature_builder.json")

    for name, part in splits.items():
        X = fb.transform(part)
        X["default"] = part["default"].values
        X["approvalfiscalyear"] = part["approvalfiscalyear"].values
        path = save_frame(X.reset_index(drop=True), PROCESSED_DIR / name)
        print(f"{name:5s}: {len(X):>9,} loans | default rate {X['default'].mean():.2%} -> {path.name}")


if __name__ == "__main__":
    main()

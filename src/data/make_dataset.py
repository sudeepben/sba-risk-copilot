"""
Step 2 - Combine the raw FOIA files, keep loans with a known outcome, label them.

Run:  python -m src.data.make_dataset

Output: data/interim/loans_labeled.parquet

LEARN:
- `pd.read_csv(..., encoding="latin-1", low_memory=False)`: government CSVs
  often contain non-UTF-8 characters, and low_memory=False stops pandas from
  guessing column types chunk-by-chunk (which causes "mixed type" warnings).
- `pd.concat` stacks DataFrames vertically. Columns that exist in only one
  program (e.g. SBA guarantee amount for 7(a)) become NaN for the other.
- Boolean masks: `df[df["status"].isin([...])]` keeps only matching rows.
- WHY WE DROP ACTIVE LOANS: a loan still being repaid has no outcome yet.
  Calling it "good" would teach the model that young loans never default.
"""
from pathlib import Path

import pandas as pd

from src.config import INTERIM_DIR, NEGATIVE_STATUS, POSITIVE_STATUS, RAW_DIR
from src.utils.io import save_frame


def normalize_columns(df: pd.DataFrame) -> pd.DataFrame:
    """'GrossApproval' -> 'grossapproval'. File versions differ in capitalization,
    so we lowercase everything and strip spaces/underscores."""
    df.columns = [c.strip().lower().replace(" ", "").replace("_", "") for c in df.columns]
    return df


def read_raw_files(raw_dir: Path = RAW_DIR) -> pd.DataFrame:
    frames = []
    for path in sorted(raw_dir.glob("*.csv")):
        name = path.name.lower()
        if "504" in name:
            program = "504"
        elif "7_a" in name or "7a" in name:
            program = "7A"
        else:
            print(f"  ? skipping unrecognized file {path.name}")
            continue
        print(f"  reading {path.name}")
        df = pd.read_csv(path, encoding="latin-1", low_memory=False)
        df = normalize_columns(df)
        df["program_type"] = program
        frames.append(df)
    if not frames:
        raise FileNotFoundError(f"No CSVs in {raw_dir}. Run `python -m src.data.download` first.")
    return pd.concat(frames, ignore_index=True)


def label_loans(df: pd.DataFrame) -> pd.DataFrame:
    """Keep only PIF / CHGOFF and create the target column `default` (1 = charged off)."""
    status = df["loanstatus"].astype(str).str.strip().str.upper()
    keep = status.isin([POSITIVE_STATUS, NEGATIVE_STATUS])
    out = df.loc[keep].copy()
    out["default"] = (status[keep] == POSITIVE_STATUS).astype("int8")
    return out


def parse_dates(df: pd.DataFrame) -> pd.DataFrame:
    for col in ("approvaldate", "firstdisbursementdate", "paidinfulldate", "chargeoffdate", "asofdate"):
        if col in df.columns:
            df[col] = pd.to_datetime(df[col], errors="coerce")
    if "approvalfiscalyear" in df.columns:
        df["approvalfiscalyear"] = pd.to_numeric(df["approvalfiscalyear"], errors="coerce")
    else:
        df["approvalfiscalyear"] = df["approvaldate"].dt.year
    return df


def main() -> pd.DataFrame:
    df = read_raw_files()
    print(f"Raw rows: {len(df):,}")
    print("Status counts:\n", df["loanstatus"].value_counts(dropna=False).head(10))
    df = label_loans(df)
    df = parse_dates(df)
    print(f"Labeled rows (PIF + CHGOFF): {len(df):,}")
    print(f"Default rate: {df['default'].mean():.2%}")
    print(df.groupby("program_type")["default"].agg(["count", "mean"]))
    path = save_frame(df, INTERIM_DIR / "loans_labeled")
    print(f"Saved -> {path}")
    return df


if __name__ == "__main__":
    main()

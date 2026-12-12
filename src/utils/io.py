"""
Small helpers for saving/loading DataFrames.

LEARN: Parquet is a compressed, column-based file format. A 1 GB CSV is often
~100 MB as Parquet and loads 10x faster, with column types preserved.
If `pyarrow` isn't installed we fall back to pickle so the code still runs.
"""
from pathlib import Path

import pandas as pd


def _has_pyarrow() -> bool:
    try:
        import pyarrow  # noqa: F401
        return True
    except ImportError:
        return False


def save_frame(df: pd.DataFrame, path_no_ext: Path) -> Path:
    path_no_ext = Path(path_no_ext)
    if _has_pyarrow():
        path = path_no_ext.with_suffix(".parquet")
        df.to_parquet(path, index=False)
    else:
        path = path_no_ext.with_suffix(".pkl")
        df.to_pickle(path)
    return path


def load_frame(path_no_ext: Path) -> pd.DataFrame:
    path_no_ext = Path(path_no_ext)
    for suffix, reader in ((".parquet", pd.read_parquet), (".pkl", pd.read_pickle)):
        p = path_no_ext.with_suffix(suffix)
        if p.exists():
            return reader(p)
    raise FileNotFoundError(f"No .parquet or .pkl found for {path_no_ext}")

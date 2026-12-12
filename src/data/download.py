"""
Step 1 - Download the SBA 7(a) and 504 FOIA loan files.

Run:  python -m src.data.download

LEARN:
- `requests.get(url).json()` calls a web API and turns the JSON reply into a
  Python dict. data.sba.gov runs CKAN, an open-data platform whose
  `package_show` endpoint lists every file ("resource") in a dataset.
- We stream big files to disk in chunks (`iter_content`) instead of loading
  hundreds of MB into memory at once.
- `if __name__ == "__main__":` means "only run this when the file is executed
  directly, not when another file imports it".
"""
import re
import sys

import requests

from src.config import RAW_DIR, SBA_DATASET_API


def list_csv_resources() -> list[dict]:
    """Ask the SBA portal which CSV files currently exist in the dataset."""
    resp = requests.get(SBA_DATASET_API, timeout=60)
    resp.raise_for_status()                      # crash loudly on HTTP errors
    resources = resp.json()["result"]["resources"]
    files = []
    for r in resources:
        url = r.get("url", "")
        name = r.get("name", "") or url.rsplit("/", 1)[-1]
        if url.lower().endswith(".csv") or url.lower().endswith(".xlsx"):
            files.append({"name": name, "url": url})
    return files


def safe_filename(name: str, url: str) -> str:
    """Turn 'FOIA - 7(a) (FY2010-FY2019) asof 251231' into a clean file name."""
    ext = ".xlsx" if url.lower().endswith(".xlsx") else ".csv"
    base = re.sub(r"[^A-Za-z0-9]+", "_", name).strip("_")
    return base[:120] + ("" if base.lower().endswith(ext[1:]) else ext)


def download(url: str, dest) -> None:
    with requests.get(url, stream=True, timeout=300) as r:
        r.raise_for_status()
        total = int(r.headers.get("content-length", 0))
        done = 0
        with open(dest, "wb") as f:
            for chunk in r.iter_content(chunk_size=1 << 20):   # 1 MB at a time
                f.write(chunk)
                done += len(chunk)
                if total:
                    print(f"\r  {dest.name}: {done/total:6.1%}", end="")
    print()


def main(skip_existing: bool = True) -> None:
    files = list_csv_resources()
    if not files:
        sys.exit("No files found - check https://data.sba.gov/dataset/7a-504-foia")
    print(f"Found {len(files)} files")
    for f in files:
        dest = RAW_DIR / safe_filename(f["name"], f["url"])
        if skip_existing and dest.exists() and dest.stat().st_size > 0:
            print(f"  skip (exists): {dest.name}")
            continue
        print(f"  downloading {f['name']}")
        download(f["url"], dest)
    print(f"Done. Files are in {RAW_DIR}")


if __name__ == "__main__":
    main()

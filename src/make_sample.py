"""
make_sample.py
Creates a reproducible working sample from the full Craigslist vehicles dataset.

Input : data/raw/vehicles.csv  (download from Kaggle, CC0 Public Domain)
Output: data/processed/vehicles_sample.csv

Why sample? The full file has ~426k rows; the module brief recommends 3,000-5,000.
A fixed random seed means anyone can regenerate exactly the same sample.

NOTE: This script was drafted with help from Claude (Anthropic) and reviewed/run by me.
"""
from pathlib import Path
import pandas as pd

RANDOM_STATE = 42
SAMPLE_SIZE = 5000

ROOT = Path(__file__).resolve().parents[1]
RAW = ROOT / "data" / "raw" / "vehicles.csv"
OUT = ROOT / "data" / "processed" / "vehicles_sample.csv"

# Columns dropped before anything else, with the reason for each:
#   id, url, region_url, image_url -> identifiers / links, no predictive meaning
#   VIN        -> unique identifier (also personal-ish data)
#   description -> free text; sellers often write the price in it (target leakage)
#   county     -> entirely empty in this dataset (check this in your EDA!)
DROP_COLS = ["id", "url", "region_url", "image_url", "VIN", "description", "county"]


def main() -> None:
    # Only load the columns we keep, which saves memory on a ~1.4 GB file
    header = pd.read_csv(RAW, nrows=0).columns
    keep = [c for c in header if c not in DROP_COLS]
    df = pd.read_csv(RAW, usecols=keep)
    print(f"Loaded {len(df):,} rows x {df.shape[1]} columns")

    # Rows without a target value cannot be used for supervised learning
    df = df.dropna(subset=["price"])

    # Remove exact duplicate listings (re-posts) BEFORE sampling/splitting,
    # otherwise the same car could appear in both train and test sets
    before = len(df)
    df = df.drop_duplicates()
    print(f"Removed {before - len(df):,} duplicate rows")

    # Simple random sample. Outliers (price = 0, extreme odometer etc.) are
    # deliberately KEPT here so they can be found and handled in the EDA.
    sample = df.sample(n=SAMPLE_SIZE, random_state=RANDOM_STATE)

    OUT.parent.mkdir(parents=True, exist_ok=True)
    sample.to_csv(OUT, index=False)
    print(f"Saved {len(sample):,} rows to {OUT}")


if __name__ == "__main__":
    main()

"""
Data Cleaning Module
====================
Per-stock data cleaning: sort by date, remove duplicates, forward-fill
missing values (causal only — no look-ahead).
Usage:
    from src.data.clean_data import clean_all_stocks
    clean_all_stocks()
"""
import os
import logging
import pandas as pd
from tqdm import tqdm
from src.data.ticker_list import NIFTY50_NAMES
logger = logging.getLogger(__name__)
def clean_single_stock(filepath: str) -> pd.DataFrame | None:
    """
    Clean a single stock's OHLCV CSV file.
    Steps:
    1. Load CSV and parse Date index.
    2. Sort by date (ascending).
    3. Remove duplicate dates (keep first occurrence).
    4. Forward-fill missing values (causal — no future data used).
    5. Drop any remaining rows with NaN (only at the very start if no prior data).
    Parameters
    ----------
    filepath : str
        Path to the raw CSV file.
    Returns
    -------
    pd.DataFrame or None
        Cleaned DataFrame, or None if file is missing/empty.
    """
    if not os.path.exists(filepath):
        logger.warning(f"⚠️  File not found: {filepath}")
        return None
    try:
        df = pd.read_csv(filepath, index_col="Date", parse_dates=True)
        if df.empty:
            logger.warning(f"⚠️  Empty file: {filepath}")
            return None
        original_len = len(df)
        df = df.sort_index(ascending=True)
        duplicates = df.index.duplicated(keep="first")
        num_duplicates = duplicates.sum()
        if num_duplicates > 0:
            logger.info(f"  Removed {num_duplicates} duplicate date(s)")
            df = df[~duplicates]
        num_nans_before = df.isna().sum().sum()
        df = df.ffill()
        num_nans_after = df.isna().sum().sum()
        if num_nans_before > 0:
            logger.info(
                f"  Forward-filled {num_nans_before - num_nans_after} NaN values"
            )
        if df.isna().any().any():
            rows_before = len(df)
            df = df.dropna()
            dropped = rows_before - len(df)
            logger.info(f"  Dropped {dropped} leading rows with unfillable NaN")
        if "Volume" in df.columns:
            df["Volume"] = df["Volume"].clip(lower=0)
        logger.info(
            f"  Cleaned: {original_len} → {len(df)} rows "
            f"({original_len - len(df)} removed)"
        )
        return df
    except Exception as e:
        logger.error(f"❌ Error cleaning {filepath}: {e}")
        return None
def clean_all_stocks(
    input_dir: str = "data/raw",
    output_dir: str = "data/raw",
) -> dict:
    """
    Clean all stock CSVs in the input directory.
    By default, cleaned files overwrite the raw files in data/raw/
    (since the raw download → clean is a one-way pipeline).
    Parameters
    ----------
    input_dir : str
        Directory containing raw per-stock CSVs.
    output_dir : str
        Directory to save cleaned CSVs (can be same as input_dir).
    Returns
    -------
    dict
        Mapping of stock name → cleaned DataFrame (or None for failures).
    """
    os.makedirs(output_dir, exist_ok=True)
    results = {}
    success_count = 0
    fail_count = 0
    print(f"\n{'='*60}")
    print(f"  Cleaning NIFTY 50 Stock Data")
    print(f"  Source: {input_dir}/")
    print(f"  Output: {output_dir}/")
    print(f"{'='*60}\n")
    for name in tqdm(NIFTY50_NAMES, desc="Cleaning stocks", unit="stock"):
        input_path = os.path.join(input_dir, f"{name}.csv")
        output_path = os.path.join(output_dir, f"{name}.csv")
        logger.info(f"Cleaning {name}...")
        df = clean_single_stock(input_path)
        if df is not None:
            df.to_csv(output_path)
            results[name] = df
            success_count += 1
        else:
            results[name] = None
            fail_count += 1
    print(f"\n{'='*60}")
    print(f"  Cleaning Complete!")
    print(f"  ✅ Success: {success_count}/{len(NIFTY50_NAMES)}")
    if fail_count > 0:
        print(f"  ❌ Failed:  {fail_count}/{len(NIFTY50_NAMES)}")
    print(f"{'='*60}\n")
    return results
if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO, format="%(levelname)s: %(message)s")
    clean_all_stocks()

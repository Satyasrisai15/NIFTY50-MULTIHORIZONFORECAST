"""
Data Download Module
====================
Downloads OHLCV data for all 50 NIFTY constituent stocks from Yahoo Finance
using yfinance. Saves each stock as a separate CSV in data/raw/.
Usage:
    from src.data.download_data import download_all_stocks
    download_all_stocks()
"""
import os
import time
import logging
import pandas as pd
import yfinance as yf
from tqdm import tqdm
from src.data.ticker_list import NIFTY50_TICKERS, NIFTY50_NAMES
logger = logging.getLogger(__name__)
def download_single_stock(
    ticker: str,
    start_date: str = "2005-01-01",
    end_date: str = "2025-01-01",
    output_dir: str = "data/raw",
) -> pd.DataFrame | None:
    """
    Download OHLCV data for a single stock from Yahoo Finance.
    Parameters
    ----------
    ticker : str
        Yahoo Finance ticker symbol (e.g., 'RELIANCE.NS').
    start_date : str
        Start date in 'YYYY-MM-DD' format.
    end_date : str
        End date in 'YYYY-MM-DD' format.
    output_dir : str
        Directory to save the CSV file.
    Returns
    -------
    pd.DataFrame or None
        Downloaded OHLCV DataFrame, or None if download failed.
    """
    try:
        logger.info(f"Downloading {ticker} ({start_date} → {end_date})...")
        df = yf.download(
            ticker,
            start=start_date,
            end=end_date,
            progress=False,
            auto_adjust=True,  
        )
        if df is None or df.empty:
            logger.warning(f"⚠️  No data returned for {ticker}. Skipping.")
            return None
        if isinstance(df.columns, pd.MultiIndex):
            df.columns = df.columns.get_level_values(0)
        expected_cols = ["Open", "High", "Low", "Close", "Volume"]
        missing = [c for c in expected_cols if c not in df.columns]
        if missing:
            logger.warning(f"⚠️  {ticker}: Missing columns {missing}. Skipping.")
            return None
        df = df[expected_cols].copy()
        df.index.name = "Date"
        df = df.sort_index()
        clean_name = ticker.replace(".NS", "")
        output_path = os.path.join(output_dir, f"{clean_name}.csv")
        df.to_csv(output_path)
        logger.info(f"✅ {ticker}: {len(df)} rows saved → {output_path}")
        return df
    except Exception as e:
        logger.error(f"❌ Failed to download {ticker}: {e}")
        return None
def download_all_stocks(
    start_date: str = "2005-01-01",
    end_date: str = "2025-01-01",
    output_dir: str = "data/raw",
    delay: float = 0.5,
) -> dict:
    """
    Download OHLCV data for all 50 NIFTY stocks.
    Parameters
    ----------
    start_date : str
        Start date for data download.
    end_date : str
        End date for data download.
    output_dir : str
        Directory where per-stock CSVs are saved.
    delay : float
        Seconds to wait between downloads (rate limiting).
    Returns
    -------
    dict
        Dictionary mapping ticker names to their DataFrames (or None for failures).
    """
    os.makedirs(output_dir, exist_ok=True)
    results = {}
    success_count = 0
    fail_count = 0
    print(f"\n{'='*60}")
    print(f"  NIFTY 50 Data Download")
    print(f"  Period: {start_date} → {end_date}")
    print(f"  Output: {output_dir}/")
    print(f"{'='*60}\n")
    for ticker in tqdm(NIFTY50_TICKERS, desc="Downloading stocks", unit="stock"):
        clean_name = ticker.replace(".NS", "")
        df = download_single_stock(ticker, start_date, end_date, output_dir)
        results[clean_name] = df
        if df is not None:
            success_count += 1
        else:
            fail_count += 1
        time.sleep(delay)
    print(f"\n{'='*60}")
    print(f"  Download Complete!")
    print(f"  ✅ Success: {success_count}/{len(NIFTY50_TICKERS)}")
    if fail_count > 0:
        print(f"  ❌ Failed:  {fail_count}/{len(NIFTY50_TICKERS)}")
    print(f"{'='*60}\n")
    return results
if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO, format="%(levelname)s: %(message)s")
    download_all_stocks()

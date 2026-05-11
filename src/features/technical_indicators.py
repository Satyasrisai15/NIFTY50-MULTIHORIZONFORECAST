"""
Causal Technical Indicators
============================
Computes strictly causal technical indicators for stock OHLCV data.
All indicators use only trailing (past) data — NO centered windows,
NO future shifts, NO look-ahead bias.
Indicators computed:
    - Daily Return (pct_change)
    - RSI(14)       — Relative Strength Index
    - MACD          — Moving Average Convergence Divergence
    - MACD Signal   — 9-period EMA of MACD
    - MACD Histogram— MACD minus Signal
    - SMA(20)       — Simple Moving Average
    - EMA(20)       — Exponential Moving Average
    - Volatility(20)— Rolling standard deviation of returns
Warm-up NaN Periods:
    - RSI: 14 rows
    - MACD Signal: 33 rows (26 for slow EMA + 9 for signal - 2 overlap)
    - SMA(20): 20 rows
    - Volatility(20): 20 rows
    - Max warm-up: 33 rows (governed by MACD Signal)
"""
import logging
import pandas as pd
import numpy as np
logger = logging.getLogger(__name__)
WARMUP_ROWS = 33
def compute_daily_return(df: pd.DataFrame) -> pd.Series:
    """
    Compute daily percentage return from Close prices.
    Causal: only uses current and previous day's close.
    Produces 1 initial NaN.
    """
    return df["Close"].pct_change()
def compute_rsi(df: pd.DataFrame, period: int = 14) -> pd.Series:
    """
    Compute Relative Strength Index (RSI) using simple rolling average.
    Causal implementation:
        - Uses rolling(window=period, min_periods=period) to ensure
          no partial-window calculations.
        - Produces `period` initial NaN values.
    Parameters
    ----------
    period : int
        RSI lookback period (default: 14).
    """
    delta = df["Close"].diff()
    gain = delta.clip(lower=0)
    loss = -delta.clip(upper=0)
    avg_gain = gain.rolling(window=period, min_periods=period).mean()
    avg_loss = loss.rolling(window=period, min_periods=period).mean()
    rs = avg_gain / avg_loss
    rsi = 100 - (100 / (1 + rs))
    return rsi
def compute_macd(
    df: pd.DataFrame,
    fast_period: int = 12,
    slow_period: int = 26,
    signal_period: int = 9,
) -> tuple[pd.Series, pd.Series, pd.Series]:
    """
    Compute MACD, Signal line, and Histogram.
    Causal implementation:
        - Uses ewm(span=..., adjust=False) for exponential moving averages.
        - adjust=False ensures each EMA value depends only on past data.
        - MACD = EMA(fast) - EMA(slow)
        - Signal = EMA(MACD, signal_period)
        - Histogram = MACD - Signal
    Returns
    -------
    tuple of (macd, signal, histogram) Series
    """
    ema_fast = df["Close"].ewm(span=fast_period, adjust=False).mean()
    ema_slow = df["Close"].ewm(span=slow_period, adjust=False).mean()
    macd = ema_fast - ema_slow
    signal = macd.ewm(span=signal_period, adjust=False).mean()
    histogram = macd - signal
    return macd, signal, histogram
def compute_sma(df: pd.DataFrame, period: int = 20) -> pd.Series:
    """
    Compute Simple Moving Average.
    Causal: rolling(window=period, min_periods=period) — no partial windows.
    Produces `period` initial NaN values.
    """
    return df["Close"].rolling(window=period, min_periods=period).mean()
def compute_ema(df: pd.DataFrame, period: int = 20) -> pd.Series:
    """
    Compute Exponential Moving Average.
    Causal: ewm(span=period, adjust=False) uses only past data.
    Starts from day 1, but stabilizes after ~period days.
    """
    return df["Close"].ewm(span=period, adjust=False).mean()
def compute_volatility(returns: pd.Series, period: int = 20) -> pd.Series:
    """
    Compute rolling volatility (standard deviation of returns).
    Causal: rolling(window=period, min_periods=period).
    Produces `period` initial NaN values.
    """
    return returns.rolling(window=period, min_periods=period).std()
def compute_all_features(df: pd.DataFrame, drop_warmup: bool = True) -> pd.DataFrame:
    """
    Compute all technical indicators and assemble the full feature DataFrame.
    Parameters
    ----------
    df : pd.DataFrame
        Raw OHLCV DataFrame with columns: Open, High, Low, Close, Volume.
        Must have a DatetimeIndex.
    drop_warmup : bool
        If True, drops the first WARMUP_ROWS rows to remove NaN warm-up period.
    Returns
    -------
    pd.DataFrame
        Feature DataFrame with all OHLCV + indicator columns.
        Columns: Open, High, Low, Close, Volume, Daily_Return, RSI_14,
                 MACD, MACD_Signal, MACD_Histogram, SMA_20, EMA_20, Volatility_20
    """
    features = df[["Open", "High", "Low", "Close", "Volume"]].copy()
    features["Daily_Return"] = compute_daily_return(df)
    features["RSI_14"] = compute_rsi(df, period=14)
    macd, signal, histogram = compute_macd(df)
    features["MACD"] = macd
    features["MACD_Signal"] = signal
    features["MACD_Histogram"] = histogram
    features["SMA_20"] = compute_sma(df, period=20)
    features["EMA_20"] = compute_ema(df, period=20)
    features["Volatility_20"] = compute_volatility(features["Daily_Return"], period=20)
    if drop_warmup:
        rows_before = len(features)
        features = features.iloc[WARMUP_ROWS:]
        features = features.dropna()
        rows_after = len(features)
        logger.info(
            f"  Warm-up dropped: {rows_before - rows_after} rows "
            f"(first {WARMUP_ROWS} + {rows_before - WARMUP_ROWS - rows_after} residual NaN)"
        )
    return features
def build_feature_store(
    input_dir: str = "data/raw",
    output_dir: str = "data/processed",
    drop_warmup: bool = True,
) -> dict:
    """
    Process all stock CSVs and save feature parquets.
    Task 9: Save each stock's feature DataFrame to data/processed/{TICKER}.parquet
    Parameters
    ----------
    input_dir : str
        Directory containing cleaned per-stock CSVs.
    output_dir : str
        Directory to save feature parquet files.
    drop_warmup : bool
        If True, drops warm-up NaN rows from each stock.
    Returns
    -------
    dict
        Mapping of stock name → feature DataFrame (or None for failures).
    """
    import os
    from tqdm import tqdm
    from src.data.ticker_list import NIFTY50_NAMES
    os.makedirs(output_dir, exist_ok=True)
    results = {}
    success_count = 0
    fail_count = 0
    print(f"\n{'='*60}")
    print(f"  Building Feature Store")
    print(f"  Source: {input_dir}/")
    print(f"  Output: {output_dir}/ (parquet)")
    print(f"{'='*60}\n")
    for name in tqdm(NIFTY50_NAMES, desc="Computing features", unit="stock"):
        csv_path = os.path.join(input_dir, f"{name}.csv")
        if not os.path.exists(csv_path):
            logger.warning(f"⚠️  CSV not found for {name}: {csv_path}")
            results[name] = None
            fail_count += 1
            continue
        try:
            df = pd.read_csv(csv_path, index_col="Date", parse_dates=True)
            features = compute_all_features(df, drop_warmup=drop_warmup)
            parquet_path = os.path.join(output_dir, f"{name}.parquet")
            features.to_parquet(parquet_path, engine="pyarrow")
            results[name] = features
            success_count += 1
            logger.info(f"✅ {name}: {len(features)} rows → {parquet_path}")
        except Exception as e:
            logger.error(f"❌ Failed to process {name}: {e}")
            results[name] = None
            fail_count += 1
    print(f"\n{'='*60}")
    print(f"  Feature Store Built!")
    print(f"  ✅ Success: {success_count}/{len(NIFTY50_NAMES)}")
    if fail_count > 0:
        print(f"  ❌ Failed:  {fail_count}/{len(NIFTY50_NAMES)}")
    print(f"  Features per stock: 13 columns")
    print(f"  Warm-up rows dropped: first {WARMUP_ROWS} per stock")
    print(f"{'='*60}\n")
    return results
if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO, format="%(levelname)s: %(message)s")
    build_feature_store()

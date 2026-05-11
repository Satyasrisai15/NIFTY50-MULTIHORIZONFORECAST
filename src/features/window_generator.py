"""
Window Generator & PyTorch Dataset
====================================
Creates sliding windows of shape (T=180, F) from feature DataFrames,
with multi-horizon regression targets (3M, 6M, 1Y returns).
Strict temporal rules:
    - Window covers [t - T + 1, t] (180 trading days of features)
    - Target returns start AFTER the window ends:
        y_3m  = (close[t+60]  - close[t]) / close[t]
        y_6m  = (close[t+120] - close[t]) / close[t]
        y_1y  = (close[t+252] - close[t]) / close[t]
    - window_end_date < target_start_date is enforced
Usage:
    from src.features.window_generator import StockDataset, create_dataloader
"""
import logging
import numpy as np
import pandas as pd
import torch
from torch.utils.data import Dataset, DataLoader
logger = logging.getLogger(__name__)
HORIZON_3M = 60    
HORIZON_6M = 120   
HORIZON_1Y = 252   
DEFAULT_WINDOW_SIZE = 180
def create_windows_and_targets(
    df: pd.DataFrame,
    window_size: int = DEFAULT_WINDOW_SIZE,
    feature_columns: list[str] | None = None,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """
    Generate sliding windows and multi-horizon regression targets.
    Parameters
    ----------
    df : pd.DataFrame
        Feature DataFrame with DatetimeIndex. Must contain 'Close' column.
    window_size : int
        Number of trading days in each input window (default: 180).
    feature_columns : list[str] or None
        Columns to use as features. If None, uses all columns.
    Returns
    -------
    X : np.ndarray, shape (N, window_size, num_features)
        Input feature windows.
    y : np.ndarray, shape (N, 3)
        Multi-horizon targets: [return_3m, return_6m, return_1y].
    dates : np.ndarray
        Window-end dates for each sample (for temporal tracking).
    """
    if feature_columns is None:
        feature_columns = df.columns.tolist()
    if "Close" not in df.columns:
        raise ValueError("DataFrame must contain 'Close' column for target computation.")
    close_prices = df["Close"].values
    feature_data = df[feature_columns].values
    date_index = df.index
    n_rows = len(df)
    max_horizon = HORIZON_1Y  
    min_required = window_size + max_horizon
    if n_rows < min_required:
        logger.warning(
            f"  Insufficient data: {n_rows} rows < {min_required} required. "
            f"No windows can be created."
        )
        return np.array([]), np.array([]), np.array([])
    windows = []
    targets = []
    dates = []
    max_start = n_rows - window_size - max_horizon
    for i in range(max_start + 1):
        window_end_idx = i + window_size - 1
        target_base_idx = window_end_idx  
        idx_3m = target_base_idx + HORIZON_3M
        idx_6m = target_base_idx + HORIZON_6M
        idx_1y = target_base_idx + HORIZON_1Y
        if idx_1y >= n_rows:
            break
        window = feature_data[i : i + window_size]
        close_at_end = close_prices[target_base_idx]
        if close_at_end == 0 or np.isnan(close_at_end):
            continue  
        return_3m = (close_prices[idx_3m] - close_at_end) / close_at_end
        return_6m = (close_prices[idx_6m] - close_at_end) / close_at_end
        return_1y = (close_prices[idx_1y] - close_at_end) / close_at_end
        if np.isnan(return_3m) or np.isnan(return_6m) or np.isnan(return_1y):
            continue
        windows.append(window)
        targets.append([return_3m, return_6m, return_1y])
        dates.append(date_index[window_end_idx])
    if len(windows) == 0:
        logger.warning("  No valid windows created.")
        return np.array([]), np.array([]), np.array([])
    X = np.array(windows, dtype=np.float32)
    y = np.array(targets, dtype=np.float32)
    dates = np.array(dates)
    logger.info(
        f"  Created {len(X)} windows | shape: ({window_size}, {X.shape[2]}) | "
        f"Date range: {dates[0]} → {dates[-1]}"
    )
    return X, y, dates
class StockDataset(Dataset):
    """
    PyTorch Dataset for stock prediction.
    Task 11: Wraps windowed feature arrays (X) and multi-horizon
    regression targets (y) into a PyTorch-compatible Dataset.
    Parameters
    ----------
    X : np.ndarray, shape (N, T, F)
        Input feature windows.
    y : np.ndarray, shape (N, 3)
        Multi-horizon targets: [return_3m, return_6m, return_1y].
    dates : np.ndarray, optional
        Window-end dates (for walk-forward splitting).
    """
    def __init__(self, X: np.ndarray, y: np.ndarray, dates: np.ndarray | None = None):
        self.X = torch.FloatTensor(X)
        self.y = torch.FloatTensor(y)
        self.dates = dates
    def __len__(self) -> int:
        return len(self.X)
    def __getitem__(self, idx: int) -> tuple[torch.Tensor, torch.Tensor]:
        return self.X[idx], self.y[idx]
    @property
    def num_features(self) -> int:
        """Number of features (F dimension)."""
        return self.X.shape[2]
    @property
    def window_size(self) -> int:
        """Window length (T dimension)."""
        return self.X.shape[1]
def create_dataloader(
    dataset: StockDataset,
    batch_size: int = 32,
    shuffle: bool = True,
    num_workers: int = 0,
    pin_memory: bool = True,
) -> DataLoader:
    """
    Task 12: Create a PyTorch DataLoader from a StockDataset.
    Parameters
    ----------
    dataset : StockDataset
        The dataset to load from.
    batch_size : int
        Batch size (default: 32).
    shuffle : bool
        Whether to shuffle data. Should be True for training, False for eval.
    num_workers : int
        Number of data loading workers. 0 for Colab compatibility.
    pin_memory : bool
        Pin memory for GPU transfer speedup.
    Returns
    -------
    DataLoader
        Configured PyTorch DataLoader.
    """
    return DataLoader(
        dataset,
        batch_size=batch_size,
        shuffle=shuffle,
        num_workers=num_workers,
        pin_memory=pin_memory,
        drop_last=False,
    )
def load_stock_dataset(
    ticker_name: str,
    data_dir: str = "data/processed",
    window_size: int = DEFAULT_WINDOW_SIZE,
    feature_columns: list[str] | None = None,
) -> StockDataset | None:
    """
    Convenience function: Load a stock's parquet and create a StockDataset.
    Parameters
    ----------
    ticker_name : str
        Stock name (e.g., 'RELIANCE').
    data_dir : str
        Directory with feature parquets.
    window_size : int
        Window size for sliding windows.
    feature_columns : list[str] or None
        Feature columns to include. None = all.
    Returns
    -------
    StockDataset or None
        Ready-to-use dataset, or None if loading fails.
    """
    import os
    parquet_path = os.path.join(data_dir, f"{ticker_name}.parquet")
    if not os.path.exists(parquet_path):
        logger.error(f"Parquet file not found: {parquet_path}")
        return None
    try:
        df = pd.read_parquet(parquet_path)
        X, y, dates = create_windows_and_targets(df, window_size, feature_columns)
        if len(X) == 0:
            logger.warning(f"No valid windows for {ticker_name}")
            return None
        return StockDataset(X, y, dates)
    except Exception as e:
        logger.error(f"Failed to load dataset for {ticker_name}: {e}")
        return None

"""
Evaluation Module: Walk-Forward Validation & Metrics
=====================================================
Implements walk-forward (rolling window) train/test splitting
with strict train-only scaler fitting, plus per-horizon metrics.
Walk-Forward Strategy:
    Fold 1: Train 2005-2015, Test 2016
    Fold 2: Train 2006-2016, Test 2017
    ...
This ensures no future data leaks into training.
Usage:
    from src.evaluation.evaluate import WalkForwardSplitter, compute_metrics
"""
import logging
from typing import Generator
import numpy as np
import pandas as pd
from sklearn.preprocessing import StandardScaler
logger = logging.getLogger(__name__)
class WalkForwardSplitter:
    """
    Walk-Forward (Rolling Window) Train/Test Splitter.
    Creates chronologically ordered folds where:
    - Training data spans `train_years` of data.
    - Test data spans `test_years` of data.
    - Folds roll forward by `test_years` each step.
    - Scaler is fit ONLY on training data per fold.
    Parameters
    ----------
    train_years : int
        Number of years for the training window.
    test_years : int
        Number of years for the test window.
    min_train_samples : int
        Minimum number of training samples required per fold.
    """
    def __init__(
        self,
        train_years: int = 10,
        test_years: int = 1,
        min_train_samples: int = 500,
    ):
        self.train_years = train_years
        self.test_years = test_years
        self.min_train_samples = min_train_samples
    def split(
        self,
        X: np.ndarray,
        y: np.ndarray,
        dates: np.ndarray,
    ) -> Generator[dict, None, None]:
        """
        Generate walk-forward train/test splits.
        Parameters
        ----------
        X : np.ndarray, shape (N, T, F)
            Feature windows.
        y : np.ndarray, shape (N, 3)
            Multi-horizon targets.
        dates : np.ndarray
            Window-end dates for temporal splitting.
        Yields
        ------
        dict
            Dictionary with keys:
            - fold: int
            - X_train, y_train: training data (scaled)
            - X_test, y_test: test data (scaled with train-fit scaler)
            - dates_train, dates_test: corresponding dates
            - scaler: the fitted StandardScaler
            - train_start, train_end, test_start, test_end: date boundaries
        """
        dates_pd = pd.DatetimeIndex(dates)
        min_date = dates_pd.min()
        max_date = dates_pd.max()
        fold = 0
        train_start_year = min_date.year
        while True:
            train_start = pd.Timestamp(f"{train_start_year}-01-01")
            train_end = pd.Timestamp(f"{train_start_year + self.train_years}-01-01")
            test_start = train_end
            test_end = pd.Timestamp(f"{train_start_year + self.train_years + self.test_years}-01-01")
            if test_end > max_date + pd.Timedelta(days=365):
                break
            train_mask = (dates_pd >= train_start) & (dates_pd < train_end)
            test_mask = (dates_pd >= test_start) & (dates_pd < test_end)
            X_train, y_train = X[train_mask], y[train_mask]
            X_test, y_test = X[test_mask], y[test_mask]
            dates_train, dates_test = dates[train_mask], dates[test_mask]
            if len(X_train) < self.min_train_samples:
                logger.warning(
                    f"  Fold {fold}: Skipping — only {len(X_train)} training samples "
                    f"(need {self.min_train_samples})"
                )
                train_start_year += self.test_years
                continue
            if len(X_test) == 0:
                logger.warning(f"  Fold {fold}: Skipping — no test samples")
                train_start_year += self.test_years
                continue
            n_train, T, F = X_train.shape
            n_test = X_test.shape[0]
            scaler = StandardScaler()
            X_train_flat = X_train.reshape(-1, F)
            scaler.fit(X_train_flat)  
            X_train_scaled = scaler.transform(X_train_flat).reshape(n_train, T, F)
            X_test_flat = X_test.reshape(-1, F)
            X_test_scaled = scaler.transform(X_test_flat).reshape(n_test, T, F)
            logger.info(
                f"  Fold {fold}: Train {train_start.year}-{train_end.year} "
                f"({len(X_train)} samples) | Test {test_start.year}-{test_end.year} "
                f"({len(X_test)} samples)"
            )
            yield {
                "fold": fold,
                "X_train": X_train_scaled,
                "y_train": y_train,
                "X_test": X_test_scaled,
                "y_test": y_test,
                "dates_train": dates_train,
                "dates_test": dates_test,
                "scaler": scaler,
                "train_start": train_start,
                "train_end": train_end,
                "test_start": test_start,
                "test_end": test_end,
            }
            fold += 1
            train_start_year += self.test_years
def compute_metrics(
    predictions: np.ndarray,
    actuals: np.ndarray,
) -> dict:
    """
    Compute per-horizon regression and directional metrics.
    Parameters
    ----------
    predictions : np.ndarray, shape (N, 3)
        Predicted returns [3M, 6M, 1Y].
    actuals : np.ndarray, shape (N, 3)
        Actual returns [3M, 6M, 1Y].
    Returns
    -------
    dict
        Dictionary with per-horizon metrics:
        - rmse_3m, rmse_6m, rmse_1y
        - mae_3m, mae_6m, mae_1y
        - dir_accuracy_3m, dir_accuracy_6m, dir_accuracy_1y
        - precision_3m, recall_3m, etc.
    """
    horizon_names = ["3m", "6m", "1y"]
    metrics = {}
    for i, name in enumerate(horizon_names):
        pred = predictions[:, i]
        actual = actuals[:, i]
        rmse = np.sqrt(np.mean((pred - actual) ** 2))
        mae = np.mean(np.abs(pred - actual))
        pred_direction = (pred > 0).astype(int)
        actual_direction = (actual > 0).astype(int)
        dir_acc = np.mean(pred_direction == actual_direction)
        true_up = (actual_direction == 1)
        pred_up = (pred_direction == 1)
        tp = np.sum(true_up & pred_up)
        fp = np.sum(~true_up & pred_up)
        fn = np.sum(true_up & ~pred_up)
        precision = tp / (tp + fp) if (tp + fp) > 0 else 0.0
        recall = tp / (tp + fn) if (tp + fn) > 0 else 0.0
        metrics[f"rmse_{name}"] = float(rmse)
        metrics[f"mae_{name}"] = float(mae)
        metrics[f"dir_accuracy_{name}"] = float(dir_acc)
        metrics[f"precision_{name}"] = float(precision)
        metrics[f"recall_{name}"] = float(recall)
    return metrics

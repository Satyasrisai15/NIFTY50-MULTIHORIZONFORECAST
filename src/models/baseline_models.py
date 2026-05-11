"""
Baseline Models
================
Simple baseline predictors for benchmarking against the hybrid model.
Baselines:
    1. NaivePredictor   — Predicts the mean training return for all test samples.
    2. LogisticBaseline  — Logistic Regression on flattened features (direction only).
    3. RandomForestBaseline — Random Forest Regressor on flattened features.
All baselines are designed to work with the same windowed data format
as the hybrid model: X shape (N, T, F), y shape (N, 3).
"""
import logging
import numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestRegressor
from sklearn.preprocessing import StandardScaler
logger = logging.getLogger(__name__)
class NaivePredictor:
    """
    Naive baseline: predicts the mean return from training data.
    For each horizon (3M, 6M, 1Y), the prediction is simply the
    average training return for that horizon.
    """
    def __init__(self):
        self.mean_returns = None
    def fit(self, X_train: np.ndarray, y_train: np.ndarray):
        """
        Compute mean returns from training targets.
        Parameters
        ----------
        X_train : np.ndarray, shape (N, T, F)
            Training features (unused, kept for API consistency).
        y_train : np.ndarray, shape (N, 3)
            Training targets [return_3m, return_6m, return_1y].
        """
        self.mean_returns = y_train.mean(axis=0)  
        logger.info(f"  Naive baseline fitted. Mean returns: {self.mean_returns}")
        return self
    def predict(self, X_test: np.ndarray) -> np.ndarray:
        """
        Predict mean returns for all test samples.
        Returns
        -------
        np.ndarray, shape (N, 3)
        """
        n = X_test.shape[0]
        return np.tile(self.mean_returns, (n, 1))  
class LogisticBaseline:
    """
    Logistic Regression baseline for directional prediction.
    Flattens the (T, F) window into a single feature vector, then
    predicts UP/DOWN direction for each horizon independently.
    Returns directional predictions (0/1) and pseudo-returns
    (positive/negative mean based on predicted direction).
    """
    def __init__(self, max_iter: int = 1000, C: float = 1.0):
        self.models = {}  
        self.scalers = {}
        self.mean_returns = {}  
        self.max_iter = max_iter
        self.C = C
        self.horizon_names = ["3M", "6M", "1Y"]
    def fit(self, X_train: np.ndarray, y_train: np.ndarray):
        """
        Fit one Logistic Regression per horizon.
        Parameters
        ----------
        X_train : np.ndarray, shape (N, T, F)
        y_train : np.ndarray, shape (N, 3)
        """
        X_train_flat = X_train.reshape(X_train.shape[0], -1)
        for i, name in enumerate(self.horizon_names):
            y_direction = (y_train[:, i] > 0).astype(int)
            scaler = StandardScaler()
            X_scaled = scaler.fit_transform(X_train_flat)
            model = LogisticRegression(
                max_iter=self.max_iter, C=self.C, solver="lbfgs"
            )
            model.fit(X_scaled, y_direction)
            self.models[name] = model
            self.scalers[name] = scaler
            self.mean_returns[name] = {
                "up": y_train[y_direction == 1, i].mean() if (y_direction == 1).any() else 0.01,
                "down": y_train[y_direction == 0, i].mean() if (y_direction == 0).any() else -0.01,
            }
            acc = model.score(X_scaled, y_direction)
            logger.info(f"  LogReg {name}: Train accuracy = {acc:.4f}")
        return self
    def predict(self, X_test: np.ndarray) -> np.ndarray:
        """
        Predict pseudo-returns based on predicted direction.
        Returns
        -------
        np.ndarray, shape (N, 3)
            Pseudo-returns (mean up/down return based on direction).
        """
        X_flat = X_test.reshape(X_test.shape[0], -1)
        predictions = np.zeros((X_test.shape[0], 3))
        for i, name in enumerate(self.horizon_names):
            X_scaled = self.scalers[name].transform(X_flat)
            directions = self.models[name].predict(X_scaled)
            predictions[:, i] = np.where(
                directions == 1,
                self.mean_returns[name]["up"],
                self.mean_returns[name]["down"],
            )
        return predictions
    def predict_direction(self, X_test: np.ndarray) -> np.ndarray:
        """
        Predict binary direction (0=DOWN, 1=UP) for each horizon.
        Returns
        -------
        np.ndarray, shape (N, 3)
        """
        X_flat = X_test.reshape(X_test.shape[0], -1)
        predictions = np.zeros((X_test.shape[0], 3))
        for i, name in enumerate(self.horizon_names):
            X_scaled = self.scalers[name].transform(X_flat)
            predictions[:, i] = self.models[name].predict(X_scaled)
        return predictions
class RandomForestBaseline:
    """
    Random Forest Regressor baseline.
    Flattens the (T, F) window and fits one RF per horizon.
    """
    def __init__(
        self,
        n_estimators: int = 100,
        max_depth: int = 10,
        random_state: int = 42,
    ):
        self.models = {}
        self.scalers = {}
        self.n_estimators = n_estimators
        self.max_depth = max_depth
        self.random_state = random_state
        self.horizon_names = ["3M", "6M", "1Y"]
    def fit(self, X_train: np.ndarray, y_train: np.ndarray):
        """
        Fit one Random Forest per horizon.
        Parameters
        ----------
        X_train : np.ndarray, shape (N, T, F)
        y_train : np.ndarray, shape (N, 3)
        """
        X_train_flat = X_train.reshape(X_train.shape[0], -1)
        for i, name in enumerate(self.horizon_names):
            scaler = StandardScaler()
            X_scaled = scaler.fit_transform(X_train_flat)
            model = RandomForestRegressor(
                n_estimators=self.n_estimators,
                max_depth=self.max_depth,
                random_state=self.random_state,
                n_jobs=-1,
            )
            model.fit(X_scaled, y_train[:, i])
            self.models[name] = model
            self.scalers[name] = scaler
            train_score = model.score(X_scaled, y_train[:, i])
            logger.info(f"  RF {name}: Train R² = {train_score:.4f}")
        return self
    def predict(self, X_test: np.ndarray) -> np.ndarray:
        """
        Predict returns for each horizon.
        Returns
        -------
        np.ndarray, shape (N, 3)
        """
        X_flat = X_test.reshape(X_test.shape[0], -1)
        predictions = np.zeros((X_test.shape[0], 3))
        for i, name in enumerate(self.horizon_names):
            X_scaled = self.scalers[name].transform(X_flat)
            predictions[:, i] = self.models[name].predict(X_scaled)
        return predictions
def get_baseline_models() -> dict:
    """
    Get a dictionary of all baseline models.
    Returns
    -------
    dict
        Mapping of model name → model instance.
    """
    return {
        "Naive": NaivePredictor(),
        "LogisticRegression": LogisticBaseline(),
    }

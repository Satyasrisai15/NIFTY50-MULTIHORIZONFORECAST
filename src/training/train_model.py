"""
Training Module
================
Training loop with multi-task weighted loss, early stopping, and
per-fold model training.
Loss: L = w_3m * MSE(pred_3m, y_3m) + w_6m * MSE(pred_6m, y_6m) + w_1y * MSE(pred_1y, y_1y)
Optimizer: Adam (lr=0.001, weight_decay=0.0001)
Early Stopping: patience=5 epochs
Usage:
    from src.training.train_model import train_one_fold
"""
import logging
import copy
import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import DataLoader
from src.features.window_generator import StockDataset, create_dataloader
logger = logging.getLogger(__name__)
class MultiHorizonLoss(nn.Module):
    """
    Weighted multi-task MSE loss for multi-horizon prediction.
    L = w_3m * MSE(pred_3m, y_3m) + w_6m * MSE(pred_6m, y_6m) + w_1y * MSE(pred_1y, y_1y)
    """
    def __init__(self, weight_3m: float = 1.0, weight_6m: float = 0.8, weight_1y: float = 0.6):
        super().__init__()
        self.weight_3m = weight_3m
        self.weight_6m = weight_6m
        self.weight_1y = weight_1y
        self.mse = nn.MSELoss()
    def forward(self, predictions: torch.Tensor, targets: torch.Tensor) -> torch.Tensor:
        """
        Parameters
        ----------
        predictions : torch.Tensor, shape (batch, 3)
        targets : torch.Tensor, shape (batch, 3)
        """
        loss_3m = self.mse(predictions[:, 0], targets[:, 0])
        loss_6m = self.mse(predictions[:, 1], targets[:, 1])
        loss_1y = self.mse(predictions[:, 2], targets[:, 2])
        total = self.weight_3m * loss_3m + self.weight_6m * loss_6m + self.weight_1y * loss_1y
        return total
class EarlyStopping:
    """
    Early stopping to halt training when validation loss stops improving.
    Parameters
    ----------
    patience : int
        Number of epochs to wait for improvement before stopping.
    min_delta : float
        Minimum change to qualify as an improvement.
    """
    def __init__(self, patience: int = 5, min_delta: float = 1e-5):
        self.patience = patience
        self.min_delta = min_delta
        self.counter = 0
        self.best_loss = float("inf")
        self.best_model_state = None
        self.should_stop = False
    def step(self, val_loss: float, model: nn.Module) -> bool:
        """
        Check if training should stop.
        Returns True if early stopping triggered.
        """
        if val_loss < self.best_loss - self.min_delta:
            self.best_loss = val_loss
            self.counter = 0
            self.best_model_state = copy.deepcopy(model.state_dict())
            return False
        else:
            self.counter += 1
            if self.counter >= self.patience:
                self.should_stop = True
                return True
            return False
def train_one_fold(
    model: nn.Module,
    X_train: np.ndarray,
    y_train: np.ndarray,
    X_val: np.ndarray | None = None,
    y_val: np.ndarray | None = None,
    epochs: int = 50,
    batch_size: int = 32,
    learning_rate: float = 0.001,
    weight_decay: float = 0.0001,
    patience: int = 5,
    loss_weights: dict | None = None,
    device: str = "auto",
) -> dict:
    """
    Train the model for one walk-forward fold.
    Parameters
    ----------
    model : nn.Module
        The model to train (HybridForecaster).
    X_train : np.ndarray, shape (N, T, F)
        Training features (already scaled).
    y_train : np.ndarray, shape (N, 3)
        Training targets.
    X_val : np.ndarray or None
        Validation features. If None, uses last 10% of training data.
    y_val : np.ndarray or None
        Validation targets.
    epochs : int
        Maximum epochs.
    batch_size : int
        Batch size.
    learning_rate : float
        Learning rate for Adam.
    weight_decay : float
        L2 regularization.
    patience : int
        Early stopping patience.
    loss_weights : dict or None
        Loss weights dict with keys weight_3m, weight_6m, weight_1y.
    device : str
        'auto', 'cuda', 'mps', or 'cpu'.
    Returns
    -------
    dict
        Training results with keys:
        - train_losses: list of per-epoch training losses
        - val_losses: list of per-epoch validation losses
        - best_epoch: epoch with best validation loss
        - best_val_loss: best validation loss achieved
    """
    if device == "auto":
        if torch.cuda.is_available():
            device = "cuda"
        elif hasattr(torch.backends, "mps") and torch.backends.mps.is_available():
            device = "mps"
        else:
            device = "cpu"
    device = torch.device(device)
    logger.info(f"  Training on device: {device}")
    model = model.to(device)
    if X_val is None or y_val is None:
        val_size = max(1, int(0.1 * len(X_train)))
        X_val = X_train[-val_size:]
        y_val = y_train[-val_size:]
        X_train = X_train[:-val_size]
        y_train = y_train[:-val_size]
    train_dataset = StockDataset(X_train, y_train)
    val_dataset = StockDataset(X_val, y_val)
    train_loader = create_dataloader(train_dataset, batch_size=batch_size, shuffle=True)
    val_loader = create_dataloader(val_dataset, batch_size=batch_size, shuffle=False)
    if loss_weights is None:
        loss_weights = {"weight_3m": 1.0, "weight_6m": 0.8, "weight_1y": 0.6}
    criterion = MultiHorizonLoss(
        weight_3m=loss_weights["weight_3m"],
        weight_6m=loss_weights["weight_6m"],
        weight_1y=loss_weights["weight_1y"],
    )
    optimizer = torch.optim.Adam(
        model.parameters(),
        lr=learning_rate,
        weight_decay=weight_decay,
    )
    early_stopping = EarlyStopping(patience=patience)
    train_losses = []
    val_losses = []
    for epoch in range(epochs):
        model.train()
        epoch_train_loss = 0.0
        num_batches = 0
        for X_batch, y_batch in train_loader:
            X_batch = X_batch.to(device)
            y_batch = y_batch.to(device)
            optimizer.zero_grad()
            predictions = model(X_batch)
            loss = criterion(predictions, y_batch)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
            optimizer.step()
            epoch_train_loss += loss.item()
            num_batches += 1
        avg_train_loss = epoch_train_loss / max(num_batches, 1)
        train_losses.append(avg_train_loss)
        model.eval()
        epoch_val_loss = 0.0
        num_val_batches = 0
        with torch.no_grad():
            for X_batch, y_batch in val_loader:
                X_batch = X_batch.to(device)
                y_batch = y_batch.to(device)
                predictions = model(X_batch)
                loss = criterion(predictions, y_batch)
                epoch_val_loss += loss.item()
                num_val_batches += 1
        avg_val_loss = epoch_val_loss / max(num_val_batches, 1)
        val_losses.append(avg_val_loss)
        if (epoch + 1) % 5 == 0 or epoch == 0:
            logger.info(
                f"    Epoch {epoch+1:3d}/{epochs} | "
                f"Train Loss: {avg_train_loss:.6f} | "
                f"Val Loss: {avg_val_loss:.6f}"
            )
        if early_stopping.step(avg_val_loss, model):
            logger.info(f"    Early stopping at epoch {epoch+1} (patience={patience})")
            break
    if early_stopping.best_model_state is not None:
        model.load_state_dict(early_stopping.best_model_state)
    best_epoch = val_losses.index(min(val_losses)) + 1
    logger.info(
        f"  Training complete | Best epoch: {best_epoch} | "
        f"Best val loss: {early_stopping.best_loss:.6f}"
    )
    return {
        "train_losses": train_losses,
        "val_losses": val_losses,
        "best_epoch": best_epoch,
        "best_val_loss": early_stopping.best_loss,
    }
def predict(
    model: nn.Module,
    X: np.ndarray,
    batch_size: int = 32,
    device: str = "auto",
) -> np.ndarray:
    """
    Generate predictions from a trained model.
    Parameters
    ----------
    model : nn.Module
        Trained model.
    X : np.ndarray, shape (N, T, F)
        Input features (already scaled).
    batch_size : int
        Batch size for prediction.
    device : str
        Device to use.
    Returns
    -------
    np.ndarray, shape (N, 3)
        Predictions [pred_3m, pred_6m, pred_1y].
    """
    if device == "auto":
        if torch.cuda.is_available():
            device = "cuda"
        elif hasattr(torch.backends, "mps") and torch.backends.mps.is_available():
            device = "mps"
        else:
            device = "cpu"
    device = torch.device(device)
    model = model.to(device)
    model.eval()
    dataset = StockDataset(X, np.zeros((len(X), 3)))  
    loader = create_dataloader(dataset, batch_size=batch_size, shuffle=False)
    all_predictions = []
    with torch.no_grad():
        for X_batch, _ in loader:
            X_batch = X_batch.to(device)
            predictions = model(X_batch)
            all_predictions.append(predictions.cpu().numpy())
    return np.concatenate(all_predictions, axis=0)

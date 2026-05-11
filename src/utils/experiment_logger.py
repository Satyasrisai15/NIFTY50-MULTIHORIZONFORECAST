"""
Experiment Logger
==================
Tracks experiments: saves config snapshots, model weights, metrics,
and predictions to organized run directories.
Each run gets a unique directory: experiments/run_YYYYMMDD_HHMMSS/
Usage:
    from src.utils.experiment_logger import ExperimentLogger
    logger = ExperimentLogger(config)
    logger.log_fold_metrics(stock, fold, metrics)
    logger.save_model(model, stock, fold)
    logger.finalize()
"""
import os
import json
import shutil
import logging
from datetime import datetime
import yaml
logger = logging.getLogger(__name__)
class ExperimentLogger:
    """
    Manages experiment logging: config, metrics, model weights.
    Parameters
    ----------
    config : dict
        Full experiment configuration.
    experiment_dir : str
        Base directory for experiments. Default: 'experiments'.
    run_name : str or None
        Custom run name. If None, auto-generates from timestamp.
    """
    def __init__(
        self,
        config: dict,
        experiment_dir: str = "experiments",
        run_name: str | None = None,
    ):
        if run_name is None:
            timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
            run_name = f"run_{timestamp}"
        self.run_dir = os.path.join(experiment_dir, run_name)
        self.metrics_dir = os.path.join(self.run_dir, "metrics")
        self.weights_dir = os.path.join(self.run_dir, "weights")
        self.predictions_dir = os.path.join(self.run_dir, "predictions")
        os.makedirs(self.metrics_dir, exist_ok=True)
        os.makedirs(self.weights_dir, exist_ok=True)
        os.makedirs(self.predictions_dir, exist_ok=True)
        config_path = os.path.join(self.run_dir, "config.yaml")
        with open(config_path, "w") as f:
            yaml.dump(config, f, default_flow_style=False)
        self.all_metrics = []
        self.run_name = run_name
        logger.info(f"Experiment logger initialized: {self.run_dir}")
    def log_fold_metrics(
        self,
        stock: str,
        fold: int,
        metrics: dict,
    ):
        """
        Log metrics for a single fold of a single stock.
        Parameters
        ----------
        stock : str
            Stock ticker name.
        fold : int
            Walk-forward fold index.
        metrics : dict
            Dictionary of metric names → values.
        """
        record = {
            "stock": stock,
            "fold": fold,
            **metrics,
        }
        self.all_metrics.append(record)
        stock_file = os.path.join(self.metrics_dir, f"{stock}_fold{fold}.json")
        with open(stock_file, "w") as f:
            json.dump(record, f, indent=2, default=str)
        logger.info(f"  Logged metrics: {stock} fold {fold}")
    def save_model(self, model, stock: str, fold: int | None = None):
        """
        Save model state dict.
        Parameters
        ----------
        model : torch.nn.Module
            The model to save.
        stock : str
            Stock ticker name.
        fold : int or None
            Walk-forward fold index.
        """
        import torch
        if fold is not None:
            filename = f"{stock}_fold{fold}.pt"
        else:
            filename = f"{stock}.pt"
        save_path = os.path.join(self.weights_dir, filename)
        torch.save(model.state_dict(), save_path)
        logger.info(f"  Model saved: {save_path}")
    def save_predictions(self, stock: str, fold: int, predictions, actuals, dates=None):
        """
        Save predictions and actuals for analysis.
        Parameters
        ----------
        stock : str
            Stock ticker name.
        fold : int
            Walk-forward fold index.
        predictions : np.ndarray, shape (N, 3)
        actuals : np.ndarray, shape (N, 3)
        dates : np.ndarray or None
        """
        import numpy as np
        save_dict = {
            "predictions": predictions.tolist() if hasattr(predictions, 'tolist') else predictions,
            "actuals": actuals.tolist() if hasattr(actuals, 'tolist') else actuals,
        }
        if dates is not None:
            save_dict["dates"] = [str(d) for d in dates]
        save_path = os.path.join(self.predictions_dir, f"{stock}_fold{fold}.json")
        with open(save_path, "w") as f:
            json.dump(save_dict, f)
        logger.info(f"  Predictions saved: {save_path}")
    def finalize(self):
        """
        Save aggregated metrics summary at end of experiment.
        """
        import csv
        if self.all_metrics:
            csv_path = os.path.join(self.run_dir, "all_metrics.csv")
            keys = self.all_metrics[0].keys()
            with open(csv_path, "w", newline="") as f:
                writer = csv.DictWriter(f, fieldnames=keys)
                writer.writeheader()
                writer.writerows(self.all_metrics)
            logger.info(f"Metrics summary saved: {csv_path}")
        summary = {
            "run_name": self.run_name,
            "num_records": len(self.all_metrics),
            "completed_at": datetime.now().isoformat(),
        }
        summary_path = os.path.join(self.run_dir, "summary.json")
        with open(summary_path, "w") as f:
            json.dump(summary, f, indent=2)
        logger.info(f"Experiment finalized: {self.run_dir}")
    @property
    def run_path(self) -> str:
        return self.run_dir

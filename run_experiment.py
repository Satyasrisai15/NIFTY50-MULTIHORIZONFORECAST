"""
Main Experiment Orchestrator
==============================
Runs the full training pipeline for all 50 NIFTY stocks:
    For each stock:
        1. Load features from parquet
        2. Create sliding windows + targets
        3. Walk-forward validation loop:
            a. Fit scaler on train
            b. Train hybrid model
            c. Evaluate on test
            d. Log metrics
        4. Save model weights
Usage:
    python run_experiment.py
    python run_experiment.py --config configs/custom.yaml
    python run_experiment.py --stocks RELIANCE TCS INFY  # subset
"""
import sys
import os
import argparse
import logging
import random
import time
import numpy as np
import torch
from src.utils.config import load_config, get_model_params, get_training_params, get_validation_params
from src.utils.experiment_logger import ExperimentLogger
from src.data.ticker_list import NIFTY50_NAMES
from src.features.window_generator import create_windows_and_targets
from src.models.cnn_bilstm_transformer import HybridForecaster
from src.evaluation.evaluate import WalkForwardSplitter, compute_metrics
from src.training.train_model import train_one_fold, predict
import pandas as pd
logger = logging.getLogger(__name__)
def set_seed(seed: int = 42):
    """Set random seeds for reproducibility."""
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False
def run_experiment(
    config_path: str = "configs/default.yaml",
    stocks: list[str] | None = None,
    architecture: str | None = None,
):
    """
    Run the full experiment pipeline.
    Parameters
    ----------
    config_path : str
        Path to config YAML.
    stocks : list[str] or None
        Subset of stock names to train. None = all 50.
    architecture : str or None
        Override architecture from config.
    """
    config = load_config(config_path)
    set_seed(config.get("seed", 42))
    model_params = get_model_params(config)
    train_params = get_training_params(config)
    val_params = get_validation_params(config)
    if architecture:
        model_params["architecture"] = architecture
        config["model"]["architecture"] = architecture
    stock_list = stocks if stocks else NIFTY50_NAMES
    data_dir = config["paths"]["processed_data"]
    run_name = f"run_{model_params['architecture']}_{time.strftime('%Y%m%d_%H%M%S')}"
    exp_logger = ExperimentLogger(config, config["paths"]["experiments"], run_name)
    print("\n" + "=" * 70)
    print(f"  NIFTY 50 Hybrid Forecaster — Experiment Run")
    print(f"  Architecture: {model_params['architecture']}")
    print(f"  Stocks: {len(stock_list)}")
    print(f"  Run: {run_name}")
    print("=" * 70 + "\n")
    splitter = WalkForwardSplitter(
        train_years=val_params["train_years"],
        test_years=val_params["test_years"],
        min_train_samples=val_params["min_train_samples"],
    )
    all_stock_metrics = []
    leakage_alerts = []
    for stock_idx, stock in enumerate(stock_list):
        print(f"\n{'─'*60}")
        print(f"  [{stock_idx + 1}/{len(stock_list)}] Training: {stock}")
        print(f"{'─'*60}")
        parquet_path = os.path.join(data_dir, f"{stock}.parquet")
        if not os.path.exists(parquet_path):
            logger.warning(f"⚠️  Parquet not found for {stock}: {parquet_path}. Skipping.")
            continue
        df = pd.read_parquet(parquet_path)
        logger.info(f"  Loaded {len(df)} rows for {stock}")
        X, y, dates = create_windows_and_targets(
            df,
            window_size=config["data"]["window_size"],
        )
        if len(X) == 0:
            logger.warning(f"  No valid windows for {stock}. Skipping.")
            continue
        logger.info(f"  Created {len(X)} windows, shape: {X.shape}")
        fold_metrics = []
        for fold_data in splitter.split(X, y, dates):
            fold = fold_data["fold"]
            logger.info(f"\n  --- Fold {fold} ---")
            model = HybridForecaster(**model_params)
            train_result = train_one_fold(
                model=model,
                X_train=fold_data["X_train"],
                y_train=fold_data["y_train"],
                epochs=train_params["epochs"],
                batch_size=train_params["batch_size"],
                learning_rate=train_params["learning_rate"],
                weight_decay=train_params["weight_decay"],
                patience=train_params["early_stopping_patience"],
                loss_weights=train_params["loss_weights"],
            )
            predictions = predict(model, fold_data["X_test"], train_params["batch_size"])
            metrics = compute_metrics(predictions, fold_data["y_test"])
            metrics["best_epoch"] = train_result["best_epoch"]
            metrics["best_val_loss"] = train_result["best_val_loss"]
            metrics["train_samples"] = len(fold_data["X_train"])
            metrics["test_samples"] = len(fold_data["X_test"])
            fold_metrics.append(metrics)
            exp_logger.log_fold_metrics(stock, fold, metrics)
            if config["logging"]["save_predictions"]:
                exp_logger.save_predictions(
                    stock, fold, predictions, fold_data["y_test"],
                    fold_data["dates_test"]
                )
            if config["logging"]["save_model_weights"]:
                exp_logger.save_model(model, stock, fold)
            logger.info(
                f"  Fold {fold} results: "
                f"RMSE(3M)={metrics['rmse_3m']:.4f} "
                f"RMSE(6M)={metrics['rmse_6m']:.4f} "
                f"RMSE(1Y)={metrics['rmse_1y']:.4f} | "
                f"Dir(3M)={metrics['dir_accuracy_3m']:.2%} "
                f"Dir(6M)={metrics['dir_accuracy_6m']:.2%} "
                f"Dir(1Y)={metrics['dir_accuracy_1y']:.2%}"
            )
            max_acc_threshold = config.get("leakage", {}).get("max_directional_accuracy", 0.65)
            for horizon in ["3m", "6m", "1y"]:
                acc = metrics[f"dir_accuracy_{horizon}"]
                if acc > max_acc_threshold:
                    alert = f"🚨 LEAKAGE ALERT: {stock} fold {fold} {horizon} accuracy = {acc:.2%} > {max_acc_threshold:.0%}"
                    leakage_alerts.append(alert)
                    logger.warning(alert)
        if fold_metrics:
            avg_metrics = {}
            for key in fold_metrics[0]:
                if isinstance(fold_metrics[0][key], (int, float)):
                    avg_metrics[key] = np.mean([m[key] for m in fold_metrics])
            avg_metrics["stock"] = stock
            avg_metrics["num_folds"] = len(fold_metrics)
            all_stock_metrics.append(avg_metrics)
            print(f"\n  📊 {stock} Average Across {len(fold_metrics)} Folds:")
            print(f"     RMSE: 3M={avg_metrics.get('rmse_3m', 0):.4f} | "
                  f"6M={avg_metrics.get('rmse_6m', 0):.4f} | "
                  f"1Y={avg_metrics.get('rmse_1y', 0):.4f}")
            print(f"     Dir Accuracy: 3M={avg_metrics.get('dir_accuracy_3m', 0):.2%} | "
                  f"6M={avg_metrics.get('dir_accuracy_6m', 0):.2%} | "
                  f"1Y={avg_metrics.get('dir_accuracy_1y', 0):.2%}")
    exp_logger.finalize()
    if all_stock_metrics:
        reports_dir = config["paths"]["reports"]
        os.makedirs(reports_dir, exist_ok=True)
        summary_df = pd.DataFrame(all_stock_metrics)
        summary_path = os.path.join(reports_dir, "summary.csv")
        summary_df.to_csv(summary_path, index=False)
        logger.info(f"\n📄 Stock summary saved: {summary_path}")
    print(f"\n{'='*70}")
    print(f"  Experiment Complete!")
    print(f"  Results: {exp_logger.run_path}")
    print(f"  Stocks trained: {len(all_stock_metrics)}/{len(stock_list)}")
    if leakage_alerts:
        print(f"\n  🚨 LEAKAGE ALERTS ({len(leakage_alerts)}):")
        for alert in leakage_alerts:
            print(f"     {alert}")
    else:
        print(f"  ✅ No leakage alerts detected.")
    print(f"{'='*70}\n")
def main():
    parser = argparse.ArgumentParser(description="Run NIFTY 50 Hybrid Forecaster experiment.")
    parser.add_argument("--config", type=str, default="configs/default.yaml", help="Config file path")
    parser.add_argument("--stocks", nargs="+", type=str, default=None, help="Subset of stocks to train")
    parser.add_argument("--architecture", type=str, default=None, help="Override architecture")
    parser.add_argument("--verbose", action="store_true", help="Verbose logging")
    args = parser.parse_args()
    log_level = logging.DEBUG if args.verbose else logging.INFO
    logging.basicConfig(
        level=log_level,
        format="%(asctime)s | %(levelname)s | %(message)s",
        datefmt="%H:%M:%S",
    )
    run_experiment(
        config_path=args.config,
        stocks=args.stocks,
        architecture=args.architecture,
    )
if __name__ == "__main__":
    main()

"""
Ablation Study Runner
======================
Systematically compares architecture variants:
    A1: CNN only
    A2: BiLSTM only
    A3: Transformer only
    A4: CNN + BiLSTM
    A5: Full Hybrid (CNN + BiLSTM + Transformer)
Also benchmarks against baseline models (Naive, LogReg, RF).
Usage:
    python run_ablation.py
    python run_ablation.py --stocks RELIANCE TCS INFY
    python run_ablation.py --config configs/default.yaml
"""
import sys
import os
import argparse
import logging
import time
import numpy as np
import pandas as pd
import torch
from src.utils.config import load_config, get_model_params, get_training_params, get_validation_params
from src.data.ticker_list import NIFTY50_NAMES
from src.features.window_generator import create_windows_and_targets
from src.models.cnn_bilstm_transformer import HybridForecaster
from src.models.baseline_models import get_baseline_models
from src.evaluation.evaluate import WalkForwardSplitter, compute_metrics
from src.training.train_model import train_one_fold, predict
logger = logging.getLogger(__name__)
ABLATION_VARIANTS = [
    {"id": "A1", "name": "CNN Only", "architecture": "cnn_only"},
    {"id": "A2", "name": "BiLSTM Only", "architecture": "bilstm_only"},
    {"id": "A3", "name": "Transformer Only", "architecture": "transformer_only"},
    {"id": "A4", "name": "CNN + BiLSTM", "architecture": "cnn_bilstm"},
    {"id": "A5", "name": "Full Hybrid", "architecture": "full"},
]
def run_ablation(
    config_path: str = "configs/default.yaml",
    stocks: list[str] | None = None,
):
    """
    Run the full ablation study.
    Parameters
    ----------
    config_path : str
        Path to config YAML.
    stocks : list[str] or None
        Subset of stock names. None = all 50.
    """
    import random
    config = load_config(config_path)
    seed = config.get("seed", 42)
    model_params = get_model_params(config)
    train_params = get_training_params(config)
    val_params = get_validation_params(config)
    stock_list = stocks if stocks else NIFTY50_NAMES
    data_dir = config["paths"]["processed_data"]
    reports_dir = config["paths"]["reports"]
    os.makedirs(reports_dir, exist_ok=True)
    baseline_models_preview = get_baseline_models()
    num_baselines = len(baseline_models_preview)
    print("\n" + "=" * 70)
    print(f"  NIFTY 50 Hybrid Forecaster — Ablation Study")
    print(f"  Stocks: {len(stock_list)}")
    print(f"  Variants: {len(ABLATION_VARIANTS)} architectures + {num_baselines} baselines")
    print("=" * 70 + "\n")
    splitter = WalkForwardSplitter(
        train_years=val_params["train_years"],
        test_years=val_params["test_years"],
        min_train_samples=val_params["min_train_samples"],
    )
    all_results = []
    for stock_idx, stock in enumerate(stock_list):
        print(f"\n{'─'*60}")
        print(f"  [{stock_idx + 1}/{len(stock_list)}] Ablation: {stock}")
        print(f"{'─'*60}")
        parquet_path = os.path.join(data_dir, f"{stock}.parquet")
        if not os.path.exists(parquet_path):
            logger.warning(f"⚠️  Parquet not found for {stock}. Skipping.")
            continue
        df = pd.read_parquet(parquet_path)
        X, y, dates = create_windows_and_targets(df, window_size=config["data"]["window_size"])
        if len(X) == 0:
            logger.warning(f"  No valid windows for {stock}. Skipping.")
            continue
        folds_data = list(splitter.split(X, y, dates))
        if not folds_data:
            logger.warning(f"  No valid folds for {stock}. Skipping.")
            continue
        for variant in ABLATION_VARIANTS:
            print(f"\n  📐 {variant['id']}: {variant['name']}")
            random.seed(seed)
            np.random.seed(seed)
            torch.manual_seed(seed)
            variant_metrics = []
            params = model_params.copy()
            params["architecture"] = variant["architecture"]
            for fold_data in folds_data:
                fold = fold_data["fold"]
                model = HybridForecaster(**params)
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
                variant_metrics.append(metrics)
            avg = {}
            for key in variant_metrics[0]:
                avg[key] = np.mean([m[key] for m in variant_metrics])
            all_results.append({
                "stock": stock,
                "model": variant["name"],
                "model_id": variant["id"],
                "type": "deep_learning",
                **avg,
            })
            print(f"     Dir Acc: 3M={avg['dir_accuracy_3m']:.2%} | "
                  f"6M={avg['dir_accuracy_6m']:.2%} | 1Y={avg['dir_accuracy_1y']:.2%}")
        baseline_models = get_baseline_models()
        for baseline_name, baseline_model in baseline_models.items():
            print(f"\n  📏 Baseline: {baseline_name}")
            baseline_metrics = []
            for fold_data in folds_data:
                baseline_model.fit(fold_data["X_train"], fold_data["y_train"])
                predictions = baseline_model.predict(fold_data["X_test"])
                metrics = compute_metrics(predictions, fold_data["y_test"])
                baseline_metrics.append(metrics)
            avg = {}
            for key in baseline_metrics[0]:
                avg[key] = np.mean([m[key] for m in baseline_metrics])
            all_results.append({
                "stock": stock,
                "model": baseline_name,
                "model_id": f"B_{baseline_name}",
                "type": "baseline",
                **avg,
            })
            print(f"     Dir Acc: 3M={avg['dir_accuracy_3m']:.2%} | "
                  f"6M={avg['dir_accuracy_6m']:.2%} | 1Y={avg['dir_accuracy_1y']:.2%}")
    if all_results:
        results_df = pd.DataFrame(all_results)
        ablation_path = os.path.join(reports_dir, "ablation_results.csv")
        results_df.to_csv(ablation_path, index=False)
        print(f"\n{'='*70}")
        print(f"  Ablation Study Complete!")
        print(f"  Results saved: {ablation_path}")
        print(f"{'='*70}")
        summary = results_df.groupby("model").agg({
            "rmse_3m": "mean",
            "rmse_6m": "mean",
            "rmse_1y": "mean",
            "dir_accuracy_3m": "mean",
            "dir_accuracy_6m": "mean",
            "dir_accuracy_1y": "mean",
        }).round(4)
        print(f"\n  Average Across All Stocks:")
        print(summary.to_string())
        print()
def main():
    parser = argparse.ArgumentParser(description="Run NIFTY 50 Ablation Study.")
    parser.add_argument("--config", type=str, default="configs/default.yaml")
    parser.add_argument("--stocks", nargs="+", type=str, default=None)
    parser.add_argument("--verbose", action="store_true")
    args = parser.parse_args()
    log_level = logging.DEBUG if args.verbose else logging.INFO
    logging.basicConfig(
        level=log_level,
        format="%(asctime)s | %(levelname)s | %(message)s",
        datefmt="%H:%M:%S",
    )
    run_ablation(config_path=args.config, stocks=args.stocks)
if __name__ == "__main__":
    main()

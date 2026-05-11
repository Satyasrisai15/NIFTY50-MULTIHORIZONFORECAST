"""
Results Aggregator
===================
Aggregates per-stock, per-fold metrics into summary tables.
Computes cross-stock statistics and leakage alerts.
Usage:
    from src.evaluation.results_aggregator import aggregate_results
"""
import os
import logging
import numpy as np
import pandas as pd
logger = logging.getLogger(__name__)
LEAKAGE_THRESHOLD = 0.65
def aggregate_results(
    metrics_csv: str = "reports/summary.csv",
    ablation_csv: str = "reports/ablation_results.csv",
) -> dict:
    """
    Aggregate all experiment results into summary tables.
    Parameters
    ----------
    metrics_csv : str
        Path to the per-stock summary CSV from run_experiment.py.
    ablation_csv : str
        Path to ablation results CSV from run_ablation.py.
    Returns
    -------
    dict
        Dictionary with keys:
        - horizon_summary: per-horizon aggregated metrics
        - stock_ranking: stocks ranked by performance
        - leakage_alerts: list of leakage warnings
        - ablation_summary: ablation comparison table (if available)
    """
    results = {}
    if os.path.exists(metrics_csv):
        df = pd.read_csv(metrics_csv)
        logger.info(f"Loaded {len(df)} stock results from {metrics_csv}")
        horizon_summary = {}
        for horizon in ["3m", "6m", "1y"]:
            horizon_summary[horizon] = {
                "mean_rmse": df[f"rmse_{horizon}"].mean(),
                "std_rmse": df[f"rmse_{horizon}"].std(),
                "min_rmse": df[f"rmse_{horizon}"].min(),
                "max_rmse": df[f"rmse_{horizon}"].max(),
                "mean_mae": df[f"mae_{horizon}"].mean(),
                "mean_dir_accuracy": df[f"dir_accuracy_{horizon}"].mean(),
                "std_dir_accuracy": df[f"dir_accuracy_{horizon}"].std(),
                "mean_precision": df[f"precision_{horizon}"].mean(),
                "mean_recall": df[f"recall_{horizon}"].mean(),
            }
        results["horizon_summary"] = horizon_summary
        stock_ranking = df.sort_values("dir_accuracy_3m", ascending=False)[
            ["stock", "dir_accuracy_3m", "dir_accuracy_6m", "dir_accuracy_1y",
             "rmse_3m", "rmse_6m", "rmse_1y"]
        ]
        results["stock_ranking"] = stock_ranking
        leakage_alerts = []
        for _, row in df.iterrows():
            for horizon in ["3m", "6m", "1y"]:
                acc = row[f"dir_accuracy_{horizon}"]
                if acc > LEAKAGE_THRESHOLD:
                    leakage_alerts.append({
                        "stock": row["stock"],
                        "horizon": horizon,
                        "accuracy": acc,
                        "message": f"🚨 {row['stock']} {horizon}: {acc:.2%} > {LEAKAGE_THRESHOLD:.0%}",
                    })
        results["leakage_alerts"] = leakage_alerts
    else:
        logger.warning(f"Summary CSV not found: {metrics_csv}")
    if os.path.exists(ablation_csv):
        abl_df = pd.read_csv(ablation_csv)
        ablation_summary = abl_df.groupby("model").agg({
            "rmse_3m": ["mean", "std"],
            "rmse_6m": ["mean", "std"],
            "rmse_1y": ["mean", "std"],
            "dir_accuracy_3m": ["mean", "std"],
            "dir_accuracy_6m": ["mean", "std"],
            "dir_accuracy_1y": ["mean", "std"],
        }).round(4)
        results["ablation_summary"] = ablation_summary
    else:
        logger.info(f"Ablation CSV not found: {ablation_csv}")
    return results
def print_summary(results: dict):
    """Pretty-print the aggregated results."""
    if "horizon_summary" in results:
        print(f"\n{'='*60}")
        print(f"  Multi-Horizon Performance Summary")
        print(f"{'='*60}\n")
        for horizon in ["3m", "6m", "1y"]:
            h = results["horizon_summary"][horizon]
            label = {"3m": "3 Month", "6m": "6 Month", "1y": "1 Year"}[horizon]
            print(f"  {label}:")
            print(f"    RMSE:  {h['mean_rmse']:.4f} ± {h['std_rmse']:.4f}")
            print(f"    MAE:   {h['mean_mae']:.4f}")
            print(f"    Dir Accuracy: {h['mean_dir_accuracy']:.2%} ± {h['std_dir_accuracy']:.2%}")
            print(f"    Precision: {h['mean_precision']:.2%} | Recall: {h['mean_recall']:.2%}")
            print()
    if "leakage_alerts" in results and results["leakage_alerts"]:
        print(f"\n  🚨 LEAKAGE ALERTS ({len(results['leakage_alerts'])}):")
        for alert in results["leakage_alerts"]:
            print(f"    {alert['message']}")
    else:
        print(f"  ✅ No leakage alerts detected.")
    if "ablation_summary" in results:
        print(f"\n{'='*60}")
        print(f"  Ablation Comparison")
        print(f"{'='*60}\n")
        print(results["ablation_summary"].to_string())
        print()

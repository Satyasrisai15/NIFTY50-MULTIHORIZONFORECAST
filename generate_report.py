"""
Report Generator
=================
Auto-generates the final report with metrics, tables, and visualization
references. Outputs to reports/final_report.md.
Usage:
    python generate_report.py
    python generate_report.py --reports-dir reports
"""
import sys
import os
import argparse
import logging
from datetime import datetime
import numpy as np
import pandas as pd
logger = logging.getLogger(__name__)
def generate_visualizations(reports_dir: str = "reports"):
    """
    Generate visualization plots from results data.
    Creates:
        - Prediction vs Actual plots
        - Per-fold bar charts
        - Ablation comparison charts
    """
    try:
        import matplotlib
        matplotlib.use("Agg")  
        import matplotlib.pyplot as plt
        import seaborn as sns
        sns.set_theme(style="whitegrid", palette="husl")
        plots_dir = os.path.join(reports_dir, "plots")
        os.makedirs(plots_dir, exist_ok=True)
        ablation_path = os.path.join(reports_dir, "ablation_results.csv")
        if os.path.exists(ablation_path):
            abl_df = pd.read_csv(ablation_path)
            fig, axes = plt.subplots(1, 3, figsize=(18, 6))
            for idx, (horizon, label) in enumerate(
                [("3m", "3 Month"), ("6m", "6 Month"), ("1y", "1 Year")]
            ):
                col = f"dir_accuracy_{horizon}"
                data = abl_df.groupby("model")[col].mean().sort_values(ascending=True)
                data.plot(kind="barh", ax=axes[idx], color=sns.color_palette("husl", len(data)))
                axes[idx].set_title(f"{label} Directional Accuracy")
                axes[idx].set_xlabel("Accuracy")
                axes[idx].axvline(x=0.5, color="red", linestyle="--", alpha=0.5, label="Random baseline")
            plt.tight_layout()
            plt.savefig(os.path.join(plots_dir, "ablation_comparison.png"), dpi=150, bbox_inches="tight")
            plt.close()
            logger.info("✅ Ablation comparison chart saved.")
            fig, axes = plt.subplots(1, 3, figsize=(18, 6))
            for idx, (horizon, label) in enumerate(
                [("3m", "3 Month"), ("6m", "6 Month"), ("1y", "1 Year")]
            ):
                col = f"rmse_{horizon}"
                data = abl_df.groupby("model")[col].mean().sort_values(ascending=False)
                data.plot(kind="barh", ax=axes[idx], color=sns.color_palette("coolwarm", len(data)))
                axes[idx].set_title(f"{label} RMSE")
                axes[idx].set_xlabel("RMSE")
            plt.tight_layout()
            plt.savefig(os.path.join(plots_dir, "rmse_comparison.png"), dpi=150, bbox_inches="tight")
            plt.close()
            logger.info("✅ RMSE comparison chart saved.")
        summary_path = os.path.join(reports_dir, "summary.csv")
        if os.path.exists(summary_path):
            summary_df = pd.read_csv(summary_path)
            fig, ax = plt.subplots(figsize=(14, 8))
            stocks = summary_df["stock"]
            x = np.arange(len(stocks))
            width = 0.25
            ax.bar(x - width, summary_df["dir_accuracy_3m"], width, label="3M", alpha=0.8)
            ax.bar(x, summary_df["dir_accuracy_6m"], width, label="6M", alpha=0.8)
            ax.bar(x + width, summary_df["dir_accuracy_1y"], width, label="1Y", alpha=0.8)
            ax.set_xlabel("Stock")
            ax.set_ylabel("Directional Accuracy")
            ax.set_title("Per-Stock Directional Accuracy by Horizon")
            ax.set_xticks(x)
            ax.set_xticklabels(stocks, rotation=90, fontsize=7)
            ax.axhline(y=0.5, color="red", linestyle="--", alpha=0.5, label="Random")
            ax.axhline(y=0.65, color="orange", linestyle="--", alpha=0.5, label="Leakage Threshold")
            ax.legend()
            plt.tight_layout()
            plt.savefig(os.path.join(plots_dir, "per_stock_accuracy.png"), dpi=150, bbox_inches="tight")
            plt.close()
            logger.info("✅ Per-stock accuracy chart saved.")
    except ImportError:
        logger.warning("matplotlib/seaborn not available. Skipping visualizations.")
def generate_report(reports_dir: str = "reports"):
    """
    Generate the final markdown report.
    Parameters
    ----------
    reports_dir : str
        Directory containing results CSVs and where report will be saved.
    """
    from src.evaluation.results_aggregator import aggregate_results, print_summary
    results = aggregate_results(
        metrics_csv=os.path.join(reports_dir, "summary.csv"),
        ablation_csv=os.path.join(reports_dir, "ablation_results.csv"),
    )
    generate_visualizations(reports_dir)
    report = []
    report.append("# NIFTY 50 Hybrid Forecaster — Final Report\n")
    report.append(f"**Generated:** {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}\n")
    report.append("---\n")
    report.append("## 1. Model Architecture\n")
    report.append("**CNN → BiLSTM → Transformer → Multi-Horizon Regression**\n")
    report.append("| Component | Configuration |")
    report.append("|-----------|---------------|")
    report.append("| CNN | 64 filters, kernel=3, ReLU, BatchNorm, MaxPool |")
    report.append("| BiLSTM | hidden=128, layers=2, dropout=0.2 |")
    report.append("| Transformer | heads=4, layers=2, d_model=256, ff=512 |")
    report.append("| Output | 3 regression heads (3M, 6M, 1Y) |")
    report.append("| Loss | Weighted MSE (1.0, 0.8, 0.6) |")
    report.append("| Optimizer | Adam (lr=0.001) |")
    report.append("")
    if "horizon_summary" in results:
        report.append("## 2. Multi-Horizon Performance\n")
        report.append("| Horizon | RMSE (mean±std) | MAE | Dir. Accuracy | Precision | Recall |")
        report.append("|---------|-----------------|-----|---------------|-----------|--------|")
        for horizon, label in [("3m", "3 Month"), ("6m", "6 Month"), ("1y", "1 Year")]:
            h = results["horizon_summary"][horizon]
            report.append(
                f"| {label} | {h['mean_rmse']:.4f} ± {h['std_rmse']:.4f} | "
                f"{h['mean_mae']:.4f} | {h['mean_dir_accuracy']:.2%} | "
                f"{h['mean_precision']:.2%} | {h['mean_recall']:.2%} |"
            )
        report.append("")
    if "stock_ranking" in results:
        report.append("## 3. Stock Rankings\n")
        ranking = results["stock_ranking"]
        report.append("### Top 5 Stocks (by 3M Dir. Accuracy)\n")
        report.append("| Rank | Stock | Dir. Acc (3M) | Dir. Acc (6M) | Dir. Acc (1Y) |")
        report.append("|------|-------|---------------|---------------|---------------|")
        for i, (_, row) in enumerate(ranking.head(5).iterrows()):
            report.append(
                f"| {i+1} | {row['stock']} | {row['dir_accuracy_3m']:.2%} | "
                f"{row['dir_accuracy_6m']:.2%} | {row['dir_accuracy_1y']:.2%} |"
            )
        report.append("")
        report.append("### Bottom 5 Stocks\n")
        report.append("| Rank | Stock | Dir. Acc (3M) | Dir. Acc (6M) | Dir. Acc (1Y) |")
        report.append("|------|-------|---------------|---------------|---------------|")
        for i, (_, row) in enumerate(ranking.tail(5).iterrows()):
            report.append(
                f"| {i+1} | {row['stock']} | {row['dir_accuracy_3m']:.2%} | "
                f"{row['dir_accuracy_6m']:.2%} | {row['dir_accuracy_1y']:.2%} |"
            )
        report.append("")
    if "ablation_summary" in results:
        report.append("## 4. Ablation Study\n")
        report.append("```")
        report.append(results["ablation_summary"].to_string())
        report.append("```\n")
    report.append("## 5. Data Integrity\n")
    if results.get("leakage_alerts"):
        report.append(f"⚠️ **{len(results['leakage_alerts'])} leakage alert(s) detected:**\n")
        for alert in results["leakage_alerts"]:
            report.append(f"- {alert['message']}")
    else:
        report.append("✅ **All checks passed.** No leakage detected.\n")
    report.append("")
    plots_dir = os.path.join(reports_dir, "plots")
    if os.path.exists(plots_dir):
        report.append("## 6. Visualizations\n")
        for plot in sorted(os.listdir(plots_dir)):
            if plot.endswith(".png"):
                report.append(f"### {plot.replace('_', ' ').replace('.png', '').title()}\n")
                report.append(f"![{plot}](plots/{plot})\n")
    report.append("## 7. Methodology Notes\n")
    report.append("- **Walk-forward validation** with rolling train/test windows (no random splitting).")
    report.append("- **Train-only scaler fitting** — StandardScaler.fit() on training data only per fold.")
    report.append("- **Causal indicators** — All technical indicators use trailing data only.")
    report.append("- **window_end < target_start** enforced for all samples.")
    report.append("- **Post-hoc directional classification** — Direction derived from predicted return sign.")
    report.append("")
    report_text = "\n".join(report)
    report_path = os.path.join(reports_dir, "final_report.md")
    with open(report_path, "w") as f:
        f.write(report_text)
    print(f"\n📄 Final report generated: {report_path}")
    print(f"   ({len(report)} lines)")
    print_summary(results)
def main():
    parser = argparse.ArgumentParser(description="Generate final report.")
    parser.add_argument("--reports-dir", type=str, default="reports")
    parser.add_argument("--verbose", action="store_true")
    args = parser.parse_args()
    log_level = logging.DEBUG if args.verbose else logging.INFO
    logging.basicConfig(
        level=log_level,
        format="%(asctime)s | %(levelname)s | %(message)s",
        datefmt="%H:%M:%S",
    )
    generate_report(reports_dir=args.reports_dir)
if __name__ == "__main__":
    main()

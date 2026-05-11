# NIFTY 50 Hybrid Forecaster

A research-oriented deep learning pipeline designed to forecast stock returns for all 50 individual constituents of the NIFTY 50 index across multiple time horizons (3 months, 6 months, and 1 year). 

I built this project from scratch to ensure strictly causal feature engineering and zero temporal data leakage, creating a realistic and defensible forecasting pipeline.

## Overview

Unlike standard next-day price prediction models, this forecaster trains 50 individual models (one for each NIFTY 50 stock). The architecture uses a hybrid deep learning approach:
- **1D CNN**: Detects short-term local price patterns and volatility clusters.
- **BiLSTM**: Captures forward and backward sequential temporal dynamics.
- **Transformer Encoder**: Leverages multi-head attention to model long-range dependencies over a 180-day lookback window.

The model outputs predictions for three time horizons concurrently, using dedicated regression heads. We then derive directional predictions (UP/DOWN) from these return estimates.

## Setup and Usage

All hyperparameter configurations are managed centrally in `configs/default.yaml`. To get started, install the dependencies listed in `requirements.txt`.

### Data Preparation
The pipeline is fully reproducible. You can download and clean the historical OHLCV data for all 50 stocks (from 2005 to 2025) using:
```bash
python scripts/download_data.py
```
This handles downloading the raw data via yfinance, cleaning it, and generating causal technical indicators (like RSI, MACD, and moving averages) which are stored as fast-loading parquet files in the processed data folder.

### Verifying the Pipeline
Before running training, I highly recommend running the integrity check:
```bash
python scripts/verify_pipeline.py
```
This audits the data generation process to ensure there are no centered moving averages, future data shifts, or accidental scaler leakage.

### Running Experiments
To train the primary hybrid model across all 50 stocks using walk-forward validation:
```bash
python run_experiment.py
```

I also included an ablation study to compare the full hybrid model against its individual components (CNN-only, BiLSTM-only, etc.) as well as traditional baselines like Logistic Regression and Random Forest. You can run the ablation study via:
```bash
python run_ablation.py
```

Finally, to compile the evaluation metrics and generate the final report:
```bash
python generate_report.py
```

## Data Integrity

A significant focus of this project is avoiding the common pitfalls of time-series forecasting. I enforced the following rules:
- Strict walk-forward validation (no random train-test splits).
- Train-only scaler fitting.
- Causal indicator calculations (strictly trailing data).
- Guaranteed separation between the lookback window end date and the target return start date.

## Expected Performance

This is a realistic model, so expect directional accuracies reflecting actual market difficulty:
- 3 Month: 55% - 60%
- 6 Month: 52% - 56%
- 1 Year: 50% - 54%

Any accuracies significantly higher than these ranges typically indicate data leakage, which is what the `verify_pipeline.py` script is designed to catch.

## License
This project is intended for academic and research purposes.

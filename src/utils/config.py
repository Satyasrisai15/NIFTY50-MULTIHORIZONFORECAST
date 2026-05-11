"""
Configuration Loader
=====================
Loads and merges YAML configuration files.
Usage:
    from src.utils.config import load_config
    config = load_config()  # loads configs/default.yaml
    config = load_config("configs/custom.yaml")
"""
import os
import yaml
import logging
logger = logging.getLogger(__name__)
DEFAULT_CONFIG_PATH = "configs/default.yaml"
def load_config(config_path: str = DEFAULT_CONFIG_PATH) -> dict:
    """
    Load configuration from a YAML file.
    Parameters
    ----------
    config_path : str
        Path to the YAML config file.
    Returns
    -------
    dict
        Configuration dictionary.
    Raises
    ------
    FileNotFoundError
        If the config file doesn't exist.
    """
    if not os.path.exists(config_path):
        raise FileNotFoundError(f"Config file not found: {config_path}")
    with open(config_path, "r") as f:
        config = yaml.safe_load(f)
    logger.info(f"Loaded config from: {config_path}")
    return config
def get_model_params(config: dict) -> dict:
    """
    Extract model architecture parameters from config.
    Returns a dict suitable for passing to HybridForecaster(**params).
    """
    model_cfg = config.get("model", {})
    data_cfg = config.get("data", {})
    return {
        "num_features": data_cfg.get("num_features", 13),
        "window_size": data_cfg.get("window_size", 180),
        "cnn_filters": model_cfg.get("cnn_filters", 64),
        "cnn_kernel": model_cfg.get("cnn_kernel_size", 3),
        "lstm_hidden": model_cfg.get("lstm_hidden_size", 128),
        "lstm_layers": model_cfg.get("lstm_num_layers", 2),
        "lstm_dropout": model_cfg.get("lstm_dropout", 0.2),
        "transformer_heads": model_cfg.get("transformer_heads", 4),
        "transformer_layers": model_cfg.get("transformer_layers", 2),
        "transformer_ff_dim": model_cfg.get("transformer_ff_dim", 512),
        "transformer_dropout": model_cfg.get("transformer_dropout", 0.1),
        "fc_hidden": model_cfg.get("fc_hidden", 128),
        "fc_dropout": model_cfg.get("fc_dropout", 0.3),
        "architecture": model_cfg.get("architecture", "full"),
    }
def get_training_params(config: dict) -> dict:
    """Extract training parameters from config."""
    train_cfg = config.get("training", {})
    return {
        "batch_size": train_cfg.get("batch_size", 32),
        "epochs": train_cfg.get("epochs", 50),
        "learning_rate": train_cfg.get("learning_rate", 0.001),
        "weight_decay": train_cfg.get("weight_decay", 0.0001),
        "early_stopping_patience": train_cfg.get("early_stopping_patience", 5),
        "loss_weights": {
            "weight_3m": train_cfg.get("loss_weights", {}).get("weight_3m", 1.0),
            "weight_6m": train_cfg.get("loss_weights", {}).get("weight_6m", 0.8),
            "weight_1y": train_cfg.get("loss_weights", {}).get("weight_1y", 0.6),
        },
    }
def get_validation_params(config: dict) -> dict:
    """Extract validation parameters from config."""
    val_cfg = config.get("validation", {})
    return {
        "method": val_cfg.get("method", "walk_forward"),
        "train_years": val_cfg.get("train_years", 10),
        "test_years": val_cfg.get("test_years", 1),
        "min_train_samples": val_cfg.get("min_train_samples", 500),
    }

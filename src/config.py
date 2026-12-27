"""Общие настройки проекта."""
import os
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
TRACKING_URI = os.getenv("MLFLOW_TRACKING_URI", f"sqlite:///{ROOT / 'mlflow.db'}")
EXPERIMENT = "ny_housing_price_automl"
AB_EXPERIMENT = "ny_housing_price_ab_test"
MODEL_NAME = "ny_housing_price"
MODELS_DIR = ROOT / "models"
REPORTS_DIR = ROOT / "reports"
LOG_DB = Path(os.getenv("AB_LOG_DB", ROOT / "logs" / "ab_price_requests.db"))
TARGET = "LOG_PRICE"  # натуральный логарифм цены
SEED = 42

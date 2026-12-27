"""Переводит модель B (Staging) в Production: python -m src.promote"""
import mlflow
from mlflow.tracking import MlflowClient

from src import config

mlflow.set_tracking_uri(config.TRACKING_URI)
client = MlflowClient()
found = client.get_latest_versions(config.MODEL_NAME, stages=["Staging"])
if not found:
    raise SystemExit("В Staging нет модели")
client.transition_model_version_stage(
    config.MODEL_NAME, found[0].version, stage="Production", archive_existing_versions=True
)
print(f"Версия {found[0].version} теперь Production. Staging пуст: обучите нового кандидата.")

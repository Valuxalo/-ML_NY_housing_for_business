"""Загрузка моделей из MLflow Model Registry."""
from dataclasses import dataclass

import logging

import mlflow
from mlflow.tracking import MlflowClient

from src import config

STAGES = {"A": "Production", "B": "Staging"}


@dataclass
class LoadedModel:
    pipeline: object
    version: str


def load_from_registry() -> dict:
    mlflow.set_tracking_uri(config.TRACKING_URI)
    client = MlflowClient()
    models = {}
    for variant, stage in STAGES.items():
        found = client.get_latest_versions(config.MODEL_NAME, stages=[stage])
        if not found and variant == "B" and "A" in models:
            # после promote кандидата нет: оба варианта отдаёт Production
            logging.getLogger("ab").warning("Staging пуст: B = Production")
            models["B"] = models["A"]
            continue
        if not found:
            raise RuntimeError(f"Нет модели в стадии {stage}. Сначала запустите python -m src.train")
        mv = found[0]
        models[variant] = LoadedModel(
            pipeline=mlflow.sklearn.load_model(f"models:/{config.MODEL_NAME}/{mv.version}"),
            version=str(mv.version),
        )
    return models

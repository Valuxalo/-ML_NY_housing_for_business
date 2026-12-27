"""AutoML (PyCaret) -> эксперименты в MLflow -> регистрация моделей A и B.

Запуск: python -m src.train --data data/NY-House-Dataset.csv
"""
import argparse

import mlflow
import numpy as np
import pandas as pd
from mlflow.models import infer_signature
from mlflow.tracking import MlflowClient
from pycaret.regression import RegressionExperiment
from sklearn.model_selection import train_test_split

import config, features


def register(exp, model, stage, sample):
    """Доучивает модель на всех обучающих данных и регистрирует весь пайплайн."""
    final = exp.finalize_model(model)
    # save_model сохраняет пайплайн вместе с препроцессингом
    pipeline, _ = exp.save_model(final, str(config.MODELS_DIR / f"model_{stage.lower()}"))
    estimator = type(model).__name__
    while mlflow.active_run():  # PyCaret оставляет свой запуск открытым
        mlflow.end_run()
    with mlflow.start_run(run_name=f"register_{stage}_{estimator}"):
        mlflow.log_params({"estimator": estimator, "target": config.TARGET})
        info = mlflow.sklearn.log_model(
            pipeline,
            artifact_path="model",
            registered_model_name=config.MODEL_NAME,
            signature=infer_signature(sample, pipeline.predict(sample)),
        )
    client = MlflowClient()
    version = info.registered_model_version
    client.set_model_version_tag(config.MODEL_NAME, version, "estimator", estimator)
    client.transition_model_version_stage(
        config.MODEL_NAME, version, stage=stage, archive_existing_versions=True
    )
    print(f"{stage}: {estimator}, версия {version}")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--data", default=str(config.ROOT / "data" / "NY-House-Dataset.csv"))
    parser.add_argument("--tune-iter", type=int, default=15)
    args = parser.parse_args()

    config.MODELS_DIR.mkdir(exist_ok=True)
    config.REPORTS_DIR.mkdir(exist_ok=True)
    mlflow.set_tracking_uri(config.TRACKING_URI)

    df = features.load_dataset(args.data)
    # "Тестовый период": эти строки PyCaret не видит, они пойдут в A/B-тест
    train_df, test_df = train_test_split(df, test_size=0.3, random_state=config.SEED)
    test_df.to_csv(config.ROOT / "data" / "test_period.csv", index=False)

    # Если Production уже есть, регистрируем только кандидата
    registered = MlflowClient().search_model_versions(f"name='{config.MODEL_NAME}'")
    production = [v for v in registered if v.current_stage == "Production"]

    data = features.prepare(train_df)
    # цены различаются на порядки, поэтому модель учится на логарифме
    data[config.TARGET] = np.log(train_df["PRICE"])

    exp = RegressionExperiment()
    exp.setup(
        data=data,
        target=config.TARGET,
        numeric_features=features.NUMERIC + ["LOG_SQFT", "SQFT_PER_BED", "BATH_PER_BED"],
        categorical_features=features.CATEGORICAL + ["ZIP"],
        session_id=config.SEED,
        log_experiment=True,  # автоматический лог всех моделей в MLflow
        experiment_name=config.EXPERIMENT,
        fold=5,
        verbose=False,
        html=False,
    )

    ranked = exp.compare_models(sort="MAE", exclude=["dummy"], n_select=30, verbose=False)
    leaderboard = exp.pull()
    leaderboard.to_csv(config.REPORTS_DIR / "leaderboard.csv")
    print(leaderboard.head(8).to_string())

    best_model = exp.tune_model(
        ranked[0], optimize="MAE", n_iter=args.tune_iter, choose_better=True, verbose=False
    )
    exp.save_model(exp.finalize_model(best_model), str(config.MODELS_DIR / "best_model"))

    # A (Production) - "текущая" простая модель, B (Staging) - новая из AutoML
    model_a = None if production else exp.create_model("lr", verbose=False)
    model_b = best_model
    if not production and type(best_model).__name__ == "LinearRegression":
        model_b = ranked[1]  # иначе сравнивали бы линейную регрессию саму с собой

    sample = data[features.FEATURES].head(20)
    if model_a is not None:
        register(exp, model_a, "Production", sample)
    register(exp, model_b, "Staging", sample)

    # Выгрузка всех запусков: метрики + гиперпараметры
    runs = mlflow.search_runs(experiment_names=[config.EXPERIMENT], max_results=5000)
    runs.to_csv(config.REPORTS_DIR / "experiments.csv", index=False)
    print(f"Запусков в MLflow: {len(runs)}")


if __name__ == "__main__":
    main()

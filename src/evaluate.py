"""Сравнение A и B по логу запросов. Запуск: python -m src.evaluate [--since 2026-12-24T00:00]"""
import argparse
import sqlite3

import mlflow
import numpy as np
import pandas as pd
from scipy.stats import mannwhitneyu
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score

from src import config


def metrics(g: pd.DataFrame) -> dict:
    y, p = g["actual"].astype(float), g["prediction"].astype(float)
    return {
        "requests": len(g),
        "mae_usd": mean_absolute_error(y, p),
        "rmse_usd": np.sqrt(mean_squared_error(y, p)),
        "median_ape_pct": float(np.median(np.abs(p - y) / y) * 100),
        "within_20pct": float((np.abs(p - y) / y <= 0.2).mean()),
        "r2_log": r2_score(np.log(y), np.log(p)),
        "latency_ms_p95": g["latency_ms"].quantile(0.95),
    }


def compare(df: pd.DataFrame):
    groups = {v: g for v, g in df.groupby("variant")}
    if set(groups) != {"A", "B"}:
        raise SystemExit("Нужны запросы с фактической ценой для обеих моделей A и B")
    for v, g in groups.items():
        if g["model_version"].nunique() > 1:
            raise SystemExit(f"У варианта {v} несколько версий модели: задайте --since")
    table = pd.DataFrame({v: metrics(g) for v, g in groups.items()}).T
    table.insert(0, "model_version", [groups[v]["model_version"].iloc[0] for v in table.index])

    # Относительные ошибки; тест Манна-Уитни устойчив к выбросам в ценах
    ape = {v: ((g["prediction"] - g["actual"]).abs() / g["actual"]).to_numpy(float)
           for v, g in groups.items()}
    p_value = float(mannwhitneyu(ape["A"], ape["B"]).pvalue)
    diff = float((np.median(ape["B"]) - np.median(ape["A"])) * 100)
    return table, {"median_ape_pct": (diff, p_value)}


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--since", default="", help="начало периода, ISO, UTC")
    parser.add_argument("--alpha", type=float, default=0.05)
    args = parser.parse_args()

    db = sqlite3.connect(config.LOG_DB)
    log = pd.read_sql("SELECT * FROM requests WHERE ts >= ?", db, params=(args.since,))
    db.close()
    config.REPORTS_DIR.mkdir(exist_ok=True)
    log.to_csv(config.REPORTS_DIR / "requests.csv", index=False)

    labeled = log[(log["status"] == "ok") & log["actual"].notna()]
    table, tests = compare(labeled)

    lines = ["A/B-тест: A = Production, B = Staging", "", table.to_string(), ""]
    for name, (diff, p) in tests.items():
        verdict = "значимо" if p < args.alpha else "НЕ значимо"
        lines.append(f"{name}: B - A = {diff:+.2f} п.п. (минус = B точнее), p-value = {p:.4f} ({verdict})")
    report = "\n".join(lines)
    print(report)
    (config.REPORTS_DIR / "ab_report.txt").write_text(report, encoding="utf-8")
    table.to_csv(config.REPORTS_DIR / "ab_metrics.csv")

    mlflow.set_tracking_uri(config.TRACKING_URI)
    mlflow.set_experiment(config.AB_EXPERIMENT)
    with mlflow.start_run(run_name="ab_comparison"):
        for variant, row in table.iterrows():
            mlflow.log_metrics({f"{variant}_{k}": float(v) for k, v in row.items()
                                if k != "model_version" and pd.notna(v)})
            mlflow.log_param(f"{variant}_version", row["model_version"])
        for name, (diff, p) in tests.items():
            mlflow.log_metrics({f"{name}_diff": float(diff), f"{name}_p_value": p})
        mlflow.log_artifact(str(config.REPORTS_DIR / "ab_report.txt"))


if __name__ == "__main__":
    main()

# NY Housing: AutoML (PyCaret) + MLflow + A/B-тест на Flask

**Задача:** бинарная классификация «дорогой дом» (`PRICE` выше медианы обучающей выборки).
`PRICE` не входит в признаки, иначе была бы утечка. Accuracy и recall имеют смысл
только для классификации.

## Запуск (нужен Python 3.11)

```bash
python3.11 -m venv .venv
source .venv/bin/activate            # Windows: .venv\Scripts\activate
pip install -r requirements.txt

# 1. Положите свой файл в data/NY-House-Dataset.csv
python -m src.train                  # AutoML, эксперименты, регистрация моделей

# 2. API (отдельный терминал)
python -m api.app

# 3. Тестовый трафик и отчёт
python -m scripts.simulate
python -m src.evaluate

# MLflow UI (порт 5001, потому что 5000 занят API)
mlflow ui --backend-store-uri sqlite:///mlflow.db --port 5001
```

Без своего файла: `python scripts/make_sample_data.py`, затем
`python -m src.train --data data/sample.csv`. Это **синтетика**, для выводов не годится.

## Модели
- **A (Production)**: логистическая регрессия, «текущая» модель (при первом обучении).
- **B (Staging)**: лучшая модель AutoML после подбора гиперпараметров. Если лучшей
  оказалась сама логистическая регрессия, берётся вторая из рейтинга.
- `models/best_model.pkl`: лучшая модель вместе с препроцессингом.

## Где что сохраняется
| Что | Где |
|---|---|
| Все эксперименты, метрики, гиперпараметры | MLflow (`mlflow.db`, `mlruns/`), `reports/experiments.csv` |
| Рейтинг моделей | `reports/leaderboard.csv` |
| Лог запросов | `logs/ab_requests.db`, `logs/api.log`, `reports/requests.csv` |
| Результат A/B | `reports/ab_report.txt`, `reports/ab_metrics.csv`, эксперимент `ny_housing_ab_test` |

## API
```bash
curl -X POST localhost:5000/predict -H 'Content-Type: application/json' -d '{
  "user_id": 17,
  "features": {"BEDS": 3, "BATH": 2, "PROPERTYSQFT": 1500, "LATITUDE": 40.75,
               "LONGITUDE": -73.98, "TYPE": "Condo for sale", "SUBLOCALITY": "Manhattan",
               "LOCALITY": "New York", "BROKERTITLE": "Brokered by X",
               "STATE": "New York, NY 10022"}}'

# доля трафика на B = 30% (то есть 70/30), без перезапуска
curl -X POST localhost:5000/config -H 'Content-Type: application/json' -d '{"share_b": 0.3}'
```
| Метод | Назначение |
|---|---|
| `POST /predict` | предсказание; логируются вариант, версия, фичи, результат |
| `POST /feedback` | фактическая цена: `{"request_id": "...", "actual_price": 900000}` |
| `GET/POST /config` | `share_b` (0..1), `strategy`: `hash` / `random` / `parity` |
| `POST /reload` | перечитать модели из реестра |
| `GET /health` | загруженные версии |

`hash`: пользователь всегда попадает в одну модель, доля настраивается.
`parity`: правило `user_id % 2`, всегда 50/50.

Чтобы защитить `/config` и `/reload`, задайте `ADMIN_TOKEN` и передавайте заголовок
`X-Admin-Token`. API слушает только 127.0.0.1; `/predict` и `/feedback` без авторизации,
это учебный проект.

## Как читать результат
Смотрите на p-value. Если оно выше 0.05, разница между A и B может быть случайной:
продлите тест и не переключайте модель. `python -m src.evaluate --since 2026-12-24T00:00`
берёт только запросы после указанного времени (UTC).

## Перевод B в Production
```bash
python -m src.promote
curl -X POST localhost:5000/reload
```
После этого A и B отдают одну модель, пока `python -m src.train` не зарегистрирует
нового кандидата в Staging.

Стадии Production/Staging в MLflow помечены устаревшими (замена: алиасы), поэтому
будут предупреждения FutureWarning. В версии 2.17.2 стадии работают.

Версии MLflow и SQLAlchemy закреплены намеренно: PyCaret 3.3.2 падает на более новых.

## Тесты
`python -m pytest -q`

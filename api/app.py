"""Flask A/B-роутер. Запуск: python -m api.app"""
import hmac
import json
import logging
import math
import os
import time
import uuid
from datetime import datetime, timezone

import pandas as pd
from flask import Flask, jsonify, request

from api.router import STRATEGIES, choose_variant
from api.storage import Storage
from src import config, features

DEFAULT_TRAFFIC = {"share_b": 0.5, "strategy": "hash"}


def validate(body):
    """Возвращает (user_id, features) или бросает ValueError."""
    if not isinstance(body, dict):
        raise ValueError("ожидается JSON-объект")
    user_id, raw = body.get("user_id"), body.get("features")
    if isinstance(user_id, bool) or not isinstance(user_id, (int, str)) or user_id == "":
        raise ValueError("user_id обязателен (число или строка)")
    if not isinstance(raw, dict):
        raise ValueError("features должен быть объектом")
    for col in features.NUMERIC:
        value = raw.get(col)
        if isinstance(value, bool) or not isinstance(value, (int, float)) or not math.isfinite(value):
            raise ValueError(f"{col}: нужно число")
    if raw["PROPERTYSQFT"] <= 0:
        raise ValueError("PROPERTYSQFT должен быть > 0")
    return user_id, {k: raw.get(k) for k in features.RAW_INPUT}


def create_app(models=None, db_path=None, loader=None):
    if loader is None:
        from api.models import load_from_registry as loader
    app = Flask(__name__)
    store = Storage(db_path or config.LOG_DB)
    state = {"models": models or loader()}
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s %(levelname)s %(message)s",
        handlers=[logging.StreamHandler(),
                  logging.FileHandler(store.path.parent / "api.log", encoding="utf-8")],
    )
    log = logging.getLogger("ab")

    def now():
        return datetime.now(timezone.utc).isoformat()

    def forbidden():
        token = os.getenv("ADMIN_TOKEN")
        sent = request.headers.get("X-Admin-Token", "")
        return bool(token) and not hmac.compare_digest(sent.encode(), token.encode())

    @app.get("/health")
    def health():
        return jsonify(status="ok", versions={k: m.version for k, m in state["models"].items()})

    @app.post("/predict")
    def predict():
        request_id, started = str(uuid.uuid4()), time.perf_counter()
        body = request.get_json(silent=True)
        traffic = store.get_setting("traffic", DEFAULT_TRAFFIC)
        try:
            user_id, raw = validate(body)
            variant = choose_variant(user_id, traffic["share_b"], traffic["strategy"])
        except ValueError as err:
            store.log(request_id=request_id, ts=now(), status="bad_request", error=str(err),
                      features=json.dumps(body, ensure_ascii=False))
            return jsonify(request_id=request_id, error=str(err)), 400

        model = state["models"][variant]
        row = {"request_id": request_id, "ts": now(), "user_id": str(user_id), "variant": variant,
               "model_version": model.version,
               "features": json.dumps(raw, ensure_ascii=False)}
        try:
            X = features.prepare(pd.DataFrame([raw]))
            # модель предсказывает логарифм цены: возвращаемся в доллары
            prediction = math.exp(float(model.pipeline.predict(X)[0]))
        except Exception as err:
            log.exception("prediction failed %s", request_id)
            store.log(**row, status="error", error=repr(err))
            return jsonify(request_id=request_id, error="ошибка модели"), 500

        latency = (time.perf_counter() - started) * 1000
        store.log(**row, status="ok", prediction=prediction, latency_ms=latency)
        log.info("id=%s user=%s variant=%s version=%s price=%.0f",
                 request_id, user_id, variant, model.version, prediction)
        return jsonify(request_id=request_id, variant=variant, model_version=model.version,
                       predicted_price=round(prediction, 2))

    @app.post("/feedback")
    def feedback():
        """Фактическая цена приходит позже - по ней считаются метрики."""
        body = request.get_json(silent=True) or {}
        rid, price = body.get("request_id"), body.get("actual_price")
        if not isinstance(rid, str) or not isinstance(price, (int, float)) or not price > 0:
            return jsonify(error="нужны request_id и actual_price > 0"), 400
        actual = store.set_actual(rid, price)
        if actual is None:
            return jsonify(error="request_id не найден"), 404
        return jsonify(request_id=rid, actual=actual)

    @app.get("/config")
    def get_config():
        return jsonify(store.get_setting("traffic", DEFAULT_TRAFFIC))

    @app.post("/config")
    def set_config():
        """Меняет долю трафика без перезапуска: {"share_b": 0.3}"""
        if forbidden():
            return jsonify(error="forbidden"), 403
        body = request.get_json(silent=True) or {}
        traffic = {**store.get_setting("traffic", DEFAULT_TRAFFIC),
                   **{k: body[k] for k in DEFAULT_TRAFFIC if k in body}}
        share = traffic["share_b"]
        if (isinstance(share, bool) or not isinstance(share, (int, float))
                or not 0 <= share <= 1 or traffic["strategy"] not in STRATEGIES):
            return jsonify(error=f"share_b от 0 до 1, strategy из {STRATEGIES}"), 400
        store.set_setting("traffic", traffic)
        log.info("traffic changed: %s", traffic)
        return jsonify(traffic)

    @app.post("/reload")
    def reload_models():
        """Подхватывает новые версии из реестра без перезапуска."""
        if forbidden():
            return jsonify(error="forbidden"), 403
        state["models"] = loader()
        return health()

    return app


if __name__ == "__main__":
    create_app().run(host=os.getenv("HOST", "127.0.0.1"), port=int(os.getenv("PORT", "5000")))

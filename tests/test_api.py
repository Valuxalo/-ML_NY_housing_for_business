import numpy as np
import pandas as pd
import pytest

from api.app import create_app
from api.models import LoadedModel
from api.router import choose_variant
from src.evaluate import compare

FEATURES = {"BEDS": 3, "BATH": 2, "PROPERTYSQFT": 1500, "LATITUDE": 40.7, "LONGITUDE": -73.9,
            "TYPE": "Condo for sale", "STATE": "New York, NY 10022"}


class FakePipeline:
    def predict(self, X):
        return np.ones(len(X))

    def predict_proba(self, X):
        return np.tile([0.2, 0.8], (len(X), 1))


@pytest.fixture
def client(tmp_path, monkeypatch):
    monkeypatch.delenv("ADMIN_TOKEN", raising=False)
    models = {v: LoadedModel(FakePipeline(), n, 500_000) for v, n in (("A", "1"), ("B", "2"))}
    return create_app(models, tmp_path / "log.db", loader=lambda: models).test_client()


def test_share_is_respected_and_sticky():
    got = [choose_variant(i, 0.3, "hash") for i in range(20_000)]
    assert abs(got.count("B") / len(got) - 0.3) < 0.02
    assert got[:100] == [choose_variant(i, 0.3, "hash") for i in range(100)]


def test_parity():
    assert [choose_variant(i, 0.9, "parity") for i in (1, 2)] == ["B", "A"]


@pytest.mark.parametrize("share,variant", [(0, "A"), (1, "B")])
def test_dynamic_share_and_feedback(client, share, variant):
    assert client.post("/config", json={"share_b": share}).status_code == 200
    r = client.post("/predict", json={"user_id": 7, "features": FEATURES}).get_json()
    assert r["variant"] == variant
    fb = client.post("/feedback", json={"request_id": r["request_id"], "actual_price": 900_000})
    assert fb.get_json()["actual"] == 1


@pytest.mark.parametrize("body", [None, {}, {"user_id": 1, "features": {"BEDS": "x"}}])
def test_bad_input(client, body):
    assert client.post("/predict", json=body).status_code == 400


def test_parity_needs_numeric_id(client):
    client.post("/config", json={"strategy": "parity"})
    r = client.post("/predict", json={"user_id": "abc", "features": FEATURES})
    assert r.status_code == 400


def test_bad_config(client):
    assert client.post("/config", json={"share_b": 1.5}).status_code == 400


def test_admin_token(client, monkeypatch):
    monkeypatch.setenv("ADMIN_TOKEN", "secret")
    assert client.post("/config", json={"share_b": 0.1}).status_code == 403
    ok = client.post("/config", json={"share_b": 0.1}, headers={"X-Admin-Token": "secret"})
    assert ok.status_code == 200


def test_compare():
    df = pd.DataFrame({"variant": list("AABB"), "model_version": list("1122"),
                       "actual": [1, 0, 1, 0], "prediction": [0, 0, 1, 0],
                       "probability": [0.4, 0.1, 0.9, 0.2], "latency_ms": [1, 1, 1, 1]})
    table, tests = compare(df)
    assert table.loc["A", "recall"] == 0 and table.loc["B", "recall"] == 1
    assert tests["accuracy"][0] == 0.5

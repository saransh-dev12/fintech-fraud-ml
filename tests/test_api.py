from __future__ import annotations

from pathlib import Path
from typing import Any

from fastapi.testclient import TestClient

from fraud_ml.api import create_app
from tests.conftest import valid_transaction_payload


def _client(trained_run: tuple[Any, dict[str, Any]]) -> TestClient:
    cfg, _ = trained_run
    return TestClient(create_app(model_path=cfg.artifacts.model_path))


def test_health_and_model_info(trained_run: tuple[Any, dict[str, Any]]) -> None:
    client = _client(trained_run)
    health = client.get("/health")
    assert health.status_code == 200
    body = health.json()
    assert body["status"] == "ok"
    assert body["model_loaded"] is True
    assert body["feature_count"] == 29
    assert body["model_name"] == trained_run[1]["final_model"]["name"]

    info = client.get("/model")
    assert info.status_code == 200
    info_body = info.json()
    assert set(info_body["feature_names"]) == set(
        [f"V{i}" for i in range(1, 29)] + ["Amount"]
    )
    expected_threshold = trained_run[1]["threshold"]["selection_validation"]["threshold"]
    assert info_body["threshold"] == expected_threshold


def test_score_contract(trained_run: tuple[Any, dict[str, Any]]) -> None:
    client = _client(trained_run)
    payload = valid_transaction_payload("tx-001")
    resp = client.post("/score", json=payload)
    assert resp.status_code == 200
    body = resp.json()
    assert body["transaction_id"] == "tx-001"
    assert 0.0 <= body["fraud_probability"] <= 1.0
    assert body["threshold"] == trained_run[1]["threshold"]["selection_validation"]["threshold"]
    assert body["flagged"] == (body["fraud_probability"] >= body["threshold"])
    assert body["model_name"] == trained_run[1]["final_model"]["name"]
    assert body["model_version"] == "1.0.0"

    resp2 = client.post("/score", json=payload)
    assert resp2.json()["fraud_probability"] == body["fraud_probability"]


def test_score_validation_errors(trained_run: tuple[Any, dict[str, Any]]) -> None:
    client = _client(trained_run)
    valid = valid_transaction_payload()
    missing = dict(valid)
    missing.pop("V1")
    assert client.post("/score", json=missing).status_code == 422

    extra = {**valid, "unexpected_field": 1.0}
    assert client.post("/score", json=extra).status_code == 422

    negative = {**valid, "Amount": -5.0}
    assert client.post("/score", json=negative).status_code == 422

    wrong_type = {**valid, "V2": "not-a-number"}
    assert client.post("/score", json=wrong_type).status_code == 422

    import json

    raw = json.dumps(valid).replace('"Amount": 42.5', '"Amount": NaN')
    resp = client.post(
        "/score", content=raw, headers={"content-type": "application/json"}
    )
    assert resp.status_code == 422


def test_batch_endpoint(trained_run: tuple[Any, dict[str, Any]]) -> None:
    client = _client(trained_run)
    payload = {
        "transactions": [
            valid_transaction_payload("a"),
            valid_transaction_payload("b"),
        ]
    }
    resp = client.post("/score/batch", json=payload)
    assert resp.status_code == 200
    body = resp.json()
    assert body["count"] == 2
    assert [p["transaction_id"] for p in body["predictions"]] == ["a", "b"]
    assert all(0.0 <= p["fraud_probability"] <= 1.0 for p in body["predictions"])

    empty = client.post("/score/batch", json={"transactions": []})
    assert empty.status_code == 422


def test_missing_model_returns_degraded_health_and_503(tmp_path: Path) -> None:
    client = TestClient(create_app(model_path=tmp_path / "does-not-exist.joblib"))
    health = client.get("/health")
    assert health.status_code == 200
    assert health.json()["model_loaded"] is False
    assert health.json()["status"] == "degraded"
    assert client.post("/score", json=valid_transaction_payload()).status_code == 503
    assert client.get("/model").status_code == 503

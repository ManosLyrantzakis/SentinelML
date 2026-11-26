import logging

import pytest
from fastapi.testclient import TestClient

from sentinelml.config import Settings
from sentinelml.database import DatabaseError, SQLiteHistoryRepository
from sentinelml.main import create_app
from tests.conftest import AUTH


def test_home(client):
    response = client.get("/")
    assert response.status_code == 200
    assert response.json()["status"] == "running"


def test_health_reports_models_and_database(client):
    body = client.get("/health").json()
    assert body["status"] == "ok"
    assert body["database"] == "ok"
    assert body["default_model"] == "random_forest"
    assert all(0 < m["threshold"] < 1 for m in body["models"])


def test_predict_returns_consistent_result(client, traffic):
    response = client.post("/predict", json=traffic)

    assert response.status_code == 200
    result = response.json()
    assert result["prediction"] in (0, 1)
    assert result["label"] == ("Attack" if result["prediction"] == 1 else "Normal")
    assert 0.0 <= result["attack_probability"] <= 1.0
    expected = int(result["attack_probability"] >= result["threshold"])
    assert result["prediction"] == expected


def test_predict_is_saved_to_history(client, traffic):
    created = client.post("/predict", json=traffic).json()

    history = client.get("/history", headers=AUTH).json()["history"]

    assert history[0]["id"] == created["id"]
    assert history[0]["label"] == created["label"]


def test_predict_logs_success(client, traffic, caplog):
    with caplog.at_level(logging.INFO, logger="sentinelml"):
        response = client.post("/predict", json=traffic)

    assert response.status_code == 200
    assert "Prediction saved" in caplog.text


class FailingRepository(SQLiteHistoryRepository):
    def add(self, timestamp, prediction, label, model=None):
        raise DatabaseError("database unavailable")


def test_predict_database_error_returns_503_and_logs(settings, real_registry, traffic, caplog):
    app = create_app(
        settings,
        registry=real_registry,
        repository=FailingRepository(settings.sqlite_path),
    )
    with TestClient(app) as failing_client:
        with caplog.at_level(logging.ERROR, logger="sentinelml"):
            response = failing_client.post("/predict", json=traffic)

    assert response.status_code == 503
    assert "Failed to save prediction history" in caplog.text
    assert "database unavailable" in caplog.text


def test_metrics_endpoint_returns_report(client):
    response = client.get("/metrics")
    assert response.status_code == 200
    assert "attack_recall" in response.json()


def test_metrics_missing_report_returns_404(tmp_path, real_registry):
    settings = Settings(sqlite_path=tmp_path / "h.db", metrics_dir=tmp_path)
    with TestClient(create_app(settings, registry=real_registry)) as test_client:
        assert test_client.get("/metrics").status_code == 404


# ---------- /history authorization ----------

@pytest.mark.parametrize("method", ["get", "delete"])
def test_history_rejects_missing_token(client, method):
    response = getattr(client, method)("/history")
    assert response.status_code == 401
    assert response.json()["detail"] == "Not authorized."


@pytest.mark.parametrize("method", ["get", "delete"])
def test_history_rejects_wrong_token(client, method):
    response = getattr(client, method)(
        "/history", headers={"Authorization": "Bearer wrong-token"}
    )
    assert response.status_code == 401


@pytest.mark.parametrize("header", ["test-secret", "Basic test-secret", "Bearer  test-secret"])
def test_history_rejects_malformed_header(client, header):
    response = client.get("/history", headers={"Authorization": header})
    assert response.status_code == 401


@pytest.mark.parametrize("method", ["get", "delete"])
def test_history_disabled_without_configured_token(tmp_path, real_registry, method):
    settings = Settings(sqlite_path=tmp_path / "h.db", history_admin_token=None)
    with TestClient(create_app(settings, registry=real_registry)) as test_client:
        response = getattr(test_client, method)("/history", headers=AUTH)
    assert response.status_code == 503


def test_history_limit_is_validated(client):
    assert client.get("/history?limit=0", headers=AUTH).status_code == 422
    assert client.get("/history?limit=101", headers=AUTH).status_code == 422
    assert client.get("/history?limit=100", headers=AUTH).status_code == 200


def test_clear_history_with_valid_token(client, traffic):
    client.post("/predict", json=traffic)
    client.post("/predict", json=traffic)

    response = client.delete("/history", headers=AUTH)

    assert response.status_code == 200
    assert response.json() == {"message": "Prediction history cleared", "deleted": 2}
    assert client.get("/history", headers=AUTH).json()["history"] == []


# ---------- model selection ----------

def test_models_lists_default_first(client):
    body = client.get("/models").json()
    names = [m["name"] for m in body["models"]]
    assert body["default"] == "random_forest"
    assert names[0] == "random_forest"
    assert "xgboost" in names


def test_predict_uses_default_model(client, traffic):
    result = client.post("/predict", json=traffic).json()
    assert result["model"] == "random_forest"


def test_predict_with_selected_model(client, traffic):
    response = client.post("/predict?model=xgboost", json=traffic)
    assert response.status_code == 200
    result = response.json()
    assert result["model"] == "xgboost"
    assert result["prediction"] == int(result["attack_probability"] >= result["threshold"])


def test_history_records_the_model(client, traffic):
    client.post("/predict?model=xgboost", json=traffic)
    client.post("/predict", json=traffic)
    history = client.get("/history", headers=AUTH).json()["history"]
    assert [h["model"] for h in history[:2]] == ["random_forest", "xgboost"]


@pytest.mark.parametrize("name", ["nope", "../random_forest", "random_forest_model"])
def test_unknown_model_is_rejected(client, traffic, name):
    assert client.post("/predict", params={"model": name}, json=traffic).status_code == 422
    assert client.get("/metrics", params={"model": name}).status_code == 422


@pytest.mark.parametrize("name", ["random_forest", "xgboost"])
def test_metrics_per_model(client, name):
    body = client.get("/metrics", params={"model": name}).json()
    assert body["model"] == name
    assert 0 < body["attack_recall"] <= 1

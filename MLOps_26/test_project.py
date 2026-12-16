# Lecture_6_(1).ipynb, ячейка 57: простые проверки через assert.
import json
from pathlib import Path

import pytest
from fastapi.testclient import TestClient

import pipeline
from app import app


MEASUREMENTS = {"features": json.loads(pipeline.prepare()["eval"])[0]["input"]["features"]}


# Новое: каждый набор тестов получает выпуск в собственной временной папке.
@pytest.fixture(scope="module")
def evaluated(tmp_path_factory):
    with pytest.MonkeyPatch.context() as patch:
        patch.setattr(pipeline, "STATE", tmp_path_factory.mktemp("breast_cancer"))
        yield pipeline.evaluate(pipeline.prepare(), offline=True)


# Новое: проверяем основной маршрут, метаданные и безопасный лог запроса.
def test_api(evaluated, monkeypatch, caplog):
    release = Path(pipeline.publish(evaluated, "candidate"))
    monkeypatch.setenv("RELEASE_DIR", str(release))
    with TestClient(app) as client, caplog.at_level("INFO", logger="breast_cancer"):
        assert client.get("/health").json() == {"status": "ok"}
        assert client.get("/version").json()["release_id"] == release.name
        response = client.post("/predict", json=MEASUREMENTS)
        assert response.status_code == 200
        assert response.json()["label"] == "malignant"
        assert response.json()["version"] == release.name
        request_id = response.headers["X-Request-ID"]
        assert response.json()["request_id"] == request_id
        log = next(json.loads(record.message) for record in caplog.records if request_id in record.message)
        assert log["label"] == "malignant" and log["status"] == 200
        assert not set(MEASUREMENTS).intersection(log)


# ml_service_lesson/app.py, AskRequest: проверяем отказ до вызова модели.
def test_invalid(evaluated, monkeypatch):
    release = pipeline.publish(evaluated, "candidate")
    monkeypatch.setenv("RELEASE_DIR", release)
    with TestClient(app) as client:
        def unexpected_predict(_):
            pytest.fail("Модель вызвана с некорректным вводом")

        monkeypatch.setattr(app.state.model, "predict", unexpected_predict)
        for payload in ({}, {"features": [0] * 29}, {"features": [0] * 31},
                        {"features": ["<script>"] + [0] * 29}, {**MEASUREMENTS, "extra": 1}):
            response = client.post("/predict", json=payload)
            assert response.status_code == 422
            assert "<script>" not in response.text


# Новое: неуспешная валидация сохраняет активную версию, повтор дает новый выпуск.
def test_gate_and_repeat(evaluated):
    first = Path(pipeline.publish(evaluated, "candidate"))
    shifted = pipeline.evaluate(pipeline.prepare(), offline=True, shifted=True)
    with pytest.raises(ValueError, match="выпуск заблокирован"):
        pipeline.publish(shifted, "candidate")
    assert (pipeline.STATE / "active").read_text() == first.name
    second = Path(pipeline.publish(evaluated, "candidate"))
    assert first != second and (first / "model.joblib").exists()
    assert (pipeline.STATE / "active").read_text() == second.name

    with pytest.MonkeyPatch.context() as patch:
        patch.setenv("RELEASE_DIR", str(first))
        with TestClient(app) as client:
            assert client.get("/version").json()["release_id"] == first.name
            assert client.post("/predict", json=MEASUREMENTS).json()["label"] == "malignant"

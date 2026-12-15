# ml_service_lesson/app.py: HTTP-схемы, /health, таймер, request_id и логирование.
import json
import logging
import os
from contextlib import asynccontextmanager
from pathlib import Path
from time import perf_counter
from uuid import uuid4

import joblib
from fastapi import FastAPI, Request
from fastapi.exceptions import RequestValidationError
from fastapi.responses import JSONResponse
from pydantic import BaseModel

from pipeline import PredictRequest, STATE

# Lecture_6_(1).ipynb, ячейки 21 и 24: настраиваем именованный логгер.
logging.basicConfig(level=logging.INFO, format="%(levelname)s %(message)s")
log = logging.getLogger("breast_cancer")


class PredictResponse(BaseModel):
    # ml_service_lesson/app.py, AskResponse: результат, версия и время.
    label: str
    version: str
    request_id: str
    processing_ms: float


# Новое: при старте загружаем один опубликованный выпуск или версию для отката.
@asynccontextmanager
async def lifespan(app):
    override = os.getenv("RELEASE_DIR")
    release = Path(override) if override else STATE / "releases" / (STATE / "active").read_text().strip()
    app.state.release = json.loads((release / "release.json").read_text())
    app.state.model = joblib.load(release / "model.joblib")
    yield


app = FastAPI(title="Классификация образцов WDBC", lifespan=lifespan)


# ml_service_lesson/app.py, ask: переносим таймер и логирование на все запросы.
@app.middleware("http")
async def log_request(request: Request, call_next):
    started = perf_counter()
    request.state.request_id = uuid4().hex
    request.state.label = None
    status = 500
    try:
        response = await call_next(request)
        status = response.status_code
        response.headers["X-Request-ID"] = request.state.request_id
        return response
    finally:
        log.info(json.dumps({
            "request_id": request.state.request_id,
            "version": app.state.release["release_id"],
            "status": status,
            "latency_ms": round((perf_counter() - started) * 1000, 3),
            "label": request.state.label,
        }))


# Возвращаем ошибку валидации без значений из запроса.
@app.exception_handler(RequestValidationError)
async def invalid_request(request: Request, error: RequestValidationError):
    return JSONResponse(status_code=422, content={
        "detail": "Поле features должно содержать 30 конечных чисел в порядке WDBC",
        "request_id": request.state.request_id,
    })


# ml_service_lesson/app.py, health: проверяем доступность сервиса.
@app.get("/health")
def health():
    return {"status": "ok"}


# Новое: показываем связь загруженного выпуска с MLflow.
@app.get("/version")
def get_version():
    return {key: app.state.release[key] for key in ("release_id", "version", "run_id", "registry_version")}


# ml_service_lesson/app.py, ask: заменяем учебную заглушку на inference.
@app.post("/predict", response_model=PredictResponse)
def predict(payload: PredictRequest, request: Request):
    started = perf_counter()
    request.state.label = str(app.state.model.predict([payload.features])[0])
    return PredictResponse(label=request.state.label, version=app.state.release["release_id"],
                           request_id=request.state.request_id,
                           processing_ms=round((perf_counter() - started) * 1000, 3))

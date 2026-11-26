"""HTTP endpoints. Each handler only translates between HTTP and services."""

from __future__ import annotations

import json
import logging

from fastapi import APIRouter, Depends, HTTPException, Query
from fastapi.responses import FileResponse

from sentinelml import __version__
from sentinelml.api.dependencies import (
    get_prediction_service,
    get_registry,
    get_repository,
    get_settings,
    require_admin,
)
from sentinelml.config import Settings
from sentinelml.database import DatabaseError, HistoryRepository
from sentinelml.ml.registry import ModelRegistry, UnknownModelError
from sentinelml.schemas.traffic import (
    HistoryResponse,
    ModelsResponse,
    NetworkTraffic,
    PredictionResponse,
)
from sentinelml.services.prediction import PredictionService

logger = logging.getLogger("sentinelml")

router = APIRouter()

ModelQuery = Query(
    default=None,
    max_length=64,
    description="Model name from GET /models. Omit to use the default model.",
)


def unknown_model(registry: ModelRegistry, name: str) -> HTTPException:
    return HTTPException(
        status_code=422,
        detail=f"Unknown model '{name}'. Available: {registry.names}",
    )


@router.get("/")
def home():
    return {"message": "Welcome to SentinelML", "status": "running"}


@router.get("/health")
def health(
    registry: ModelRegistry = Depends(get_registry),
    repository: HistoryRepository = Depends(get_repository),
):
    database_ok = repository.ping()
    return {
        "status": "ok" if database_ok else "degraded",
        "version": __version__,
        "default_model": registry.default,
        "models": registry.describe(),
        "database": "ok" if database_ok else "unavailable",
    }


@router.get("/models", response_model=ModelsResponse)
def list_models(registry: ModelRegistry = Depends(get_registry)):
    return {"default": registry.default, "models": registry.describe()}


@router.get("/dashboard", include_in_schema=False)
def dashboard(settings: Settings = Depends(get_settings)):
    return FileResponse(settings.dashboard_path)


@router.get("/metrics")
def get_metrics(
    model: str | None = ModelQuery,
    settings: Settings = Depends(get_settings),
    registry: ModelRegistry = Depends(get_registry),
):
    try:
        name, _ = registry.resolve(model)
    except UnknownModelError:
        raise unknown_model(registry, model)

    # name is a registry key, never raw user input, so it is safe in a path.
    path = settings.metrics_dir / f"{name}.json"
    if not path.exists():
        raise HTTPException(
            status_code=404,
            detail=f"No metrics report for '{name}'. Run scripts/evaluate_model.py.",
        )
    with path.open("r", encoding="utf-8") as file:
        return json.load(file)


@router.post("/predict", response_model=PredictionResponse)
def predict(
    traffic: NetworkTraffic,
    model: str | None = ModelQuery,
    service: PredictionService = Depends(get_prediction_service),
):
    try:
        return service.predict_and_record(traffic, model)
    except UnknownModelError:
        raise unknown_model(service.registry, model)
    except DatabaseError:
        logger.exception("Failed to save prediction history")
        raise HTTPException(status_code=503, detail="Prediction storage unavailable.")


@router.get(
    "/history",
    response_model=HistoryResponse,
    dependencies=[Depends(require_admin)],
)
def get_history(
    limit: int = Query(default=20, ge=1, le=100),
    repository: HistoryRepository = Depends(get_repository),
):
    try:
        records = repository.recent(limit)
    except DatabaseError:
        logger.exception("Failed to read prediction history")
        raise HTTPException(status_code=503, detail="Prediction storage unavailable.")
    return {"history": [record.as_dict() for record in records]}


@router.delete("/history", dependencies=[Depends(require_admin)])
def clear_history(repository: HistoryRepository = Depends(get_repository)):
    try:
        deleted = repository.clear()
    except DatabaseError:
        logger.exception("Failed to clear prediction history")
        raise HTTPException(status_code=503, detail="Prediction storage unavailable.")
    logger.info("Prediction history cleared by authorized request | rows=%s", deleted)
    return {"message": "Prediction history cleared", "deleted": deleted}

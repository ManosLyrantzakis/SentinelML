"""HTTP endpoints. Each handler only translates between HTTP and services."""

from __future__ import annotations

import json
import logging

from fastapi import APIRouter, Depends, HTTPException, Query, Request
from fastapi.responses import FileResponse

from sentinelml import __version__
from sentinelml.api.dependencies import (
    get_prediction_service,
    get_repository,
    get_settings,
    require_admin,
)
from sentinelml.config import Settings
from sentinelml.database import DatabaseError, HistoryRepository
from sentinelml.schemas.traffic import (
    HistoryResponse,
    NetworkTraffic,
    PredictionResponse,
)
from sentinelml.services.prediction import PredictionService

logger = logging.getLogger("sentinelml")

router = APIRouter()


@router.get("/")
def home():
    return {"message": "Welcome to SentinelML", "status": "running"}


@router.get("/health")
def health(request: Request, repository: HistoryRepository = Depends(get_repository)):
    model = request.app.state.model
    database_ok = repository.ping()
    return {
        "status": "ok" if database_ok else "degraded",
        "version": __version__,
        "model": {
            "name": model.metadata.name,
            "version": model.metadata.version,
            "threshold": model.threshold,
        },
        "database": "ok" if database_ok else "unavailable",
    }


@router.get("/dashboard", include_in_schema=False)
def dashboard(settings: Settings = Depends(get_settings)):
    return FileResponse(settings.dashboard_path)


@router.get("/metrics")
def get_metrics(settings: Settings = Depends(get_settings)):
    if not settings.metrics_path.exists():
        raise HTTPException(
            status_code=404,
            detail="Metrics report not found. Run scripts/evaluate_model.py first.",
        )
    with settings.metrics_path.open("r", encoding="utf-8") as file:
        return json.load(file)


@router.post("/predict", response_model=PredictionResponse)
def predict(
    traffic: NetworkTraffic,
    service: PredictionService = Depends(get_prediction_service),
):
    try:
        return service.predict_and_record(traffic)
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

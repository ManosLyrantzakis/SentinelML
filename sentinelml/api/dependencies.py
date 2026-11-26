"""FastAPI dependencies: access to app state and admin authorization."""

from __future__ import annotations

import secrets

from fastapi import Header, HTTPException, Request

from sentinelml.config import Settings
from sentinelml.database import HistoryRepository
from sentinelml.ml.registry import ModelRegistry
from sentinelml.services.prediction import PredictionService


def get_settings(request: Request) -> Settings:
    return request.app.state.settings


def get_registry(request: Request) -> ModelRegistry:
    return request.app.state.registry


def get_repository(request: Request) -> HistoryRepository:
    return request.app.state.repository


def get_prediction_service(request: Request) -> PredictionService:
    return request.app.state.prediction_service


def require_admin(
    request: Request,
    authorization: str | None = Header(default=None),
) -> None:
    """Allow the request only with `Authorization: Bearer <HISTORY_ADMIN_TOKEN>`."""
    token = request.app.state.settings.history_admin_token

    if not token:
        raise HTTPException(
            status_code=503,
            detail="History access is not configured.",
        )

    expected = f"Bearer {token}"
    if not authorization or not secrets.compare_digest(
        authorization.encode(), expected.encode()
    ):
        raise HTTPException(
            status_code=401,
            detail="Not authorized.",
            headers={"WWW-Authenticate": "Bearer"},
        )

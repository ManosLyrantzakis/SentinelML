"""Application factory and lifespan.

Nothing heavy happens at import time. The model and the database are set up
inside the lifespan handler, so a missing or corrupt model file fails startup
with one clear log line instead of an import-time traceback.
"""

from __future__ import annotations

import logging
from contextlib import asynccontextmanager

from fastapi import FastAPI

from sentinelml import __version__
from sentinelml.api.routes import router
from sentinelml.config import Settings
from sentinelml.database import HistoryRepository, create_repository
from sentinelml.ml.model import ModelLoadError
from sentinelml.ml.registry import ModelRegistry, load_registry
from sentinelml.services.prediction import PredictionService

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s | %(levelname)s | %(name)s | %(message)s",
)
logger = logging.getLogger("sentinelml")


def create_app(
    settings: Settings | None = None,
    *,
    registry: ModelRegistry | None = None,
    repository: HistoryRepository | None = None,
) -> FastAPI:
    """Build the app. Tests can inject a model registry or repository."""

    @asynccontextmanager
    async def lifespan(app: FastAPI):
        app_settings = settings or Settings.from_env()

        try:
            app_registry = registry or load_registry(
                app_settings.models_dir, app_settings.default_model
            )
        except ModelLoadError:
            logger.exception("Startup aborted: model could not be loaded")
            raise

        app_repository = repository or create_repository(app_settings)
        app_repository.initialize()

        if not app_settings.history_admin_token:
            logger.warning("HISTORY_ADMIN_TOKEN is not set: /history is disabled")

        app.state.settings = app_settings
        app.state.registry = app_registry
        app.state.repository = app_repository
        app.state.prediction_service = PredictionService(app_registry, app_repository)
        logger.info(
            "Models available: %s | default=%s", app_registry.names, app_registry.default
        )

        try:
            yield
        finally:
            app_repository.close()

    app = FastAPI(
        title="SentinelML",
        description="Machine Learning Network Intrusion Detection API",
        version=__version__,
        lifespan=lifespan,
    )
    app.include_router(router)
    return app

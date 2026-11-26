"""Business logic: run the chosen model and record the result."""

from __future__ import annotations

import logging
from datetime import datetime, timezone

from sentinelml.database import HistoryRepository
from sentinelml.ml.registry import ModelRegistry
from sentinelml.schemas.traffic import NetworkTraffic, PredictionResponse

logger = logging.getLogger("sentinelml")


class PredictionService:
    def __init__(self, registry: ModelRegistry, repository: HistoryRepository):
        self.registry = registry
        self.repository = repository

    def predict_and_record(
        self, traffic: NetworkTraffic, model_name: str | None = None
    ) -> PredictionResponse:
        """Raises UnknownModelError for a model name that is not loaded."""
        name, model = self.registry.resolve(model_name)
        result = model.predict_one(traffic.model_dump())
        timestamp = datetime.now(timezone.utc).isoformat()

        prediction_id = self.repository.add(
            timestamp, result.prediction, result.label, model=name
        )

        logger.info(
            "Prediction saved | id=%s | model=%s | prediction=%s | label=%s | p_attack=%.4f",
            prediction_id,
            name,
            result.prediction,
            result.label,
            result.attack_probability,
        )

        return PredictionResponse(
            id=prediction_id,
            timestamp=timestamp,
            prediction=result.prediction,
            label=result.label,
            attack_probability=round(result.attack_probability, 6),
            threshold=result.threshold,
            model=name,
            model_version=model.metadata.version,
        )

"""Business logic: run the model and record the result."""

from __future__ import annotations

import logging
from datetime import datetime, timezone

from sentinelml.database import HistoryRepository
from sentinelml.ml.model import IntrusionModel
from sentinelml.schemas.traffic import NetworkTraffic, PredictionResponse

logger = logging.getLogger("sentinelml")


class PredictionService:
    def __init__(self, model: IntrusionModel, repository: HistoryRepository):
        self.model = model
        self.repository = repository

    def predict_and_record(self, traffic: NetworkTraffic) -> PredictionResponse:
        result = self.model.predict_one(traffic.model_dump())
        timestamp = datetime.now(timezone.utc).isoformat()

        prediction_id = self.repository.add(timestamp, result.prediction, result.label)

        logger.info(
            "Prediction saved | id=%s | prediction=%s | label=%s | p_attack=%.4f",
            prediction_id,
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
        )

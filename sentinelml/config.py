"""Application settings, read once from environment variables."""

from __future__ import annotations

import os
from dataclasses import dataclass
from pathlib import Path

BASE_DIR = Path(__file__).resolve().parent.parent


@dataclass(frozen=True)
class Settings:
    model_path: Path = BASE_DIR / "models" / "random_forest_model.joblib"
    metrics_path: Path = BASE_DIR / "reports" / "unsw_test_metrics.json"
    dashboard_path: Path = BASE_DIR / "dashboard.html"
    sqlite_path: Path = BASE_DIR / "sentinelml_history.db"
    database_url: str | None = None
    history_admin_token: str | None = None
    db_pool_min_size: int = 1
    db_pool_max_size: int = 5

    @property
    def model_metadata_path(self) -> Path:
        """Sidecar JSON next to the model file, e.g. models/random_forest_model.json."""
        return self.model_path.with_suffix(".json")

    @classmethod
    def from_env(cls) -> "Settings":
        defaults = cls()
        return cls(
            model_path=Path(os.getenv("MODEL_PATH", defaults.model_path)),
            sqlite_path=Path(os.getenv("SQLITE_PATH", defaults.sqlite_path)),
            database_url=os.getenv("DATABASE_URL") or None,
            history_admin_token=os.getenv("HISTORY_ADMIN_TOKEN") or None,
            db_pool_min_size=int(os.getenv("DB_POOL_MIN_SIZE", defaults.db_pool_min_size)),
            db_pool_max_size=int(os.getenv("DB_POOL_MAX_SIZE", defaults.db_pool_max_size)),
        )

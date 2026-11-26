"""Application settings, read once from environment variables."""

from __future__ import annotations

import os
from dataclasses import dataclass
from pathlib import Path

BASE_DIR = Path(__file__).resolve().parent.parent


@dataclass(frozen=True)
class Settings:
    # Every models/<name>_model.joblib (+ sidecar <name>_model.json) is served.
    models_dir: Path = BASE_DIR / "models"
    default_model: str = "random_forest"
    # Test-set report per model: reports/metrics/<name>.json
    metrics_dir: Path = BASE_DIR / "reports" / "metrics"
    dashboard_path: Path = BASE_DIR / "dashboard.html"
    sqlite_path: Path = BASE_DIR / "sentinelml_history.db"
    database_url: str | None = None
    history_admin_token: str | None = None
    db_pool_min_size: int = 1
    db_pool_max_size: int = 5

    @classmethod
    def from_env(cls) -> "Settings":
        defaults = cls()
        return cls(
            models_dir=Path(os.getenv("MODELS_DIR", defaults.models_dir)),
            default_model=os.getenv("DEFAULT_MODEL", defaults.default_model),
            sqlite_path=Path(os.getenv("SQLITE_PATH", defaults.sqlite_path)),
            database_url=os.getenv("DATABASE_URL") or None,
            history_admin_token=os.getenv("HISTORY_ADMIN_TOKEN") or None,
            db_pool_min_size=int(os.getenv("DB_POOL_MIN_SIZE", defaults.db_pool_min_size)),
            db_pool_max_size=int(os.getenv("DB_POOL_MAX_SIZE", defaults.db_pool_max_size)),
        )

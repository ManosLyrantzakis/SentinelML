"""Entry point kept for `uvicorn app:app` (local runs and the Render start command)."""

from sentinelml.main import create_app

app = create_app()

"""Nebula gateway entrypoint — `python -m nebula_server.main`.

Brings up the FastAPI app (static UI + JSON API) on NEBULA_HOST:NEBULA_PORT.
"""

from __future__ import annotations

import uvicorn

from . import config
from .gateway import app

__all__ = ["app"]


def main() -> None:
    print(f"\n  Nebula gateway  →  http://{config.HOST}:{config.PORT}")
    print(f"    StrikeDB      →  {config.STRIKEDB_URL}")
    print(f"    SearchOS      →  {config.SEARCHOS_URL or 'not configured'}")
    print(f"    Proxify       →  {config.PROXIFY_URL or 'not configured'}\n")
    uvicorn.run(app, host=config.HOST, port=config.PORT, log_level="info")


if __name__ == "__main__":
    main()
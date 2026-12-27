#!/usr/bin/env python3
"""Run FilmRoom Lite web server."""

from __future__ import annotations

import uvicorn

from backend.config import get_settings


def main() -> None:
    cfg = get_settings()
    uvicorn.run(
        "backend.main:app",
        host=cfg.host,
        port=cfg.port,
        reload=False,
    )


if __name__ == "__main__":
    main()

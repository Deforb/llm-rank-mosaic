"""Convenience entry point for running the FastAPI backend locally."""

from __future__ import annotations

import argparse
import os

import uvicorn


def parse_args() -> argparse.Namespace:
    """Parse optional host, port and reload overrides."""

    parser = argparse.ArgumentParser(description="Run the RankMosaic FastAPI backend")
    parser.add_argument(
        "--host",
        default=os.getenv("HOST", "127.0.0.1"),
        help="Listening address (default: HOST or 127.0.0.1)",
    )
    parser.add_argument(
        "--port",
        type=int,
        default=int(os.getenv("PORT", "8000")),
        help="Listening port (default: PORT or 8000)",
    )
    parser.add_argument(
        "--reload",
        action="store_true",
        help="Reload when source files change for local development",
    )
    return parser.parse_args()


def main() -> None:
    """Start the ASGI application with Uvicorn."""

    args = parse_args()
    uvicorn.run(
        "app.main:app",
        host=args.host,
        port=args.port,
        reload=args.reload,
    )


if __name__ == "__main__":
    main()

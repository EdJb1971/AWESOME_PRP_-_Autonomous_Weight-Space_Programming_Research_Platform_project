"""``weightforge`` command-line entry point."""
import argparse

import uvicorn

from backend.src.config import get_settings


def main() -> None:
    settings = get_settings()
    parser = argparse.ArgumentParser(prog="weightforge", description="WeightForge weight-space research platform")
    sub = parser.add_subparsers(dest="command", required=True)

    serve = sub.add_parser("serve", help="Run the API server")
    serve.add_argument("--host", default=settings.host, help=f"Bind address (default {settings.host})")
    serve.add_argument("--port", type=int, default=settings.port, help=f"Port (default {settings.port})")
    serve.add_argument("--reload", action="store_true", help="Auto-reload on code changes (development)")

    args = parser.parse_args()
    if args.command == "serve":
        settings.ensure_dirs()
        print(f"WeightForge data directory: {settings.data_dir}")
        uvicorn.run("backend.src.main:app", host=args.host, port=args.port, reload=args.reload)


if __name__ == "__main__":
    main()

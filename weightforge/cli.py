"""``weightforge`` command-line entry point."""

import _thread
import argparse
import ipaddress
import json
import os
import shutil
import subprocess
import sys
import threading
from pathlib import Path

import psutil
import uvicorn

from weightforge.config import get_settings

REPO_ROOT = Path(__file__).resolve().parents[1]
FRONTEND_DIR = REPO_ROOT / "frontend"


def _write_openapi(out: Path) -> None:
    from weightforge.main import app

    out.write_text(json.dumps(app.openapi(), indent=2, sort_keys=True) + "\n", encoding="utf-8")
    print(f"Wrote OpenAPI spec to {out}")


def _stop(proc: subprocess.Popen) -> None:
    if proc.poll() is not None:
        return
    if sys.platform == "win32":
        # npm.cmd spawns node children; /T takes the whole tree down.
        subprocess.run(["taskkill", "/F", "/T", "/PID", str(proc.pid)], capture_output=True, check=False)
    else:
        proc.terminate()


def _watch_ui(ui: subprocess.Popen) -> None:
    """If the UI dev server dies, take the API down too instead of leaving a half-started dev stack."""
    code = ui.wait()
    print(
        f"\nWorkbench UI dev server exited (code {code}); stopping the API. See the Vite error above.", file=sys.stderr
    )
    # uvicorn's reload supervisor waits for its server child to exit; on Windows that child only
    # stops on a console Ctrl+C, which an in-process interrupt doesn't deliver. End it explicitly.
    for child in psutil.Process().children(recursive=True):
        try:
            child.terminate()
        except psutil.NoSuchProcess:
            pass
    _thread.interrupt_main()


def _run_dev(host: str, port: int, ui_port: int) -> None:
    npm = shutil.which("npm")
    if npm is None:
        sys.exit("npm not found on PATH; install Node.js >= 22.12")
    if not (FRONTEND_DIR / "package.json").exists():
        sys.exit(f"Frontend not found at {FRONTEND_DIR} (`weightforge dev` needs a source checkout)")
    if not (FRONTEND_DIR / "node_modules").exists():
        sys.exit(f"Run `npm install` in {FRONTEND_DIR} first")

    env = {**os.environ, "WEIGHTFORGE_API_URL": f"http://{host}:{port}", "WEIGHTFORGE_UI_PORT": str(ui_port)}
    ui = subprocess.Popen([npm, "run", "dev"], cwd=FRONTEND_DIR, env=env)
    threading.Thread(target=_watch_ui, args=(ui,), daemon=True).start()
    try:
        uvicorn.run(
            "weightforge.main:app",
            host=host,
            port=port,
            reload=True,
            reload_dirs=[str(REPO_ROOT / "weightforge")],
            access_log=False,
        )
    except KeyboardInterrupt:
        pass
    finally:
        _stop(ui)
    if ui.returncode not in (None, 0):
        sys.exit(ui.returncode)


def main() -> None:
    settings = get_settings()
    parser = argparse.ArgumentParser(prog="weightforge", description="WeightForge weight-space research platform")
    sub = parser.add_subparsers(dest="command", required=True)

    serve = sub.add_parser("serve", help="Run the API server")
    serve.add_argument("--host", default=settings.host, help=f"Bind address (default {settings.host})")
    serve.add_argument("--port", type=int, default=settings.port, help=f"Port (default {settings.port})")
    serve.add_argument("--reload", action="store_true", help="Auto-reload on code changes (development)")
    serve.add_argument("--allow-remote", action="store_true", help="Explicitly allow a non-loopback API bind")

    dev = sub.add_parser("dev", help="Run the API (auto-reload) and the workbench UI dev server together")
    dev.add_argument("--host", default=settings.host)
    dev.add_argument("--port", type=int, default=settings.port)
    dev.add_argument("--ui-port", type=int, default=settings.ui_port)
    dev.add_argument("--allow-remote", action="store_true", help="Explicitly allow a non-loopback API bind")

    spec = sub.add_parser("openapi", help="Write the OpenAPI spec the frontend client is generated from")
    spec.add_argument("--out", type=Path, default=FRONTEND_DIR / "openapi.json")

    sub.add_parser("mcp", help="Run the WeightForge Model Context Protocol (MCP) server over stdio")
    sub.add_parser("setup", help="Initialize WeightForge data directory, bearer token, and starter datasets")

    args = parser.parse_args()
    if args.command in {"serve", "dev"}:
        try:
            loopback = ipaddress.ip_address(args.host).is_loopback
        except ValueError:
            loopback = args.host.lower() == "localhost"
        if not loopback:
            if not args.allow_remote:
                parser.error("A non-loopback bind requires --allow-remote")
            print(
                "WARNING: API accessible remotely. Use a trusted network and protect the bearer token.", file=sys.stderr
            )
    if args.command == "serve":
        settings.ensure_dirs()
        print(f"WeightForge data directory: {settings.data_dir}")
        uvicorn.run("weightforge.main:app", host=args.host, port=args.port, reload=args.reload, access_log=False)
    elif args.command == "dev":
        settings.ensure_dirs()
        print(f"WeightForge data directory: {settings.data_dir}")
        print(f"Workbench UI: http://127.0.0.1:{args.ui_port}")
        _run_dev(args.host, args.port, args.ui_port)
    elif args.command == "openapi":
        _write_openapi(args.out)
    elif args.command == "mcp":
        import asyncio

        from weightforge.orchestrator.mcp_server import run_mcp_stdio_loop

        asyncio.run(run_mcp_stdio_loop())
    elif args.command == "setup":
        from weightforge.core.auth import get_auth_token
        from weightforge.datasets.router import import_starter
        from weightforge.orchestrator.db_models import run_migrations_sync

        settings.ensure_dirs()
        run_migrations_sync()
        token = get_auth_token()
        for key in ("factual", "preferences", "code", "safety"):
            import_starter(key)
        print(f"WeightForge setup complete at: {settings.data_dir}")
        print(f"Bearer token initialized ({len(token)} chars) and 4 starter datasets imported.")


if __name__ == "__main__":
    main()

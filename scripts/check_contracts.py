"""Fail on stale generated contracts without modifying the working tree."""

import json
import shutil
import subprocess
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


def check_openapi(path: Path, schema: dict) -> None:
    expected = json.dumps(schema, indent=2, sort_keys=True) + "\n"
    if not path.is_file() or path.read_text(encoding="utf-8") != expected:
        raise ValueError("Stale frontend/openapi.json. Run weightforge openapi and npm --prefix frontend run gen:api.")


def main() -> None:
    from weightforge.main import app

    check_openapi(ROOT / "frontend/openapi.json", app.openapi())
    npm = shutil.which("npm")
    if npm is None:
        raise RuntimeError("npm is required to check the generated TypeScript contract")
    subprocess.run([npm, "--prefix", "frontend", "run", "check:api"], cwd=ROOT, check=True)
    print("OpenAPI and TypeScript contracts match the backend.")


if __name__ == "__main__":
    main()

"""Version evidence for scientific outputs; source metadata is absent in installed wheels."""

import subprocess
from importlib.metadata import version
from pathlib import Path


def source_provenance() -> dict[str, str]:
    result = {
        "weightforge_version": version("weightforge"),
        "source_commit": "unavailable",
        "dirty_worktree": "unknown",
    }
    root = Path(__file__).resolve().parents[2]
    if not (root / ".git").exists():
        return result
    try:
        result["source_commit"] = subprocess.check_output(
            ["git", "rev-parse", "HEAD"], cwd=root, text=True, stderr=subprocess.DEVNULL, timeout=5
        ).strip()
        result["dirty_worktree"] = str(
            bool(
                subprocess.check_output(
                    ["git", "status", "--porcelain", "--untracked-files=normal"],
                    cwd=root,
                    text=True,
                    stderr=subprocess.DEVNULL,
                    timeout=5,
                ).strip()
            )
        )
    except (OSError, subprocess.SubprocessError):
        pass
    return result

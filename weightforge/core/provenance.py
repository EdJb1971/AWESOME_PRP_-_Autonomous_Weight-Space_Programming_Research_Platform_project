"""Version evidence for scientific outputs; source metadata is absent in installed wheels."""

import subprocess
from importlib.metadata import version
from pathlib import Path

from weightforge.core.singletons import singleton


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
                    ["git", "--no-optional-locks", "status", "--porcelain", "--untracked-files=normal"],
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


@singleton
def get_source_provenance() -> dict[str, str]:
    """Record source once for the loaded service; code reload/reset starts a new snapshot.

    Git commits or working-tree edits after Python imports do not replace already-loaded code.
    Config/tokenizer and live tensor evidence remain fresh on every operation.
    """
    return {**source_provenance(), "source_snapshot_scope": "first_result_after_service_reset"}

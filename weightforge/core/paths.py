"""The single gate for every filesystem path that comes from outside the process."""

import os
from collections.abc import Sequence
from pathlib import Path, PureWindowsPath
from typing import Union

from weightforge.core.errors import Invalid, NotFound

PathLike = Union[str, "os.PathLike[str]"]


class PathNotAllowedError(Invalid):
    """Raised when a path is malformed or resolves outside the permitted roots."""


def _within(path: Path, root: Path) -> bool:
    return path == root or path.is_relative_to(root)


def safe_path(
    raw: PathLike,
    roots: Sequence[Path],
    *,
    base: Path | None = None,
    must_exist: bool = True,
) -> Path:
    """Resolve ``raw`` and return it only if it lies inside one of ``roots``.

    Relative paths are joined to ``base``. Symlinks are resolved before the check,
    so a link inside a root that points outside it is rejected. Absolute paths on
    a different drive, UNC share or device namespace than every root are rejected
    before the filesystem is touched (no network lookups for ``\\\\server\\share``).
    """
    text = os.fspath(raw)
    if not text or not text.strip():
        raise PathNotAllowedError("Path cannot be empty")
    if "\x00" in text:
        raise PathNotAllowedError("Path contains a NUL byte")
    if not roots:
        raise PathNotAllowedError("No permitted directories are configured")

    resolved_roots = [Path(r).resolve() for r in roots]
    foreign_drive = PureWindowsPath(text).drive
    if foreign_drive and not any(
        foreign_drive.lower() == PureWindowsPath(str(r)).drive.lower() for r in resolved_roots
    ):
        raise PathNotAllowedError(f"Path '{text}' is outside permitted directories")
    candidate = Path(text)
    if not candidate.is_absolute():
        if base is None:
            raise PathNotAllowedError(f"Relative path '{text}' is not allowed here")
        candidate = Path(base) / candidate

    # Any drive / share / device prefix (including drive-relative "Z:x") must match a root's.
    if candidate.anchor and not any(candidate.anchor.lower() == r.anchor.lower() for r in resolved_roots):
        raise PathNotAllowedError(f"Path '{text}' is outside permitted directories")

    resolved = candidate.resolve()
    if not any(_within(resolved, r) for r in resolved_roots):
        raise PathNotAllowedError(f"Path '{text}' is outside permitted directories")
    if must_exist and not resolved.exists():
        raise NotFound(f"Path not found: {resolved}")
    return resolved

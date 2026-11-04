"""One bearer dependency and an atomically published, per-install secret."""

import os
import secrets
import tempfile
from pathlib import Path
from typing import Annotated

from fastapi import Depends
from fastapi.security import HTTPAuthorizationCredentials, HTTPBearer

from weightforge.config import get_settings
from weightforge.core.errors import Unauthorized
from weightforge.core.singletons import singleton

bearer = HTTPBearer(auto_error=False)


def _read_token(path: Path) -> str:
    if path.is_symlink() or not path.is_file() or path.stat().st_size > 4096:
        raise RuntimeError(f"Invalid token file: {path}. Remove it to generate a new token.")
    token = path.read_text(encoding="utf-8").strip()
    if len(token) < 32 or not token.isascii() or any(c.isspace() for c in token):
        raise RuntimeError(f"Invalid token file: {path}. Remove it to generate a new token.")
    return token


@singleton
def get_auth_token() -> str:
    settings = get_settings()
    if settings.auth_token is not None:
        return settings.auth_token
    settings.ensure_dirs()
    target = settings.data_dir / "auth-token"
    if target.exists() or target.is_symlink():
        return _read_token(target)
    # Write completely before publishing; another process can only see a complete
    # token. Linking never replaces an existing token. mkstemp uses mode 0600 on POSIX.
    fd, raw_path = tempfile.mkstemp(prefix=".auth-", dir=settings.data_dir)
    temporary = Path(raw_path)
    try:
        with os.fdopen(fd, "w", encoding="utf-8") as stream:
            stream.write(secrets.token_urlsafe(32) + "\n")
            stream.flush()
            os.fsync(stream.fileno())
        try:
            os.link(temporary, target)
        except FileExistsError:
            pass
        return _read_token(target)
    finally:
        temporary.unlink(missing_ok=True)


def require_token(
    credentials: Annotated[HTTPAuthorizationCredentials | None, Depends(bearer)],
) -> None:
    if credentials is None or not secrets.compare_digest(
        credentials.credentials.encode("utf-8"), get_auth_token().encode("utf-8")
    ):
        raise Unauthorized("A valid bearer token is required.")

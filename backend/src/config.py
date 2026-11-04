"""Central configuration for the WeightForge backend.

Every tunable value is read here, from environment variables prefixed with
``WEIGHTFORGE_`` (or a ``.env`` file). No other module reads ``os.environ``.
All files the backend writes (database, exports, caches) live under ``data_dir``.
"""
from pathlib import Path
from typing import List, Optional

from pydantic import Field
from pydantic_settings import BaseSettings, SettingsConfigDict

from backend.src.core.singletons import singleton


def _default_data_dir() -> Path:
    return Path.home() / ".weightforge"


class Settings(BaseSettings):
    model_config = SettingsConfigDict(
        env_prefix="WEIGHTFORGE_",
        env_file=".env",
        env_file_encoding="utf-8",
        extra="ignore",
    )

    data_dir: Path = Field(default_factory=_default_data_dir, description="Root for all files the backend writes")
    database_url: Optional[str] = Field(None, description="SQLAlchemy async URL; defaults to SQLite inside data_dir")
    allowed_model_dirs: List[Path] = Field(
        default_factory=list, description="Extra directories checkpoints may be read from (JSON list in env)"
    )

    host: str = Field("127.0.0.1", description="API bind address")
    port: int = Field(8000, description="API port")
    ui_port: int = Field(5280, description="Workbench dev-server port (`weightforge dev`); not Vite's 5173, to avoid clashes")
    # Replaced by a generated per-install token in Slice 0.4.
    auth_token: str = Field("valid-secret-key", description="Bearer token required by every API route")
    cors_origins: List[str] = Field(
        default_factory=lambda: [
            "http://localhost:5280",
            "http://127.0.0.1:5280",
        ]
    )

    device: Optional[str] = Field(None, description="Preferred torch device (cuda:0, mps, cpu); auto-detected if unset")
    max_vram_mb: float = Field(7680.0, description="VRAM ceiling in MB")
    max_ram_mb: float = Field(15360.0, description="Host RAM ceiling in MB")

    @property
    def models_dir(self) -> Path:
        return self.data_dir / "models"

    @property
    def exports_dir(self) -> Path:
        return self.data_dir / "exports"

    def resolved_database_url(self) -> str:
        if self.database_url:
            return self.database_url
        return f"sqlite+aiosqlite:///{(self.data_dir / 'weightforge.db').as_posix()}"

    def ensure_dirs(self) -> None:
        for directory in (self.data_dir, self.models_dir, self.exports_dir):
            directory.mkdir(parents=True, exist_ok=True)


@singleton
def get_settings() -> Settings:
    return Settings()

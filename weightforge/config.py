"""Central configuration for the WeightForge backend.

Every tunable value is read here, from environment variables prefixed with
``WEIGHTFORGE_`` (or a ``.env`` file). No other module reads ``os.environ``.
All files the backend writes (database, exports, caches) live under ``data_dir``.
"""

from pathlib import Path

from pydantic import Field, field_validator
from pydantic_settings import BaseSettings, SettingsConfigDict

from weightforge.core.singletons import singleton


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
    database_url: str | None = Field(None, description="SQLAlchemy async URL; defaults to SQLite inside data_dir")
    allowed_model_dirs: list[Path] = Field(
        default_factory=list, description="Extra directories checkpoints may be read from (JSON list in env)"
    )

    host: str = Field("127.0.0.1", description="API bind address")
    port: int = Field(8000, description="API port")
    ui_port: int = Field(
        5280, description="Workbench dev-server port (`weightforge dev`); not Vite's 5173, to avoid clashes"
    )
    auth_token: str | None = Field(
        None,
        min_length=32,
        max_length=4096,
        description="Optional bearer override; otherwise generated in data_dir/auth-token",
    )
    max_request_body_bytes: int = Field(2 * 1024 * 1024, ge=1, description="Global request body cap")
    request_body_limits: dict[str, int] = Field(default_factory=dict, description="Smaller per-path body caps in bytes")
    cors_origins: list[str] = Field(
        default_factory=lambda: [
            "http://localhost:5280",
            "http://127.0.0.1:5280",
        ]
    )

    device: str | None = Field(None, description="Preferred torch device (cuda:0, mps, cpu); auto-detected if unset")
    max_vram_mb: float = Field(7680.0, description="VRAM ceiling in MB")
    max_ram_mb: float = Field(15360.0, description="Host RAM ceiling in MB")
    empirical_model_dir: Path | None = Field(None, description="Local GPT-2 small directory for offline T2 comparisons")
    empirical_lens_late_min: float = Field(
        0.5, ge=0, le=1, description="T2 lower expectation for normalized first top-5 lens entry"
    )
    max_patch_blob_bytes: int = Field(512 * 1024**2, ge=1024, description="Maximum stored patch-value payload size")
    max_patch_journal_bytes: int = Field(8 * 1024**2, ge=1024, le=64 * 1024**2)
    max_patch_restore_bytes: int = Field(1024**3, ge=1024, description="CPU before/after staging budget for restore")
    max_active_patches: int = Field(128, ge=1, le=4096, description="Active patch limit per model")
    max_factor_upload_bytes: int = Field(64 * 1024**2, ge=1024, le=512 * 1024**2)
    max_checkpoint_save_bytes: int = Field(4 * 1024**3, ge=1024, le=64 * 1024**3)
    checkpoint_shard_bytes: int = Field(256 * 1024**2, ge=1024, le=4 * 1024**3)
    max_dataset_upload_bytes: int = Field(10 * 1024**2, ge=1, le=256 * 1024**2)
    max_dataset_line_bytes: int = Field(64 * 1024, ge=1, le=1024**2)
    max_dataset_records: int = Field(10000, ge=1, le=100000)
    max_registered_datasets: int = Field(1000, ge=1, le=10000)
    max_evaluation_examples: int = Field(256, ge=1, le=4096)
    max_evaluation_context_tokens: int = Field(256, ge=8, le=4096)
    max_evaluation_logit_bytes: int = Field(256 * 1024**2, ge=1024, le=4 * 1024**3)
    max_evaluation_reports: int = Field(1000, ge=1, le=10000)
    max_control_elements: int = Field(16384, ge=1, le=65536)
    max_control_staging_bytes: int = Field(1024**3, ge=1024, le=4 * 1024**3)
    max_control_forward_invocations: int = Field(8192, ge=1, le=262144)
    max_test_exposures: int = Field(
        3, ge=1, le=100, description="Maximum final-evaluation exposures per locked test split"
    )
    max_wfpatch_upload_bytes: int = Field(
        64 * 1024**2, ge=1024, le=512 * 1024**2, description="Maximum .wfpatch zip upload size"
    )
    max_wfpatch_uncompressed_bytes: int = Field(
        128 * 1024**2, ge=1024, le=1024**3, description="Maximum .wfpatch total uncompressed size"
    )
    max_wfpatch_compression_ratio: float = Field(
        50.0, ge=1.0, le=1000.0, description="Maximum zip compression ratio (zip-bomb guard)"
    )
    max_tensor_cache_mb: float = Field(
        256.0, gt=0.0, le=65536.0, description="In-memory LRU tensor slice cache ceiling in MB"
    )
    max_activation_cache_files: int = Field(
        64, ge=1, le=10000, description="Maximum on-disk activation snapshot files before unpinned LRU eviction"
    )
    max_steering_vector_files: int = Field(
        128, ge=1, le=10000, description="Maximum on-disk steering direction files before unpinned LRU eviction"
    )
    gemini_api_key: str | None = Field(
        None, description="Optional Gemini API key for the built-in research agent (WEIGHTFORGE_GEMINI_API_KEY)"
    )
    gemini_model: str = Field(
        "gemini-2.5-pro", min_length=1, max_length=128, description="Default Gemini model for the research agent"
    )
    local_llm_url: str | None = Field(
        None, description="Optional localhost OpenAI/Ollama-compatible endpoint for local-model agent execution"
    )
    local_llm_model: str = Field(
        "local-model", min_length=1, max_length=128, description="Model name when using local_llm_url"
    )
    llama_quantize_binary: Path | None = Field(
        None, description="Optional path to llama-quantize binary for external GGUF quantization"
    )
    ollama_binary: Path | None = Field(None, description="Optional path to ollama CLI binary for running ollama create")

    @field_validator("auth_token")
    @classmethod
    def validate_token(cls, value: str | None) -> str | None:
        if value is not None and (not value.isascii() or any(c.isspace() for c in value)):
            raise ValueError("Auth token must be ASCII without whitespace")
        return value

    @field_validator("request_body_limits")
    @classmethod
    def validate_body_limits(cls, value: dict[str, int]) -> dict[str, int]:
        if any(not path.startswith("/") or cap < 1 for path, cap in value.items()):
            raise ValueError("Body limits require absolute URL paths and positive byte caps")
        return value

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

"""Fail closed until GGUF/Ollama conversion has independent runtime validation."""

from starlette.concurrency import run_in_threadpool

from weightforge.core.errors import Invalid, NotFound
from weightforge.core.errors import NotImplemented as FeatureUnavailable
from weightforge.core.singletons import singleton
from weightforge.hardware.schemas import ExportResult, ExportSpec
from weightforge.runtime.models import get_model_runtime


class ModelFormatAdapter:
    """Keep the export API without publishing non-compliant model artifacts."""

    async def export_checkpoint(self, model_id: str, format_spec: ExportSpec) -> ExportResult:
        return await run_in_threadpool(self._export_sync, model_id, format_spec)

    def _export_sync(self, model_id: str, spec: ExportSpec) -> ExportResult:
        if spec.target_format.lower().strip() not in {"gguf", "ollama"}:
            raise Invalid("Unsupported export format. Expected gguf or ollama.")
        try:
            get_model_runtime().get(model_id)
        except NotFound as exc:
            raise NotFound(f"Loaded runtime model '{model_id}' is required for GGUF/Ollama export.") from exc
        raise FeatureUnavailable(
            "GGUF/Ollama export is unavailable pending compliant tensor encoding, architecture/tokenizer metadata, "
            "and verification in an independent runtime. Use the safetensors checkpoint save endpoint instead."
        )


@singleton
def get_format_adapter() -> ModelFormatAdapter:
    return ModelFormatAdapter()

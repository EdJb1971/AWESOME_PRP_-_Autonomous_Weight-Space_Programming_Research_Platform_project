"""Export capability boundary; real GGUF/Ollama tooling ships in Phase 8."""

from typing import NoReturn

from weightforge.core.errors import NotImplemented as FeatureUnavailable
from weightforge.core.singletons import singleton
from weightforge.hardware.schemas import ExportSpec


class ModelFormatAdapter:
    async def export_checkpoint(self, model_id: str, format_spec: ExportSpec) -> NoReturn:
        raise FeatureUnavailable(
            "GGUF and Ollama export are unavailable until real conversion and parity checks ship in Phase 8."
        )


@singleton
def get_format_adapter() -> ModelFormatAdapter:
    return ModelFormatAdapter()

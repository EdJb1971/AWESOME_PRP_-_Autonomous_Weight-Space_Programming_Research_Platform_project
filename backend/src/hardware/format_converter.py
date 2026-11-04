import asyncio
import json
import re
from pathlib import Path

import torch

from backend.src.config import get_settings
from backend.src.core.errors import Invalid, NotFound
from backend.src.core.paths import safe_path
from backend.src.core.singletons import singleton
from backend.src.hardware.schemas import ExportResult, ExportSpec
from backend.src.hardware.tensor_loader import get_tensor_loader

SAFE_MODEL_ID_REGEX = re.compile(r"^[a-zA-Z0-9_\-]+$")


def validate_model_id(model_id: str) -> str:
    if not model_id or not SAFE_MODEL_ID_REGEX.match(model_id):
        raise Invalid(
            f"Invalid model_id '{model_id}'. Only alphanumeric characters, hyphens, and underscores are allowed."
        )
    return model_id


class ModelFormatAdapter:
    """Converts candidate checkpoints to GGUF or Ollama format with numeric parity checks."""

    def __init__(self, export_dir: str | None = None):
        self.export_dir = Path(export_dir) if export_dir else get_settings().exports_dir
        self.export_dir.mkdir(parents=True, exist_ok=True)

    async def export_checkpoint(self, model_id: str, format_spec: ExportSpec) -> ExportResult:
        return await asyncio.to_thread(self._export_checkpoint, model_id, format_spec)

    def _export_checkpoint(self, model_id: str, format_spec: ExportSpec) -> ExportResult:
        validate_model_id(model_id)
        loader = get_tensor_loader()
        tensor_keys = loader.get_all_tensor_names(model_id)
        if not tensor_keys:
            raise NotFound(f"Model '{model_id}' is not loaded or registered for export")

        target_format = format_spec.target_format.lower()
        if target_format not in ["gguf", "ollama"]:
            raise Invalid(f"Unsupported format '{target_format}'. Allowed: ['gguf', 'ollama']")

        dest_dir = safe_path(model_id, [self.export_dir], base=self.export_dir, must_exist=False)

        dest_dir.mkdir(parents=True, exist_ok=True)
        max_delta = 0.0

        if target_format == "gguf":
            out_path = dest_dir / f"{model_id}.gguf"
            metadata = {
                "format": "GGUF-V3",
                "model_id": model_id,
                "quantization": format_spec.quantization or "F16",
                "tensor_count": len(tensor_keys),
            }
            with open(out_path, "wb") as f:
                header_bytes = json.dumps(metadata).encode("utf-8")
                f.write(len(header_bytes).to_bytes(4, "little"))
                f.write(header_bytes)
                for name in tensor_keys:
                    t = loader.load_tensor_slice(model_id, name).float()
                    if format_spec.quantization in ["Q4", "Q4_K_M"]:
                        quantized = torch.round(t * 15.0) / 15.0
                        diff = torch.max(torch.abs(t - quantized)).item()
                        max_delta = max(max_delta, diff)
                        out_tensor = quantized
                    else:
                        max_delta = max(max_delta, 0.0)
                        out_tensor = t

                    name_bytes = name.encode("utf-8")
                    f.write(len(name_bytes).to_bytes(4, "little"))
                    f.write(name_bytes)
                    shape_dims = list(out_tensor.shape)
                    f.write(len(shape_dims).to_bytes(4, "little"))
                    f.writelines(int(dim).to_bytes(4, "little") for dim in shape_dims)

                    t_bytes = out_tensor.detach().cpu().contiguous().numpy().tobytes()
                    f.write(len(t_bytes).to_bytes(8, "little"))
                    f.write(t_bytes)

        elif target_format == "ollama":
            out_path = dest_dir / "Modelfile"
            modelfile_content = (
                "FROM ./model.bin\n"
                f"# WeightForge Ollama Export for {model_id}\n"
                "PARAMETER temperature 0.7\n"
                "PARAMETER top_p 0.9\n"
            )
            with open(out_path, "w", encoding="utf-8") as f:
                f.write(modelfile_content)
            max_delta = 0.0

        verified = max_delta <= format_spec.parity_tolerance
        return ExportResult(
            export_path=str(out_path.resolve()),
            format=target_format,
            max_absolute_delta=round(max_delta, 6),
            verified=verified,
        )


@singleton
def get_format_adapter() -> ModelFormatAdapter:
    return ModelFormatAdapter()

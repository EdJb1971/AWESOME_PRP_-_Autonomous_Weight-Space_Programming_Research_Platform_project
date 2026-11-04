import json
import uuid
from typing import Optional

from safetensors import SafetensorError

from backend.src.core.errors import Invalid, NotFound
from backend.src.core.singletons import singleton
from backend.src.hardware.memory_guard import get_memory_guard
from backend.src.hardware.schemas import ModelArchitectureManifest
from backend.src.hardware.tensor_loader import get_tensor_loader, validate_checkpoint_path


class UniversalModelInspector:
    """Discovers model architecture layout and lists layers without full tensor memory loading."""

    def __init__(self):
        self.loader = get_tensor_loader()
        self.guard = get_memory_guard()

    async def inspect_architecture(self, checkpoint_path: str, model_id: Optional[str] = None) -> ModelArchitectureManifest:
        valid_path = validate_checkpoint_path(checkpoint_path)

        if not model_id:
            model_id = f"wf-{valid_path.stem}-{uuid.uuid4().hex[:6]}"

        try:
            manifest = self.loader.register_model_checkpoint(model_id=model_id, checkpoint_path=str(valid_path))
        except FileNotFoundError as exc:
            raise NotFound("Checkpoint file not found.") from exc
        except (SafetensorError, json.JSONDecodeError) as exc:
            raise Invalid("Malformed checkpoint data.") from exc
        return manifest


@singleton
def get_model_inspector() -> UniversalModelInspector:
    return UniversalModelInspector()

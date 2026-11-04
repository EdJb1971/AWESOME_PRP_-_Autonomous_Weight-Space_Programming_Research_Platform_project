import json
import uuid

from safetensors import SafetensorError

from weightforge.core.errors import Invalid, NotFound
from weightforge.core.singletons import singleton
from weightforge.hardware.memory_guard import get_memory_guard
from weightforge.hardware.schemas import ModelArchitectureManifest
from weightforge.hardware.tensor_loader import get_tensor_loader, validate_checkpoint_path


class UniversalModelInspector:
    """Discovers model architecture layout and lists layers without full tensor memory loading."""

    def __init__(self):
        self.loader = get_tensor_loader()
        self.guard = get_memory_guard()

    async def inspect_architecture(
        self, checkpoint_path: str, model_id: str | None = None, *, allow_pickle: bool = False
    ) -> ModelArchitectureManifest:
        valid_path = validate_checkpoint_path(checkpoint_path)

        if not model_id:
            model_id = f"wf-{valid_path.stem}-{uuid.uuid4().hex[:6]}"

        try:
            manifest = self.loader.register_model_checkpoint(
                model_id=model_id, checkpoint_path=str(valid_path), allow_pickle=allow_pickle
            )
        except FileNotFoundError as exc:
            raise NotFound("Checkpoint file not found.") from exc
        except (SafetensorError, json.JSONDecodeError) as exc:
            raise Invalid("Malformed checkpoint data.") from exc
        return manifest


@singleton
def get_model_inspector() -> UniversalModelInspector:
    return UniversalModelInspector()

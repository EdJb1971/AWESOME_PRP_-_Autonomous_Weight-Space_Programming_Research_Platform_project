import uuid
from typing import Optional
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

        manifest = self.loader.register_model_checkpoint(model_id=model_id, checkpoint_path=str(valid_path))
        return manifest


def get_model_inspector() -> UniversalModelInspector:
    global _default_inspector
    if "_default_inspector" not in globals():
        _default_inspector = UniversalModelInspector()
    return _default_inspector

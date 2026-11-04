import torch

from weightforge.core.errors import Invalid
from weightforge.core.singletons import singleton
from weightforge.hardware.memory_guard import get_memory_guard
from weightforge.hardware.schemas import TensorSpectralSummary
from weightforge.hardware.tensor_loader import get_tensor_loader
from weightforge.inspection.summary_generator import get_summary_generator


class UniversalTensorAnalyzer:
    """Computes norms, sparsity, outlier counts, and singular value summaries."""

    def __init__(self):
        self.loader = get_tensor_loader()
        self.guard = get_memory_guard()
        self.summary_generator = get_summary_generator()

    async def analyze_tensor(self, model_id: str, tensor_name: str, max_svd: int = 8) -> TensorSpectralSummary:
        raw_tensor = self.loader.load_tensor_slice(model_id, tensor_name)
        tensor = await self.guard.allocate_tensor_slice(tensor_name, raw_tensor, device="cpu")

        tensor_f = tensor.float()
        total_elements = tensor_f.numel()
        if total_elements == 0:
            raise Invalid(f"Tensor '{tensor_name}' contains zero elements")

        shape = list(tensor_f.shape)
        sparsity_ratio = float((torch.abs(tensor_f) < 1e-7).sum().item()) / total_elements
        l1_norm = float(torch.norm(tensor_f, p=1).item())
        l2_norm = float(torch.norm(tensor_f, p=2).item())

        mean = float(torch.mean(tensor_f).item())
        std = float(torch.std(tensor_f).item()) if total_elements > 1 else 0.0
        if std > 1e-8:
            outliers = (torch.abs(tensor_f - mean) > 3.0 * std).sum().item()
            outlier_ratio = float(outliers) / total_elements
        else:
            outlier_ratio = 0.0

        singular_values: list[float] = []
        try:
            if tensor_f.ndim == 1:
                mat = tensor_f.unsqueeze(0)
            elif tensor_f.ndim > 2:
                mat = tensor_f.reshape(tensor_f.shape[0], -1)
            else:
                mat = tensor_f

            svd_res = torch.linalg.svdvals(mat)
            singular_values = [round(float(v), 4) for v in svd_res[:max_svd].tolist()]
        except (torch.linalg.LinAlgError, RuntimeError):
            singular_values = []

        compact_summary = self.summary_generator.generate_compact_tokens(
            tensor_name=tensor_name,
            shape=shape,
            sparsity_ratio=sparsity_ratio,
            l1_norm=l1_norm,
            l2_norm=l2_norm,
            outlier_ratio=outlier_ratio,
            singular_values=singular_values,
        )

        return TensorSpectralSummary(
            tensor_name=tensor_name,
            shape=shape,
            sparsity_ratio=round(sparsity_ratio, 4),
            l1_norm=round(l1_norm, 4),
            l2_norm=round(l2_norm, 4),
            outlier_ratio=round(outlier_ratio, 4),
            singular_values=singular_values,
            compact_summary_tokens=compact_summary,
        )


@singleton
def get_tensor_analyzer() -> UniversalTensorAnalyzer:
    return UniversalTensorAnalyzer()

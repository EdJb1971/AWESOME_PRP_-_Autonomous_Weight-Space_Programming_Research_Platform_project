import torch

from weightforge.core.errors import DomainError, Invalid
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

    async def analyze_tensor(
        self,
        model_id: str,
        tensor_name: str,
        max_svd: int = 8,
        *,
        exact_svd: bool = False,
    ) -> TensorSpectralSummary:
        raw_tensor = self.loader.load_tensor_slice(model_id, tensor_name)
        tensor = await self.guard.allocate_tensor_slice((model_id, tensor_name), raw_tensor, device="cpu")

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
        svd_method = "exact"
        if tensor_f.ndim == 1:
            mat = tensor_f.unsqueeze(0)
        elif tensor_f.ndim > 2:
            mat = tensor_f.reshape(tensor_f.shape[0], -1)
        else:
            mat = tensor_f

        min_dim = min(mat.shape[0], mat.shape[1])
        use_lowrank = (not exact_svd) and min_dim >= 64 and max_svd < min_dim
        try:
            if use_lowrank:
                svd_method = "truncated_lowrank"
                gen = torch.Generator(device="cpu").manual_seed(0)
                _, svd_res, _ = torch.svd_lowrank(mat, q=min(min_dim, max(max_svd + 4, max_svd)), niter=2, M=None)
                _ = gen
            else:
                svd_res = torch.linalg.svdvals(mat)
            singular_values = [round(float(v), 4) for v in svd_res[:max_svd].tolist()]
        except (torch.linalg.LinAlgError, RuntimeError):
            singular_values = []

        # Value histogram (16 bins)
        flat = tensor_f.reshape(-1)
        min_v = float(flat.min().item())
        max_v = float(flat.max().item())
        if max_v <= min_v:
            min_v -= 0.5
            max_v += 0.5
        hist_counts = [int(c) for c in torch.histc(flat, bins=16, min=min_v, max=max_v).tolist()]
        step = (max_v - min_v) / 16.0
        hist_edges = [round(min_v + i * step, 5) for i in range(17)]

        # Row and column L2 norm heatmaps (up to 16 buckets each)
        def _bucket_norms(norms_1d: torch.Tensor, max_buckets: int = 16) -> list[float]:
            n = int(norms_1d.numel())
            if n == 0:
                return []
            if n <= max_buckets:
                return [round(float(v), 4) for v in norms_1d.tolist()]
            chunks = torch.chunk(norms_1d, max_buckets)
            return [round(float(c.mean().item()), 4) for c in chunks if c.numel() > 0]

        row_norms = _bucket_norms(torch.linalg.vector_norm(mat, ord=2, dim=1))
        col_norms = _bucket_norms(torch.linalg.vector_norm(mat, ord=2, dim=0))

        # Patched cells overlay from active patch stack
        patched_elements = 0
        patched_coordinates: list[list[int]] = []
        try:
            import numpy as np

            from weightforge.transforms.payloads import load_payload
            from weightforge.transforms.rollback_manager import get_rollback_manager

            canonical = self.loader.canonical_name(model_id, tensor_name)
            stack = get_rollback_manager().stack(model_id)
            seen_coords: set[tuple[int, ...]] = set()
            for rec in stack.patches:
                if rec.target_layer == canonical:
                    patched_elements += rec.touched_elements
                    if rec.storage == "sparse" and len(seen_coords) < 64:
                        payload = load_payload(rec)
                        idx_arr = payload["indices"].numpy()[: 64 - len(seen_coords)]
                        if rec.shape:
                            coords = np.stack(np.unravel_index(idx_arr, rec.shape), axis=1).tolist()
                            for c in coords:
                                tup = tuple(int(x) for x in c)
                                if tup not in seen_coords and len(seen_coords) < 64:
                                    seen_coords.add(tup)
                                    patched_coordinates.append(list(tup))
        except (DomainError, RuntimeError, ValueError, KeyError):
            pass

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
            svd_method=svd_method,
            histogram_counts=hist_counts,
            histogram_edges=hist_edges,
            row_norms=row_norms,
            col_norms=col_norms,
            patched_elements=patched_elements,
            patched_coordinates=patched_coordinates,
            compact_summary_tokens=compact_summary,
        )


@singleton
def get_tensor_analyzer() -> UniversalTensorAnalyzer:
    return UniversalTensorAnalyzer()

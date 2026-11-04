from typing import List


class CompactSummaryGenerator:
    """Builds token-bounded compact representations of spectral tensor statistics for agent contexts."""

    def __init__(self, max_token_budget: int = 256):
        self.max_token_budget = max_token_budget

    def generate_compact_tokens(
        self,
        tensor_name: str,
        shape: List[int],
        sparsity_ratio: float,
        l1_norm: float,
        l2_norm: float,
        outlier_ratio: float,
        singular_values: List[float],
    ) -> str:
        svd_str = ",".join(f"{v:.3f}" for v in singular_values[:6])
        summary = (
            f"TENSOR<{tensor_name}> shape={shape} "
            f"L1={l1_norm:.2e} L2={l2_norm:.2e} "
            f"sparse={sparsity_ratio:.2%} outlier={outlier_ratio:.2%} "
            f"svd=[{svd_str}]"
        )
        if len(summary) > self.max_token_budget * 4:
            summary = summary[: self.max_token_budget * 4 - 3] + "..."
        return summary


def get_summary_generator() -> CompactSummaryGenerator:
    global _default_generator
    if "_default_generator" not in globals():
        _default_generator = CompactSummaryGenerator()
    return _default_generator

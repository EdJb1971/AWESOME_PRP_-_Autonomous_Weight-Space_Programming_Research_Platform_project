"""T2 demonstration (Slice 8.1): GPT-2 small unquantised and quantized GGUF export parity report."""

import pytest
import torch

from weightforge.config import get_settings
from weightforge.hardware.format_converter import get_format_adapter
from weightforge.hardware.schemas import ExportSpec
from weightforge.runtime.models import get_model_runtime
from weightforge.runtime.schemas import LoadModelRequest

pytestmark = pytest.mark.empirical


@pytest.mark.asyncio
async def test_gpt2_gguf_export_parity_t2(empirical_report):
    settings = get_settings()
    path = settings.empirical_model_dir
    if path is None or not path.is_dir():
        empirical_report({"available": 0}, seeds=[0])
        pytest.skip("Configure a local GPT-2 small directory to record GGUF export parity")
    settings.allowed_model_dirs.append(path)
    previous_threads = torch.get_num_threads()
    try:
        torch.set_num_threads(2)
        handle = get_model_runtime().load(LoadModelRequest(checkpoint_path=str(path), device="cpu"))
        adapter = get_format_adapter()
        f16_res = await adapter.export_checkpoint(
            handle.model_id,
            ExportSpec(
                model_id=handle.model_id,
                target_format="gguf",
                quantization="F16",
                parity_tolerance=1e-2,
                prompts=["The capital of France is", "The Eiffel Tower is in"],
            ),
        )
        q8_res = await adapter.export_checkpoint(
            handle.model_id,
            ExportSpec(
                model_id=handle.model_id,
                target_format="gguf",
                quantization="Q8_0",
                parity_tolerance=1e-1,
                prompts=["The capital of France is", "The Eiffel Tower is in"],
            ),
        )
        empirical_report(
            {
                "available": 1,
                "f16_top1_agreement": f16_res.parity.top1_agreement,
                "f16_max_abs_logit_delta": f16_res.parity.max_abs_logit_delta,
                "q8_top1_agreement": q8_res.parity.top1_agreement,
                "q8_max_abs_logit_delta": q8_res.parity.max_abs_logit_delta,
            },
            tolerance_band={"f16_top1_agreement": [1.0, 1.0]},
            seeds=[0],
        )
    finally:
        torch.set_num_threads(previous_threads)

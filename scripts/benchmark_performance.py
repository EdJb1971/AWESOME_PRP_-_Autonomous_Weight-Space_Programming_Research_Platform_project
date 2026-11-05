"""Measure WeightForge performance benchmarks and render a Markdown table for README.md (Slice 7.3)."""

import argparse
import asyncio
import json
import tempfile
import time
from pathlib import Path
from typing import Any

import torch
from safetensors.torch import save_file

from weightforge.activations.real_tracer import RealTraceRequest, trace_real_model
from weightforge.config import get_settings
from weightforge.hardware.tensor_loader import get_tensor_loader
from weightforge.inspection.tensor_analyzer import get_tensor_analyzer
from weightforge.runtime.models import get_model_runtime
from weightforge.runtime.schemas import LoadModelRequest


async def run_benchmarks() -> dict[str, Any]:
    torch.use_deterministic_algorithms(True)
    settings = get_settings()
    with tempfile.TemporaryDirectory() as tmp:
        tmp_path = Path(tmp)
        settings.allowed_model_dirs.append(tmp_path)

        # 1. Header-only safetensors enumeration
        st_file = tmp_path / "bench_headers.safetensors"
        tensors = {f"layer.{i}.weight": torch.randn(256, 256, dtype=torch.float32) for i in range(16)}
        save_file(tensors, str(st_file))
        t0 = time.perf_counter()
        manifest = get_tensor_loader().register_model_checkpoint("bench-headers", str(st_file))
        header_ms = (time.perf_counter() - t0) * 1000.0

        # 2. Truncated low-rank SVD vs exact SVD on a 256x256 matrix
        analyzer = get_tensor_analyzer()
        t0 = time.perf_counter()
        lowrank_summary = await analyzer.analyze_tensor("bench-headers", "layer.0.weight", 8, exact_svd=False)
        lowrank_svd_ms = (time.perf_counter() - t0) * 1000.0

        t0 = time.perf_counter()
        exact_summary = await analyzer.analyze_tensor("bench-headers", "layer.0.weight", 8, exact_svd=True)
        exact_svd_ms = (time.perf_counter() - t0) * 1000.0

        # 3. Real model load + batched token trace + logit lens on local analytic GPT-2
        from tests.fixtures.toy_models import analytic_gpt2, save_tokenizer

        model_dir = tmp_path / "bench-gpt2"
        analytic_gpt2().save_pretrained(model_dir)
        save_tokenizer(model_dir, 16)

        t0 = time.perf_counter()
        handle = get_model_runtime().load(LoadModelRequest(checkpoint_path=str(model_dir)))
        load_ms = (time.perf_counter() - t0) * 1000.0

        t0 = time.perf_counter()
        trace_res = trace_real_model(
            handle.model_id,
            RealTraceRequest(
                prompts=["clean corrupt", "clean target"],
                hook_points=["blocks[0].resid_post", "blocks[1].resid_post"],
                include_logit_lens=True,
            ),
        )
        trace_ms = (time.perf_counter() - t0) * 1000.0
        get_model_runtime().unload(handle.model_id)

    return {
        "schema_version": 1,
        "header_enumeration_params": manifest.total_parameters,
        "header_enumeration_ms": round(header_ms, 2),
        "truncated_svd_256x256_ms": round(lowrank_svd_ms, 2),
        "truncated_svd_method": lowrank_summary.svd_method,
        "exact_svd_256x256_ms": round(exact_svd_ms, 2),
        "exact_svd_method": exact_summary.svd_method,
        "toy_gpt2_load_ms": round(load_ms, 2),
        "toy_gpt2_batched_trace_lens_ms": round(trace_ms, 2),
        "trace_sequences": len(trace_res.inputs),
    }


def render_markdown_table(metrics: dict[str, Any]) -> str:
    lines = [
        "| Operation | Scope / Input | Measured latency (ms) | Notes |",
        "|---|---|---:|---|",
        f"| Header-only safetensors enumeration | 16 layers ({metrics['header_enumeration_params']:,} params) | {metrics['header_enumeration_ms']:.2f} | Zero-copy metadata parse without full payload read |",
        f"| Tensor spectral analysis (`truncated_lowrank`) | 256x256 fp32 matrix (top-8 SVD) | {metrics['truncated_svd_256x256_ms']:.2f} | `torch.svd_lowrank` default on matrices >=64x64 |",
        f"| Tensor spectral analysis (`exact`) | 256x256 fp32 matrix (full `svdvals`) | {metrics['exact_svd_256x256_ms']:.2f} | Explicit `exact_svd=True` opt-in |",
        f"| Local GPT-2 load & digest verification | 2-layer analytic GPT-2 (CPU) | {metrics['toy_gpt2_load_ms']:.2f} | Full parameter Merkle digest + writable clone |",
        f"| Batched token trace + logit lens | 2 prompts x 2 hooks + 2-layer lens | {metrics['toy_gpt2_batched_trace_lens_ms']:.2f} | `torch.inference_mode()` with before/after state verification |",
    ]
    return "\n".join(lines) + "\n"


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--json-out", type=Path, default=Path("reports/performance-benchmarks.json"))
    parser.add_argument("--md-out", type=Path, default=Path("reports/performance-benchmarks.md"))
    args = parser.parse_args()
    metrics = asyncio.run(run_benchmarks())
    table = render_markdown_table(metrics)
    args.json_out.parent.mkdir(parents=True, exist_ok=True)
    args.json_out.write_text(json.dumps(metrics, indent=2) + "\n", encoding="utf-8")
    args.md_out.write_text(table, encoding="utf-8")
    print(table)


if __name__ == "__main__":
    main()

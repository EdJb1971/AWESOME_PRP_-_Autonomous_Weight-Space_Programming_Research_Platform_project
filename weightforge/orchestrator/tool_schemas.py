"""Generated tool schemas, handle-only validation, and compact untrusted-delimited summaries (Slice 6.1)."""

import re
from typing import Annotated, Any, Literal

from pydantic import BaseModel, ConfigDict, Field, field_validator

from weightforge.activations.causal_patcher import CausalInterventionSpec
from weightforge.activations.intervention_schemas import (
    ForwardCounts,
    InterventionRequest,
    InterventionResult,
    SweepRequest,
    SweepResult,
    VectorInfo,
    VectorRequest,
)
from weightforge.activations.real_tracer import RealTraceRequest, RealTraceResult
from weightforge.benchmarks.benchmark_runner import BenchmarkRunRequest
from weightforge.catalog.catalog_models import CatalogRegistrationRequest
from weightforge.evaluation.contamination import FinalEvaluationRequest
from weightforge.evaluation.schemas import EvaluationRequest, EvaluationResult
from weightforge.hardware.schemas import InspectTensorRequest, ModelArchitectureManifest, TensorSpectralSummary
from weightforge.runtime.schemas import LoadModelRequest, ModelInfo, UnloadResult
from weightforge.runtime.structure import ModelStructure, ModuleTraceRequest, ModuleTraceResult
from weightforge.transforms.manifest_validator import PatchApplicationResult, PatchManifest, VerificationReport

UNTRUSTED_START = "<untrusted_content>"
UNTRUSTED_END = "</untrusted_content>"

SafeHandle = Annotated[
    str,
    Field(
        min_length=1,
        max_length=128,
        pattern=r"^[A-Za-z0-9][A-Za-z0-9._\-]{0,127}$",
        description="Data-dir handle (model name, dataset ID, or artifact ID); raw filesystem paths are rejected",
    ),
]


def validate_safe_handle(value: str) -> str:
    if (
        "/" in value
        or "\\" in value
        or ":" in value
        or ".." in value
        or value.startswith(".")
        or not re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9._\-]{0,127}", value)
    ):
        raise ValueError("Only data-dir handles are permitted in tool arguments; raw filesystem paths are rejected")
    return value


def delimit_untrusted_text(text: str, *, max_chars: int = 256) -> str:
    """Wrap model or dataset text in explicit untrusted delimiters and neutralize embedded delimiter tags."""
    cleaned = text.replace(UNTRUSTED_START, "[untrusted_start]").replace(UNTRUSTED_END, "[untrusted_end]")
    truncated = cleaned[:max_chars]
    if len(cleaned) > max_chars:
        truncated += "…"
    return f"{UNTRUSTED_START}{truncated}{UNTRUSTED_END}"


class StrictToolInput(BaseModel):
    model_config = ConfigDict(extra="forbid", allow_inf_nan=False)


class LoadModelToolInput(StrictToolInput):
    model_handle: str = Field(
        ...,
        min_length=1,
        max_length=128,
        description="Safe model directory handle inside data_dir/models (no slashes, drives, or .. traversal)",
    )
    dtype: Literal["float32", "float16", "bfloat16"] = "float32"
    device: Literal["cpu", "cuda:0", "mps"] | None = None

    @field_validator("model_handle")
    @classmethod
    def check_handle(cls, value: str) -> str:
        return validate_safe_handle(value)

    def to_service_request(self) -> LoadModelRequest:
        return LoadModelRequest(checkpoint_path=self.model_handle, dtype=self.dtype, device=self.device)


class ListModelsToolInput(StrictToolInput):
    pass


class ModelIdToolInput(StrictToolInput):
    model_id: SafeHandle = Field(..., description="Loaded or registered model identifier")


class InspectModelToolInput(StrictToolInput):
    model_handle: str = Field(
        default="model.safetensors",
        min_length=1,
        max_length=128,
        description="Safe checkpoint handle inside data_dir/models (no raw filesystem paths)",
    )
    model_id: SafeHandle | None = None

    @field_validator("model_handle")
    @classmethod
    def check_handle(cls, value: str) -> str:
        return validate_safe_handle(value)


class InspectTensorToolInput(InspectTensorRequest):
    model_config = ConfigDict(extra="forbid", allow_inf_nan=False)


class ModuleTraceToolInput(ModuleTraceRequest):
    model_config = ConfigDict(extra="forbid", allow_inf_nan=False)
    model_id: SafeHandle = Field(..., description="Loaded runtime model ID")


class RealTraceToolInput(RealTraceRequest):
    model_config = ConfigDict(extra="forbid", allow_inf_nan=False)
    model_id: SafeHandle = Field(..., description="Loaded runtime model ID")


class GetTraceToolInput(StrictToolInput):
    model_id: SafeHandle = Field(..., description="Loaded runtime model ID")
    trace_id: str = Field(..., pattern=r"^[0-9a-f]{32}$", description="Handle of cached activation trace")
    hook_point: str | None = Field(None, min_length=1, max_length=256, description="Optional hook point filter")


class InterveneToolInput(InterventionRequest):
    model_config = ConfigDict(extra="forbid", allow_inf_nan=False)
    model_id: SafeHandle = Field(..., description="Loaded runtime model ID")


class SweepInterventionsToolInput(SweepRequest):
    model_config = ConfigDict(extra="forbid", allow_inf_nan=False)
    model_id: SafeHandle = Field(..., description="Loaded runtime model ID")


class CreateVectorToolInput(VectorRequest):
    model_config = ConfigDict(extra="forbid", allow_inf_nan=False)
    model_id: SafeHandle = Field(..., description="Loaded runtime model ID")


class GetVectorToolInput(StrictToolInput):
    model_id: SafeHandle = Field(..., description="Loaded runtime model ID")
    vector_id: str = Field(..., pattern=r"^[0-9a-f]{32}$", description="Stored direction vector handle")


class TraceActivationsToolInput(StrictToolInput):
    model_id: SafeHandle = Field(..., description="Target model ID")
    prompt: str = Field(..., min_length=1, max_length=4096)
    target_layers: list[str] = Field(..., min_length=1, max_length=32)


class RollbackPatchToolInput(StrictToolInput):
    model_id: SafeHandle = Field(..., description="Target model ID")
    patch_id: str = Field(..., min_length=1, max_length=128, description="Patch identifier to roll back or revert")


class GetEvaluationToolInput(StrictToolInput):
    evaluation_id: str = Field(..., pattern=r"^[0-9a-f]{32}$", description="Stored evaluation report handle")


class RegisterCatalogToolInput(CatalogRegistrationRequest):
    model_config = ConfigDict(extra="forbid", allow_inf_nan=False)
    publication_scope: Literal["local_mutation", "local_export", "external_publication"] = "local_mutation"


class ToolDefinitionDescriptor(BaseModel):
    name: str
    description: str
    mutating: bool = False
    input_schema: dict[str, Any]


TOOL_SCHEMA_MODELS: dict[str, tuple[type[BaseModel], str, bool]] = {
    "load_model": (
        LoadModelToolInput,
        "Load a local model from data_dir/models by handle and return a compact identity summary.",
        False,
    ),
    "list_models": (
        ListModelsToolInput,
        "List currently loaded runtime models with state_id and content_digest.",
        False,
    ),
    "get_model_info": (
        ModelIdToolInput,
        "Read verified identity, parameter count, and canonical hook points for a loaded model.",
        False,
    ),
    "unload_model": (
        ModelIdToolInput,
        "Unload a loaded runtime model from memory.",
        False,
    ),
    "get_model_structure": (
        ModelIdToolInput,
        "Return a compact summary of a loaded model's module tree, canonical hooks, and parameter ownership.",
        False,
    ),
    "inspect_model": (
        InspectModelToolInput,
        "Inspect a checkpoint architecture manifest inside data_dir/models by handle.",
        False,
    ),
    "inspect_tensor": (
        InspectTensorToolInput,
        "Analyze a parameter tensor's spectral summary, norms, and active patched coordinates.",
        False,
    ),
    "trace_module": (
        ModuleTraceToolInput,
        "Run a single-hook activation trace on a loaded model and return summary norms and trace_id.",
        False,
    ),
    "trace_tokens": (
        RealTraceToolInput,
        "Run a per-token activation trace (and optional logit lens / on-disk cache) and return compact summaries with trace_id.",
        False,
    ),
    "get_trace": (
        GetTraceToolInput,
        "Read a cached activation trace and logit-lens summary by trace_id handle.",
        False,
    ),
    "intervene": (
        InterveneToolInput,
        "Run a causal activation intervention (zero, mean, resample, patch, steer, scale) and return compact effect metrics.",
        False,
    ),
    "sweep_interventions": (
        SweepInterventionsToolInput,
        "Sweep a causal activation intervention across hook_points and token positions, returning top cells and effect matrix.",
        False,
    ),
    "create_vector": (
        CreateVectorToolInput,
        "Create and store a validated steering direction vector and return its vector_id handle.",
        False,
    ),
    "get_vector": (
        GetVectorToolInput,
        "Retrieve metadata and norm summary for a stored steering direction by vector_id handle.",
        False,
    ),
    "evaluate": (
        EvaluationRequest,
        "Run a descriptive evaluation protocol on dev/val datasets and return a compact summary with eval_id.",
        False,
    ),
    "get_evaluation": (
        GetEvaluationToolInput,
        "Retrieve a compact summary of a stored evaluation report by evaluation_id handle.",
        False,
    ),
    "trace_activations": (
        TraceActivationsToolInput,
        "Run the explicit toy activation demo (model_id='toy' only).",
        False,
    ),
    "causal_intervene": (
        CausalInterventionSpec,
        "Run the explicit toy causal intervention demo (model_id='toy' only).",
        False,
    ),
    "apply_patch": (
        PatchManifest,
        "Apply or preview a weight patch (sparse_edit, low_rank_update, scalar_scale, row_edit, column_edit).",
        True,
    ),
    "revert_patch": (
        RollbackPatchToolInput,
        "Revert a specific patch on a loaded model and verify restored state_id and content_digest.",
        True,
    ),
    "rollback_patch": (
        RollbackPatchToolInput,
        "Roll back a parameter patch to baseline and verify state_id and content_digest.",
        True,
    ),
    "final_evaluation": (
        FinalEvaluationRequest,
        "Run a locked-test final evaluation using a frozen confirmatory protocol (consumes locked-test exposure; can require human approval).",
        True,
    ),
    "register_catalog": (
        RegisterCatalogToolInput,
        "Register a verified weight patch from a passed off-target regression report into the catalog (can require human approval).",
        True,
    ),
    "run_benchmark": (
        BenchmarkRunRequest,
        "Legacy benchmark runner (returns 501; use 'evaluate' for real dataset evaluations).",
        False,
    ),
}


def list_tool_definitions() -> list[ToolDefinitionDescriptor]:
    """Generate tool definitions directly from the service-layer Pydantic models."""
    definitions: list[ToolDefinitionDescriptor] = []
    for name, (schema_cls, description, mutating) in TOOL_SCHEMA_MODELS.items():
        definitions.append(
            ToolDefinitionDescriptor(
                name=name,
                description=description,
                mutating=mutating,
                input_schema=schema_cls.model_json_schema(),
            )
        )
    return definitions


class CompactTraceHookSummary(BaseModel):
    module_path: str
    hook_kind: Literal["pre", "post"]
    shape: list[int]
    dtype: str
    mean: float
    std: float
    l2_norm: float
    position_norms: list[list[float]]


class CompactLensTokenSummary(BaseModel):
    token_id: int
    token_untrusted: str
    logit: float


class CompactLensLayerSummary(BaseModel):
    hook_point: str
    positions: list[list[CompactLensTokenSummary]]


class CompactRealTraceSummary(BaseModel):
    handle_type: Literal["trace"] = "trace"
    trace_id: str
    model_id: str
    state_id: str
    content_digest: str
    cache_available: bool
    cache_points: list[str]
    untrusted_content_notice: str = "Decoded tokens and prompt text originate from model vocabulary/inputs and are wrapped in <untrusted_content> tags."
    inputs: list[dict[str, Any]]
    activations: dict[str, CompactTraceHookSummary]
    logit_lens_summary: list[CompactLensLayerSummary]
    counts: ForwardCounts


def summarize_real_trace(
    result: RealTraceResult,
    *,
    hook_point_filter: str | None = None,
) -> dict[str, Any]:
    input_summaries = []
    for inp in result.inputs[:4]:
        input_summaries.append(
            {
                "token_ids": inp.token_ids[:32],
                "tokens_untrusted": [delimit_untrusted_text(tok, max_chars=64) for tok in inp.tokens[:32]],
                "token_count": len(inp.token_ids),
            }
        )
    act_summaries: dict[str, CompactTraceHookSummary] = {}
    for hook_name, act in result.activations.items():
        if hook_point_filter and hook_name != hook_point_filter:
            continue
        act_summaries[hook_name] = CompactTraceHookSummary(
            module_path=act.module_path,
            hook_kind=act.hook_kind,
            shape=act.shape,
            dtype=act.dtype,
            mean=act.mean,
            std=act.std,
            l2_norm=act.l2_norm,
            position_norms=[row[:32] for row in act.position_norms[:4]],
        )
    lens_summaries: list[CompactLensLayerSummary] = []
    for layer in result.logit_lens[:16]:
        if hook_point_filter and layer.hook_point != hook_point_filter:
            continue
        first_batch = layer.top_tokens[0] if layer.top_tokens else []
        pos_summaries: list[list[CompactLensTokenSummary]] = []
        for pos_tokens in first_batch[:16]:
            pos_summaries.append(
                [
                    CompactLensTokenSummary(
                        token_id=t.token_id,
                        token_untrusted=delimit_untrusted_text(t.token, max_chars=64),
                        logit=t.logit,
                    )
                    for t in pos_tokens[:5]
                ]
            )
        lens_summaries.append(CompactLensLayerSummary(hook_point=layer.hook_point, positions=pos_summaries))

    total_tokens = sum(len(inp.token_ids) for inp in result.inputs)
    max_len = max((len(inp.token_ids) for inp in result.inputs), default=0)
    summary = CompactRealTraceSummary(
        trace_id=result.trace_id,
        model_id=result.model_id,
        state_id=result.state_id,
        content_digest=result.content_digest,
        cache_available=result.cache_available,
        cache_points=result.cache_points[:32],
        inputs=input_summaries,
        activations=act_summaries,
        logit_lens_summary=lens_summaries,
        counts=ForwardCounts(
            forward_passes=1,
            sequences_processed=len(result.inputs),
            input_tokens_processed=total_tokens,
            padded_tokens_processed=len(result.inputs) * max_len,
        ),
    )
    return summary.model_dump(mode="json")


def summarize_tool_output(
    tool_name: str, response_model: Any, *, hook_point_filter: str | None = None
) -> dict[str, Any]:
    """Return a compact, token-bounded summary with handles and delimited untrusted model/dataset strings."""
    if isinstance(response_model, RealTraceResult):
        return summarize_real_trace(response_model, hook_point_filter=hook_point_filter)

    if isinstance(response_model, ModuleTraceResult):
        return {
            "handle_type": "trace",
            "trace_id": response_model.trace_id,
            "model_id": response_model.model_id,
            "state_id": response_model.state_id,
            "content_digest": response_model.content_digest,
            "hook_point": response_model.hook_point,
            "hook_kind": response_model.hook_kind,
            "module_path": response_model.module_path,
            "token_ids": response_model.token_ids[:32],
            "tokens_untrusted": [delimit_untrusted_text(t, max_chars=64) for t in response_model.tokens[:32]],
            "shape": response_model.shape,
            "mean": response_model.mean,
            "std": response_model.std,
            "l2_norm": response_model.l2_norm,
        }

    if isinstance(response_model, ModelInfo):
        return {
            "model_id": response_model.model_id,
            "model_type": response_model.model_type,
            "device": response_model.device,
            "dtype": response_model.dtype,
            "num_parameters": response_model.num_parameters,
            "parameter_count": len(response_model.parameters),
            "sample_parameters": [p.name for p in response_model.parameters[:12]],
            "base_fingerprint": response_model.base_fingerprint,
            "state_id": response_model.state_id,
            "content_digest": response_model.content_digest,
            "integrity": response_model.integrity,
            "hook_points": response_model.hook_points,
            "capabilities": response_model.capabilities,
        }

    if isinstance(response_model, ModelStructure):
        return {
            "model_id": response_model.model_id,
            "state_id": response_model.state_id,
            "content_digest": response_model.content_digest,
            "module_count": len(response_model.modules),
            "parameter_count": len(response_model.parameters),
            "hookable_modules": [
                {"path": m.path, "class_name": m.class_name, "hook_points": m.hook_points}
                for m in response_model.modules
                if m.hook_points
            ][:32],
            "parameters": [
                {
                    "name": p.name,
                    "owner_module": p.owner_module,
                    "shape": p.shape,
                    "numel": p.numel,
                    "dtype": p.dtype,
                    "tied_to": p.tied_to,
                }
                for p in response_model.parameters[:32]
            ],
        }

    if isinstance(response_model, InterventionResult):
        return {
            "experiment_id": response_model.experiment_id,
            "model_id": response_model.model_id,
            "state_id": response_model.state_id,
            "content_digest": response_model.content_digest,
            "operation": response_model.operation,
            "hook_point": response_model.hook_point,
            "hook_kind": response_model.hook_kind,
            "positions": response_model.positions[:32],
            "output_position": response_model.output_position,
            "target": {
                "token_id": response_model.target.token_id,
                "token_untrusted": delimit_untrusted_text(response_model.target.token, max_chars=64),
            },
            "contrast": (
                {
                    "token_id": response_model.contrast.token_id,
                    "token_untrusted": delimit_untrusted_text(response_model.contrast.token, max_chars=64),
                }
                if response_model.contrast
                else None
            ),
            "baseline": response_model.baseline.model_dump(mode="json"),
            "intervened": response_model.intervened.model_dump(mode="json"),
            "delta_target_logit": response_model.delta_target_logit,
            "delta_target_probability": response_model.delta_target_probability,
            "delta_logit_difference": response_model.delta_logit_difference,
            "kl_baseline_to_intervened": response_model.kl_baseline_to_intervened,
            "top_probability_changes": [
                {
                    "token_id": c.token_id,
                    "token_untrusted": delimit_untrusted_text(c.token, max_chars=64),
                    "baseline_probability": c.baseline_probability,
                    "intervened_probability": c.intervened_probability,
                    "probability_delta": c.probability_delta,
                }
                for c in response_model.top_probability_changes[:5]
            ],
            "direction_source": response_model.direction_source,
            "direction_digest": response_model.direction_digest,
            "counts": response_model.counts.model_dump(mode="json"),
        }

    if isinstance(response_model, SweepResult):
        cells: list[dict[str, Any]] = []
        for h_idx, hook_name in enumerate(response_model.hook_points):
            row = response_model.effects[h_idx] if h_idx < len(response_model.effects) else []
            for p_idx, pos in enumerate(response_model.positions):
                if p_idx < len(row):
                    cells.append({"hook_point": hook_name, "position": pos, "effect": row[p_idx]})
        top_cells = sorted(cells, key=lambda item: abs(float(item["effect"])), reverse=True)[:10]
        return {
            "experiment_id": response_model.experiment_id,
            "model_id": response_model.model_id,
            "state_id": response_model.state_id,
            "content_digest": response_model.content_digest,
            "operation": response_model.operation,
            "hook_points": response_model.hook_points,
            "positions": response_model.positions,
            "effect_metric": response_model.effect_metric,
            "effects": response_model.effects,
            "top_cells": top_cells,
            "target": {
                "token_id": response_model.target.token_id,
                "token_untrusted": delimit_untrusted_text(response_model.target.token, max_chars=64),
            },
            "counts": response_model.counts.model_dump(mode="json"),
        }

    if isinstance(response_model, VectorInfo):
        return {
            "handle_type": "vector",
            "vector_id": response_model.vector_id,
            "model_id": response_model.model_id,
            "state_id": response_model.state_id,
            "content_digest": response_model.content_digest,
            "hook_point": response_model.hook_point,
            "source": response_model.source,
            "dimension": response_model.dimension,
            "l2_norm": response_model.l2_norm,
            "direction_digest": response_model.direction_digest,
            "counts": response_model.counts.model_dump(mode="json"),
        }

    if isinstance(response_model, EvaluationResult):
        return {
            "handle_type": "evaluation",
            "eval_id": response_model.evaluation_id,
            "evaluation_id": response_model.evaluation_id,
            "status": response_model.status,
            "decision": response_model.decision,
            "model_id": response_model.model_id,
            "state_id": response_model.state_id,
            "content_digest": response_model.content_digest,
            "protocol_digest": response_model.protocol_digest,
            "objective_untrusted": delimit_untrusted_text(response_model.protocol.objective, max_chars=256),
            "cache_hit": response_model.cache_hit,
            "counts": response_model.counts.model_dump(mode="json"),
            "panels": [
                {
                    "dataset_id": panel.dataset_id,
                    "split": panel.split,
                    "role": panel.role,
                    "status": panel.status,
                    "eligible_records": panel.eligible_records,
                    "metrics": {k: v.model_dump(mode="json") for k, v in panel.metrics.items()},
                }
                for panel in response_model.panels
            ],
        }

    if isinstance(response_model, TensorSpectralSummary):
        data = response_model.model_dump(mode="json")
        data["row_norms"] = data.get("row_norms", [])[:16]
        data["col_norms"] = data.get("col_norms", [])[:16]
        data["patched_coordinates"] = data.get("patched_coordinates", [])[:16]
        return data

    if isinstance(
        response_model, (ModelArchitectureManifest, PatchApplicationResult, VerificationReport, UnloadResult)
    ):
        return response_model.model_dump(mode="json")

    if isinstance(response_model, BaseModel):
        return response_model.model_dump(mode="json")

    if isinstance(response_model, dict):
        return response_model

    return {"result": str(response_model)}

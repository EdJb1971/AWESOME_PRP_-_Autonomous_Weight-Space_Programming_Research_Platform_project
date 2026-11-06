"""WeightForge Python notebook & scripting client package (`weightforge.client`, Slice 8.3).

Generated/typed wrapper over the WeightForge OpenAPI surface so researchers can load models,
run traces/interventions, apply/revert patches, and run evaluations directly from notebooks
or scripts. GGUF/Ollama export is unavailable pending independent runtime verification.
"""

from typing import Any

import httpx

from weightforge.activations.intervention_schemas import (
    InterventionRequest,
    InterventionResult,
    SweepRequest,
    SweepResult,
    VectorInfo,
    VectorRequest,
)
from weightforge.activations.real_tracer import RealTraceRequest, RealTraceResult
from weightforge.core.auth import get_auth_token
from weightforge.evaluation.schemas import EvaluationRequest, EvaluationResult
from weightforge.hardware.schemas import (
    ExportResult,
    ExportSpec,
    ModelArchitectureManifest,
    SystemResourceResponse,
    TensorSpectralSummary,
)
from weightforge.runtime.schemas import LoadModelRequest, ModelInfo, UnloadResult
from weightforge.runtime.structure import ModelStructure, ModuleTraceRequest, ModuleTraceResult
from weightforge.services.frontier import (
    AttributionPatchingRequest,
    AttributionPatchingResult,
    CheckpointComparisonReport,
    CheckpointComparisonRequest,
    CircuitBuildRequest,
    CircuitGraphResult,
    LinearProbeResult,
    LinearProbeTrainRequest,
    RankOneEditRequest,
    RankOneEditResult,
    SAEDecomposeRequest,
    SAEDecomposeResult,
    SAEFeatureInterventionRequest,
    SAEFeatureInterventionResult,
    SAEInfo,
    SAERegisterRequest,
    SelectiveRestoreRequest,
    SelectiveRestoreResult,
    TaskArithmeticRequest,
    TaskArithmeticResult,
)
from weightforge.transforms.manifest_validator import PatchApplicationResult, PatchManifest, VerificationReport
from weightforge.transforms.stack_schemas import PatchStack


class WeightForgeClient:
    """Synchronous/notebook-friendly typed Python client for the WeightForge REST API."""

    def __init__(
        self,
        base_url: str = "http://127.0.0.1:8000",
        token: str | None = None,
        *,
        app: Any | None = None,
        timeout: float = 60.0,
    ):
        resolved_token = token or get_auth_token()
        headers = {"Authorization": f"Bearer {resolved_token}"}
        if app is not None:
            from fastapi.testclient import TestClient

            self._http: Any = TestClient(app, headers=headers)
        else:
            self._http = httpx.Client(base_url=base_url, headers=headers, timeout=timeout)

    def _request(self, method: str, path: str, **kwargs: Any) -> Any:
        resp = self._http.request(method, path, **kwargs)
        if resp.status_code >= 400:
            detail = resp.text
            try:
                detail = resp.json().get("detail", detail)
            except (ValueError, TypeError, KeyError):
                pass
            raise RuntimeError(f"WeightForge API {method} {path} failed ({resp.status_code}): {detail}")
        return resp.json()

    def system_resources(self) -> SystemResourceResponse:
        return SystemResourceResponse.model_validate(self._request("GET", "/api/v1/system/resources"))

    def load_model(
        self,
        checkpoint_path: str | None = None,
        *,
        hf_id: str | None = None,
        dtype: str = "float32",
        quantization: str = "none",
        device: str | None = None,
    ) -> ModelInfo:
        req = LoadModelRequest(
            checkpoint_path=checkpoint_path,
            hf_id=hf_id,
            dtype=dtype,  # type: ignore[arg-type]
            quantization=quantization,  # type: ignore[arg-type]
            device=device,  # type: ignore[arg-type]
        )
        return ModelInfo.model_validate(
            self._request("POST", "/api/v1/models/load", json=req.model_dump(mode="json", exclude_none=True))
        )

    def list_models(self) -> list[ModelInfo]:
        return [ModelInfo.model_validate(m) for m in self._request("GET", "/api/v1/models")]

    def model_info(self, model_id: str) -> ModelInfo:
        return ModelInfo.model_validate(self._request("GET", f"/api/v1/models/{model_id}"))

    def unload_model(self, model_id: str) -> UnloadResult:
        return UnloadResult.model_validate(self._request("DELETE", f"/api/v1/models/{model_id}"))

    def model_structure(self, model_id: str) -> ModelStructure:
        return ModelStructure.model_validate(self._request("GET", f"/api/v1/models/{model_id}/structure"))

    def inspect_model(self, checkpoint_path: str, *, allow_pickle: bool = False) -> ModelArchitectureManifest:
        return ModelArchitectureManifest.model_validate(
            self._request(
                "POST",
                "/api/v1/models/inspect",
                json={"checkpoint_path": checkpoint_path, "allow_pickle": allow_pickle},
            )
        )

    def inspect_tensor(
        self,
        model_id: str,
        tensor_name: str,
        *,
        max_singular_values: int = 8,
        exact_svd: bool = False,
    ) -> TensorSpectralSummary:
        return TensorSpectralSummary.model_validate(
            self._request(
                "POST",
                "/api/v1/models/inspect/tensor",
                json={
                    "model_id": model_id,
                    "tensor_name": tensor_name,
                    "max_singular_values": max_singular_values,
                    "exact_svd": exact_svd,
                },
            )
        )

    def trace_module(self, model_id: str, prompt: str, hook_point: str) -> ModuleTraceResult:
        req = ModuleTraceRequest(prompt=prompt, hook_point=hook_point)
        return ModuleTraceResult.model_validate(
            self._request("POST", f"/api/v1/models/{model_id}/trace", json=req.model_dump(mode="json"))
        )

    def trace_tokens(
        self,
        model_id: str,
        prompts: list[str],
        hook_points: list[str],
        *,
        include_logit_lens: bool = False,
        cache_activations: bool = False,
        top_k: int = 5,
    ) -> RealTraceResult:
        req = RealTraceRequest(
            prompts=prompts,
            hook_points=hook_points,
            include_logit_lens=include_logit_lens,
            cache_activations=cache_activations,
            top_k=top_k,
        )
        return RealTraceResult.model_validate(
            self._request("POST", f"/api/v1/models/{model_id}/traces", json=req.model_dump(mode="json"))
        )

    def intervene(self, model_id: str, request: InterventionRequest | dict[str, Any]) -> InterventionResult:
        parsed = InterventionRequest.model_validate(request)
        return InterventionResult.model_validate(
            self._request(
                "POST",
                f"/api/v1/models/{model_id}/interventions",
                json=parsed.model_dump(mode="json", exclude_none=True),
            )
        )

    def sweep_interventions(self, model_id: str, request: SweepRequest | dict[str, Any]) -> SweepResult:
        parsed = SweepRequest.model_validate(request)
        return SweepResult.model_validate(
            self._request(
                "POST",
                f"/api/v1/models/{model_id}/interventions/sweep",
                json=parsed.model_dump(mode="json", exclude_none=True),
            )
        )

    def create_vector(self, model_id: str, request: VectorRequest | dict[str, Any]) -> VectorInfo:
        parsed = VectorRequest.model_validate(request)
        return VectorInfo.model_validate(
            self._request(
                "POST",
                f"/api/v1/models/{model_id}/vectors",
                json=parsed.model_dump(mode="json", exclude_none=True),
            )
        )

    def apply_patch(self, manifest: PatchManifest | dict[str, Any]) -> PatchApplicationResult:
        parsed = PatchManifest.model_validate(manifest)
        return PatchApplicationResult.model_validate(
            self._request(
                "POST",
                "/api/v1/transforms/apply",
                json=parsed.model_dump(mode="json", exclude_none=True),
            )
        )

    def patch_stack(self, model_id: str) -> PatchStack:
        return PatchStack.model_validate(self._request("GET", f"/api/v1/models/{model_id}/patches"))

    def revert_patch(self, model_id: str, patch_id: str) -> VerificationReport:
        return VerificationReport.model_validate(
            self._request("POST", f"/api/v1/models/{model_id}/patches/{patch_id}/revert")
        )

    def evaluate(self, request: EvaluationRequest | dict[str, Any]) -> EvaluationResult:
        parsed = EvaluationRequest.model_validate(request)
        return EvaluationResult.model_validate(
            self._request("POST", "/api/v1/evaluations/run", json=parsed.model_dump(mode="json"))
        )

    def export_model(
        self,
        model_id: str,
        target_format: str = "gguf",
        *,
        quantization: str = "F32",
        parity_tolerance: float = 1e-3,
        output_name: str | None = None,
        prompts: list[str] | None = None,
    ) -> ExportResult:
        spec = ExportSpec(
            model_id=model_id,
            target_format=target_format,
            quantization=quantization,
            parity_tolerance=parity_tolerance,
            output_name=output_name,
            prompts=prompts or ["clean", "clean corrupt"],
        )
        return ExportResult.model_validate(
            self._request("POST", "/api/v1/models/export", json=spec.model_dump(mode="json", exclude_none=True))
        )

    def attribution_patching(
        self, model_id: str, request: AttributionPatchingRequest | dict[str, Any]
    ) -> AttributionPatchingResult:
        parsed = AttributionPatchingRequest.model_validate(request)
        return AttributionPatchingResult.model_validate(
            self._request(
                "POST",
                f"/api/v1/models/{model_id}/attribution",
                json=parsed.model_dump(mode="json", exclude_none=True),
            )
        )

    def train_linear_probes(
        self, model_id: str, request: LinearProbeTrainRequest | dict[str, Any]
    ) -> LinearProbeResult:
        parsed = LinearProbeTrainRequest.model_validate(request)
        return LinearProbeResult.model_validate(
            self._request(
                "POST",
                f"/api/v1/models/{model_id}/probes/train",
                json=parsed.model_dump(mode="json", exclude_none=True),
            )
        )

    def register_sae(self, model_id: str, request: SAERegisterRequest | dict[str, Any]) -> SAEInfo:
        parsed = SAERegisterRequest.model_validate(request)
        return SAEInfo.model_validate(
            self._request(
                "POST",
                f"/api/v1/models/{model_id}/saes",
                json=parsed.model_dump(mode="json", exclude_none=True),
            )
        )

    def decompose_sae(self, model_id: str, request: SAEDecomposeRequest | dict[str, Any]) -> SAEDecomposeResult:
        parsed = SAEDecomposeRequest.model_validate(request)
        return SAEDecomposeResult.model_validate(
            self._request(
                "POST",
                f"/api/v1/models/{model_id}/saes/decompose",
                json=parsed.model_dump(mode="json", exclude_none=True),
            )
        )

    def intervene_sae(
        self, model_id: str, request: SAEFeatureInterventionRequest | dict[str, Any]
    ) -> SAEFeatureInterventionResult:
        parsed = SAEFeatureInterventionRequest.model_validate(request)
        return SAEFeatureInterventionResult.model_validate(
            self._request(
                "POST",
                f"/api/v1/models/{model_id}/saes/intervene",
                json=parsed.model_dump(mode="json", exclude_none=True),
            )
        )

    def rank_one_edit(self, model_id: str, request: RankOneEditRequest | dict[str, Any]) -> RankOneEditResult:
        parsed = RankOneEditRequest.model_validate(request)
        return RankOneEditResult.model_validate(
            self._request(
                "POST",
                f"/api/v1/models/{model_id}/rome",
                json=parsed.model_dump(mode="json", exclude_none=True),
            )
        )

    def task_arithmetic(self, model_id: str, request: TaskArithmeticRequest | dict[str, Any]) -> TaskArithmeticResult:
        parsed = TaskArithmeticRequest.model_validate(request)
        return TaskArithmeticResult.model_validate(
            self._request(
                "POST",
                f"/api/v1/models/{model_id}/task-arithmetic",
                json=parsed.model_dump(mode="json", exclude_none=True),
            )
        )

    def build_circuit(self, model_id: str, request: CircuitBuildRequest | dict[str, Any]) -> CircuitGraphResult:
        parsed = CircuitBuildRequest.model_validate(request)
        return CircuitGraphResult.model_validate(
            self._request(
                "POST",
                f"/api/v1/models/{model_id}/circuits",
                json=parsed.model_dump(mode="json", exclude_none=True),
            )
        )

    def compare_checkpoints(self, request: CheckpointComparisonRequest | dict[str, Any]) -> CheckpointComparisonReport:
        parsed = CheckpointComparisonRequest.model_validate(request)
        return CheckpointComparisonReport.model_validate(
            self._request(
                "POST",
                "/api/v1/models/compare-checkpoints",
                json=parsed.model_dump(mode="json", exclude_none=True),
            )
        )

    def selective_restore(
        self, model_id: str, request: SelectiveRestoreRequest | dict[str, Any]
    ) -> SelectiveRestoreResult:
        parsed = SelectiveRestoreRequest.model_validate(request)
        return SelectiveRestoreResult.model_validate(
            self._request(
                "POST",
                f"/api/v1/models/{model_id}/selective-restore",
                json=parsed.model_dump(mode="json", exclude_none=True),
            )
        )


__all__ = ["WeightForgeClient"]

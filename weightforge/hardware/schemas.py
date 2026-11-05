from pydantic import BaseModel, Field


class SystemResourceResponse(BaseModel):
    vram_allocated_mb: float = Field(..., description="Allocated VRAM in megabytes")
    vram_reserved_mb: float = Field(..., description="Reserved VRAM in megabytes")
    vram_ceiling_mb: float = Field(7680.0, description="Configured VRAM ceiling in megabytes")
    ram_allocated_mb: float = Field(..., description="Host RAM allocated in megabytes")
    ram_ceiling_mb: float = Field(15360.0, description="Configured host RAM ceiling in megabytes")
    model_ram_mb: float = Field(0.0, description="Loaded runtime models memory footprint in megabytes")
    tensor_cache_mb: float = Field(0.0, description="In-memory LRU tensor slice cache footprint in megabytes")
    tensor_cache_entries: int = Field(0, description="Number of cached (model_id, tensor) entries")
    activation_cache_mb: float = Field(0.0, description="On-disk activation snapshot cache size in megabytes")
    activation_cache_count: int = Field(0, description="Number of on-disk activation snapshots")
    steering_vectors_mb: float = Field(0.0, description="On-disk steering direction profiles size in megabytes")
    steering_vectors_count: int = Field(0, description="Number of on-disk steering direction profiles")
    active_device: str = Field(..., description="Currently selected acceleration device")
    threshold_exceeded: bool = Field(..., description="Whether VRAM or RAM thresholds are exceeded")


class CachedArtifactItem(BaseModel):
    artifact_id: str
    kind: str
    model_id: str
    state_id: str
    size_bytes: int
    pinned: bool = False
    referenced_by_experiment: bool = False
    created_or_modified_ns: int


class PinArtifactRequest(BaseModel):
    pinned: bool = True


class DebugBundleResponse(BaseModel):
    generated_at: str
    versions: dict[str, str]
    telemetry: SystemResourceResponse
    loaded_models: list[dict[str, object]]
    verification_reports: list[dict[str, object]]
    background_jobs: list[dict[str, object]]
    redacted_settings: dict[str, object]


class ExportSpec(BaseModel):
    model_id: str = Field(..., pattern=r"^[a-zA-Z0-9_\-]+$", description="Model identifier")
    target_format: str = Field(..., description="Format to export: gguf or ollama")
    quantization: str | None = Field(None, description="Optional quantization method, e.g., F32, F16, Q8_0, Q4_0")
    parity_tolerance: float = Field(1e-3, description="Maximum acceptable absolute numerical delta")
    output_name: str | None = Field(
        None, pattern=r"^[A-Za-z0-9][A-Za-z0-9._\-]{0,63}$", description="Safe output name under exports/"
    )
    prompts: list[str] = Field(default_factory=lambda: ["clean", "clean corrupt"], min_length=1, max_length=8)
    run_ollama_create: bool = False


class ExportParityReport(BaseModel):
    prompts_tested: int
    max_abs_logit_delta: float
    mean_abs_logit_delta: float
    top1_agreement: float
    top5_agreement: float
    reproducibility_level: str
    tolerance: float
    passed: bool


class ExportResult(BaseModel):
    export_id: str
    model_id: str
    state_id: str
    content_digest: str
    target_format: str
    quantization: str
    gguf_path: str
    gguf_sha256: str
    modelfile_path: str | None = None
    modelfile_content: str | None = None
    ollama_created: bool = False
    parity: ExportParityReport
    verified: bool


class LayerInfo(BaseModel):
    name: str = Field(..., description="Checkpoint parameter tensor name, not an inference module path")
    shape: list[int] = Field(..., description="Tensor dimension sizes")
    dtype: str = Field(..., description="Data type as string")
    device: str = Field(..., description="Host or accelerator device location")
    numel: int = Field(..., description="Total number of scalar elements")


class ModelArchitectureManifest(BaseModel):
    model_id: str = Field(..., description="Unique identifier for the inspected model")
    total_parameters: int = Field(..., description="Aggregate scalar parameter count across all layers")
    layers: list[LayerInfo] = Field(
        default_factory=list, description="Enumerated checkpoint parameters; not a module tree"
    )


class InspectModelRequest(BaseModel):
    checkpoint_path: str = Field(..., description="Path to checkpoint file or directory")
    model_type: str | None = Field(None, description="Optional model architecture hint")
    allow_pickle: bool = Field(False, description="Explicit opt-in to weights-only pickle checkpoint inspection")


class InspectTensorRequest(BaseModel):
    model_id: str = Field(..., description="Registered model ID")
    tensor_name: str = Field(..., description="Layer or parameter name to analyze")
    max_singular_values: int = Field(8, ge=1, le=64, description="Number of top singular values to extract")
    exact_svd: bool = Field(
        False, description="Force exact full SVD instead of truncated/randomized SVD on large matrices"
    )


class TensorSpectralSummary(BaseModel):
    tensor_name: str = Field(..., description="Analyzed tensor layer name")
    shape: list[int] = Field(..., description="Tensor shape dimensions")
    sparsity_ratio: float = Field(..., description="Proportion of near-zero values")
    l1_norm: float = Field(..., description="L1 norm of parameter values")
    l2_norm: float = Field(..., description="Frobenius / L2 norm of parameter values")
    outlier_ratio: float = Field(0.0, description="Fraction of values exceeding 3 standard deviations")
    singular_values: list[float] = Field(default_factory=list, description="Dominant singular values")
    svd_method: str = Field("exact", description="SVD method used ('exact' or 'truncated_lowrank')")
    histogram_counts: list[int] = Field(default_factory=list, description="16-bin value distribution counts")
    histogram_edges: list[float] = Field(default_factory=list, description="17 bin edges for the value histogram")
    row_norms: list[float] = Field(default_factory=list, description="Sampled/grouped L2 norms across rows")
    col_norms: list[float] = Field(default_factory=list, description="Sampled/grouped L2 norms across columns")
    patched_elements: int = Field(0, description="Total elements touched by active patches on this parameter")
    patched_coordinates: list[list[int]] = Field(
        default_factory=list, description="Sampled coordinates modified by active patches (up to 64)"
    )
    compact_summary_tokens: str = Field(
        ..., description="Character-capped numeric text summary; token count is estimated"
    )

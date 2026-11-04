from typing import List, Optional
from pydantic import BaseModel, Field


class SystemResourceResponse(BaseModel):
    vram_allocated_mb: float = Field(..., description="Allocated VRAM in megabytes")
    vram_reserved_mb: float = Field(..., description="Reserved VRAM in megabytes")
    ram_allocated_mb: float = Field(..., description="Host RAM allocated in megabytes")
    active_device: str = Field(..., description="Currently selected acceleration device")
    threshold_exceeded: bool = Field(..., description="Whether VRAM or RAM thresholds are exceeded")


class ExportSpec(BaseModel):
    model_id: str = Field(..., pattern=r"^[a-zA-Z0-9_\-]+$", description="Model identifier")
    target_format: str = Field(..., description="Format to export: gguf or ollama")
    quantization: Optional[str] = Field(None, description="Optional quantization method, e.g., Q4_K_M")
    parity_tolerance: float = Field(1e-3, description="Maximum acceptable absolute numerical delta")


class ExportResult(BaseModel):
    export_path: str = Field(..., description="Filesystem destination of exported model")
    format: str = Field(..., description="Exported format")
    max_absolute_delta: float = Field(..., description="Maximum absolute difference across tensors")
    verified: bool = Field(..., description="Whether parity check satisfied tolerance threshold")


class LayerInfo(BaseModel):
    name: str = Field(..., description="Parameter tensor or layer name")
    shape: List[int] = Field(..., description="Tensor dimension sizes")
    dtype: str = Field(..., description="Data type as string")
    device: str = Field(..., description="Host or accelerator device location")
    numel: int = Field(..., description="Total number of scalar elements")


class ModelArchitectureManifest(BaseModel):
    model_id: str = Field(..., description="Unique identifier for the inspected model")
    total_parameters: int = Field(..., description="Aggregate scalar parameter count across all layers")
    layers: List[LayerInfo] = Field(default_factory=list, description="Manifest of enumerated layers")


class InspectModelRequest(BaseModel):
    checkpoint_path: str = Field(..., description="Path to checkpoint file or directory")
    model_type: Optional[str] = Field(None, description="Optional model architecture hint")


class InspectTensorRequest(BaseModel):
    model_id: str = Field(..., description="Registered model ID")
    tensor_name: str = Field(..., description="Layer or parameter name to analyze")
    max_singular_values: int = Field(8, ge=1, le=64, description="Number of top singular values to extract")


class TensorSpectralSummary(BaseModel):
    tensor_name: str = Field(..., description="Analyzed tensor layer name")
    shape: List[int] = Field(..., description="Tensor shape dimensions")
    sparsity_ratio: float = Field(..., description="Proportion of near-zero values")
    l1_norm: float = Field(..., description="L1 norm of parameter values")
    l2_norm: float = Field(..., description="Frobenius / L2 norm of parameter values")
    outlier_ratio: float = Field(0.0, description="Fraction of values exceeding 3 standard deviations")
    singular_values: List[float] = Field(default_factory=list, description="Dominant singular values")
    compact_summary_tokens: str = Field(..., description="Token-bounded ASCII/numerical summary for LLMs")

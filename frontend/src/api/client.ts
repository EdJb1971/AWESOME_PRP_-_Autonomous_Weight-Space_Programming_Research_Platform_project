export interface SystemResourceResponse {
  vram_allocated_mb: number;
  vram_reserved_mb: number;
  ram_allocated_mb: number;
  active_device: string;
  threshold_exceeded: boolean;
}

export interface LayerInfo {
  name: string;
  shape: number[];
  dtype: string;
  device: string;
  numel: number;
}

export interface ModelArchitectureManifest {
  model_id: string;
  total_parameters: number;
  layers: LayerInfo[];
}

export interface TensorSpectralSummary {
  tensor_name: string;
  shape: number[];
  sparsity_ratio: number;
  l1_norm: number;
  l2_norm: number;
  outlier_ratio: number;
  singular_values: number[];
  compact_summary_tokens: string;
}

export interface LayerActivationStats {
  mean: number;
  std: number;
  l2_norm: number;
  sample_vector: number[];
}

export interface TraceResult {
  trace_id: string;
  tokens: string[];
  activations: Record<string, LayerActivationStats>;
}

export interface CausalEffectReport {
  intervention_id: string;
  baseline_logits: number[];
  intervened_logits: number[];
  kl_divergence: number;
  causal_effect_score: number;
}

export interface PatchApplicationResult {
  patch_id: string;
  baseline_hash: string;
  patched_hash: string;
  delta_norm: number;
  budget_cleared: boolean;
  category: string;
}

export interface VerificationReport {
  success: boolean;
  model_id: string;
  verified_hash: string;
  restored_at: string;
}

export interface BenchmarkControls {
  unmodified_baseline: number;
  random_perturbation: number;
  magnitude_matched_noise: number;
  no_op_control: number;
}

export interface BenchmarkEvaluationResult {
  evaluation_id: string;
  candidate_score: number;
  controls: BenchmarkControls;
  delta_vs_baseline: number;
  regression_detected: boolean;
  exposure_count: number;
}

export interface CreateSessionResponse {
  session_id: string;
  status: string;
  remaining_calls: number;
  created_at: string;
}

export interface BudgetSpentInfo {
  tool_calls_remaining: number;
  tokens_consumed: number;
}

export interface ToolCallResponse {
  call_id: string;
  tool_name: string;
  output: Record<string, any>;
  budget_spent: BudgetSpentInfo;
}

export interface LineageStepNode {
  step_id: string;
  phase: string;
  action: string;
  metrics: Record<string, any>;
  timestamp: string;
}

export interface ExperimentLineageResponse {
  session_id: string;
  hypothesis: string;
  steps: LineageStepNode[];
}

export interface CatalogEntryItem {
  catalog_id: string;
  patch_name: string;
  target_layer: string;
  hypothesis: string;
  transform_category: string;
  baseline_score: number;
  candidate_score: number;
  created_at: string;
}

export interface CatalogEntriesResponse {
  total: number;
  entries: CatalogEntryItem[];
}

export interface CatalogRegistrationResponse {
  catalog_id: string;
  registered_at: string;
  status: string;
}

export interface CatalogRecord extends CatalogEntryItem {
  patch_id: string;
  session_id: string;
  delta_vs_baseline: number;
  regression_matrix: Record<string, any>;
  mathematical_definition: Record<string, any>;
  affected_tensors: string[];
  reproduction_conditions: Record<string, any>;
}

const API_BASE = "/api/v1";
let localToken = "valid-secret-key";

export function setAuthToken(token: string) {
  localToken = token;
}

export function getAuthToken(): string {
  return localToken;
}

async function apiRequest<T>(
  endpoint: string,
  method: string = "GET",
  body?: any,
  customHeaders?: Record<string, string>
): Promise<T> {
  const headers: Record<string, string> = {
    Authorization: `Bearer ${localToken}`,
    "Content-Type": "application/json",
    ...customHeaders,
  };

  const response = await fetch(`${API_BASE}${endpoint}`, {
    method,
    headers,
    body: body ? JSON.stringify(body) : undefined,
  });

  if (!response.ok) {
    let errDetail = `HTTP ${response.status} ${response.statusText}`;
    try {
      const errJson = await response.json();
      if (errJson && errJson.detail) {
        errDetail = typeof errJson.detail === "string" ? errJson.detail : JSON.stringify(errJson.detail);
      }
    } catch (_) {}
    throw new Error(errDetail);
  }

  return response.json() as Promise<T>;
}

export const apiClient = {
  getSystemResources: () => apiRequest<SystemResourceResponse>("/system/resources"),

  inspectModel: (checkpointPath: string, modelType?: string) =>
    apiRequest<ModelArchitectureManifest>("/models/inspect", "POST", {
      checkpoint_path: checkpointPath,
      model_type: modelType,
    }),

  inspectTensor: (modelId: string, tensorName: string, maxSingularValues: number = 8) =>
    apiRequest<TensorSpectralSummary>("/models/inspect/tensor", "POST", {
      model_id: modelId,
      tensor_name: tensorName,
      max_singular_values: maxSingularValues,
    }),

  traceActivations: (modelId: string, prompt: string, targetLayers: string[]) =>
    apiRequest<TraceResult>("/activations/trace", "POST", {
      model_id: modelId,
      prompt,
      target_layers: targetLayers,
    }),

  causalIntervene: (payload: {
    model_id: string;
    base_prompt: string;
    source_prompt?: string;
    target_layer: string;
    intervention_type: "patch" | "ablate" | "steer";
    steering_scale?: number;
  }) => apiRequest<CausalEffectReport>("/activations/intervene", "POST", payload),

  applyPatch: (payload: {
    model_id: string;
    patch_name?: string;
    target_layer: string;
    transform_type: "DIRECT_WSP" | "HYBRID_WSP" | "CONVENTIONAL";
    operation: "sparse_edit" | "low_rank_update" | "scalar_scale";
    indices?: number[][];
    values?: number[];
    rank?: number;
    u_matrix?: number[][];
    v_matrix?: number[][];
    scale_factor?: number;
    max_delta_l2?: number;
  }) => apiRequest<PatchApplicationResult>("/transforms/apply", "POST", payload),

  rollbackPatch: (modelId: string, patchId: string) =>
    apiRequest<VerificationReport>("/transforms/rollback", "POST", {
      model_id: modelId,
      patch_id: patchId,
    }),

  runBenchmark: (payload: {
    model_id: string;
    patch_id: string;
    benchmark_suite: string;
    split: "val" | "test";
  }) => apiRequest<BenchmarkEvaluationResult>("/benchmarks/run", "POST", payload),

  createAgentSession: (payload: {
    hypothesis: string;
    model_id: string;
    max_tool_calls?: number;
    max_token_budget?: number;
  }) => apiRequest<CreateSessionResponse>("/agent/session", "POST", payload),

  executeAgentTool: (payload: {
    session_id: string;
    tool_name: string;
    tool_arguments: Record<string, any>;
  }) => apiRequest<ToolCallResponse>("/agent/tool_call", "POST", payload),

  getSessionLineage: (sessionId: string) =>
    apiRequest<ExperimentLineageResponse>(`/experiments/${encodeURIComponent(sessionId)}/lineage`),

  getCatalogEntries: (query?: string, targetLayer?: string, limit: number = 20) => {
    const params = new URLSearchParams();
    if (query) params.append("query", query);
    if (targetLayer) params.append("target_layer", targetLayer);
    params.append("limit", limit.toString());
    return apiRequest<CatalogEntriesResponse>(`/catalog/entries?${params.toString()}`);
  },

  registerCatalogEntry: (payload: {
    patch_id: string;
    session_id: string;
    hypothesis: string;
    reproduction_conditions?: Record<string, any>;
  }) => apiRequest<CatalogRegistrationResponse>("/catalog/register", "POST", payload),

  getCatalogEntryDetail: (catalogId: string) =>
    apiRequest<CatalogRecord>(`/catalog/entries/${encodeURIComponent(catalogId)}`),
};

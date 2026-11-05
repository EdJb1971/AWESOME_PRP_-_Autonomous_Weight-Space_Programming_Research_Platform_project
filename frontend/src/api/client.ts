/**
 * Typed API client. All request/response types come from `schema.d.ts`, which is
 * generated from the backend's OpenAPI spec — never edit types here by hand.
 *
 * Regenerate after any API change:
 *   weightforge openapi && npm run gen:api
 */
import createClient, { type Middleware } from "openapi-fetch";
import type { components, paths } from "./schema";

type Schemas = components["schemas"];
export type EvaluationRequest = Schemas["EvaluationRequest"];
export type ComparisonRequest = Schemas["ComparisonRequest"];
export type CandidateRegressionRequest = Schemas["CandidateRegressionRequest"];
export type BaselineRegressionRequest = Schemas["BaselineRegressionRequest"];
export type RegressionRequest = CandidateRegressionRequest | BaselineRegressionRequest;
export type RegressionCheck = Schemas["RegressionCheck"];
export type RegressionReport = Schemas["RegressionReport"];
export type FrozenProtocolRequest = Schemas["FrozenProtocolRequest"];
export type FrozenProtocolInfo = Schemas["FrozenProtocolInfo"];
export type FinalEvaluationRequest = Schemas["FinalEvaluationRequest"];
export type FinalEvaluationReport = Schemas["FinalEvaluationReport"];
export type DatasetSplitLeakage = Schemas["DatasetSplitLeakage"];
export type ExperimentSpec = Schemas["ExperimentSpec"];
export type ExperimentSpecExecutionReport = Schemas["ExperimentSpecExecutionReport"];
export type EvaluationMetric = Schemas["MetricRequirement"]["metric"];
export type LoadModelRequest = Schemas["LoadModelRequest"];
export type ModelInfo = Schemas["ModelInfo"];
export type SaveCheckpointRequest = Schemas["SaveCheckpointRequest"];
export type ModelStructure = Schemas["ModelStructure"];
export type ModuleTraceRequest = Schemas["ModuleTraceRequest"];
export type RealTraceRequest = Schemas["RealTraceRequest"];
export type RealTraceResult = Schemas["RealTraceResult"];
export type InterventionRequest = Schemas["InterventionRequest"];
export type SweepRequest = Schemas["SweepRequest"];
export type VectorRequest = Schemas["VectorRequest"];

export type SystemResourceResponse = Schemas["SystemResourceResponse"];
export type LayerInfo = Schemas["LayerInfo"];
export type ModelArchitectureManifest = Schemas["ModelArchitectureManifest"];
export type TensorSpectralSummary = Schemas["TensorSpectralSummary"];
export type LayerActivationStats = Schemas["LayerActivationStats"];
export type TraceResult = Schemas["TraceResult"];
export type CausalInterventionSpec = Schemas["CausalInterventionSpec"];
export type CausalEffectReport = Schemas["CausalEffectReport"];
export type PatchManifest = Schemas["PatchManifest"];
export type PatchApplicationResult = Schemas["PatchApplicationResult"];
export type FactorArtifact = Schemas["FactorArtifact"];
export type VerificationReport = Schemas["VerificationReport"];
export type BenchmarkRunRequest = Schemas["BenchmarkRunRequest"];
export type CreateSessionRequest = Schemas["CreateSessionRequest"];
export type CreateSessionResponse = Schemas["CreateSessionResponse"];
export type SessionStatusResponse = Schemas["SessionStatusResponse"];
export type UpdateSessionStatusRequest = Schemas["UpdateSessionStatusRequest"];
export type ApprovalItemResponse = Schemas["ApprovalItemResponse"];
export type ApprovalDecisionRequest = Schemas["ApprovalDecisionRequest"];
export type ToolCallRequest = Schemas["ToolCallRequest"];
export type ToolName = ToolCallRequest["tool_name"];
export type ToolCallResponse = Schemas["ToolCallResponse"];
export type ToolDefinitionDescriptor = Schemas["ToolDefinitionDescriptor"];
export type RecipeTemplate = Schemas["RecipeTemplate"];
export type AgentRunRequest = Schemas["AgentRunRequest"];
export type AgentRunReport = Schemas["AgentRunReport"];
export type TranscriptEntry = Schemas["TranscriptEntry"];
export type PlantedTaskSpec = Schemas["PlantedTaskSpec"];
export type AgentHarnessTrialRequest = Schemas["AgentHarnessTrialRequest"];
export type AgentHarnessTrialResult = Schemas["AgentHarnessTrialResult"];
export type AgentLeaderboardEntry = Schemas["AgentLeaderboardEntry"];
export type LineageStepNode = Schemas["LineageStepNode"];
export type ExperimentLineageResponse = Schemas["ExperimentLineageResponse"];
export type CatalogEntryItem = Schemas["CatalogEntryItem"];
export type CatalogEntriesResponse = Schemas["CatalogEntriesResponse"];
export type CatalogRegistrationRequest = Schemas["CatalogRegistrationRequest"];
export type CatalogRecord = Schemas["CatalogRecord"];
export type CatalogReplayRequest = Schemas["CatalogReplayRequest"];
export type CatalogReplayReport = Schemas["CatalogReplayReport"];
export type ExperimentArchiveExportRequest = Schemas["ExperimentArchiveExportRequest"];
export type ExperimentArchiveSummary = Schemas["ExperimentArchiveSummary"];

const TOKEN_KEY = "weightforge.authToken";
export const AUTH_REQUIRED_EVENT = "weightforge:auth-required";

function storedToken(): string {
  try {
    return sessionStorage.getItem(TOKEN_KEY) ?? "";
  } catch {
    return "";
  }
}

let authToken = storedToken();

export function setAuthToken(token: string) {
  authToken = token;
  try {
    if (token) sessionStorage.setItem(TOKEN_KEY, token);
    else sessionStorage.removeItem(TOKEN_KEY);
  } catch {
    // Browsers that disable storage can still connect for the current page load.
  }
}

export function getAuthToken(): string {
  return authToken;
}

const authMiddleware: Middleware = {
  onRequest({ request }) {
    if (authToken) request.headers.set("Authorization", `Bearer ${authToken}`);
    return request;
  },
  onResponse({ request, response }) {
    if (response.status === 401 && request.headers.get("Authorization") === `Bearer ${authToken}`) {
      setAuthToken("");
      window.dispatchEvent(new Event(AUTH_REQUIRED_EVENT));
    }
    return response;
  },
};

/** Low-level typed client: `http.GET("/api/v1/...")` with path/params/body checked against the spec. */
export const http = createClient<paths>({ baseUrl: "" });
http.use(authMiddleware);

export class ApiError extends Error {
  readonly status: number;

  constructor(status: number, message: string) {
    super(message);
    this.name = "ApiError";
    this.status = status;
  }
}

function describeError(error: unknown, response: Response): string {
  const detail = (error as { detail?: unknown } | undefined)?.detail;
  if (typeof detail === "string") return detail;
  if (detail !== undefined) return JSON.stringify(detail);
  return `HTTP ${response.status} ${response.statusText}`;
}

async function unwrap<T>(call: Promise<{ data?: T; error?: unknown; response: Response }>): Promise<T> {
  const { data, error, response } = await call;
  if (error !== undefined || data === undefined) {
    throw new ApiError(response.status, describeError(error, response));
  }
  return data;
}

export const apiClient = {
  runExperimentSpec: (body: ExperimentSpec, sessionId?: string) => unwrap(http.POST("/api/v1/experiments/specs/run", { params: { query: sessionId ? { session_id: sessionId } : {} }, body })),
  freezeProtocol: (body: FrozenProtocolRequest) => unwrap(http.POST("/api/v1/evaluations/protocols/freeze", { body })),
  getFrozenProtocol: (freezeId: string) => unwrap(http.GET("/api/v1/evaluations/protocols/{freeze_id}", { params: { path: { freeze_id: freezeId } } })),
  datasetSplitLeakage: (datasetId: string) => unwrap(http.GET("/api/v1/evaluations/split-leakage/{dataset_id}", { params: { path: { dataset_id: datasetId } } })),
  runFinalEvaluation: (body: FinalEvaluationRequest) => unwrap(http.POST("/api/v1/evaluations/final/run", { body })),
  getFinalEvaluation: (finalEvaluationId: string) => unwrap(http.GET("/api/v1/evaluations/final/{final_evaluation_id}", { params: { path: { final_evaluation_id: finalEvaluationId } } })),
  runRegression: (body: RegressionRequest) => unwrap(http.POST("/api/v1/evaluations/regressions/run", { body })),
  getRegression: (regressionId: string) => unwrap(http.GET("/api/v1/evaluations/regressions/{regression_id}", { params: { path: { regression_id: regressionId } } })),
  runComparison: (body: ComparisonRequest) => unwrap(http.POST("/api/v1/evaluations/comparisons/run", { body })),
  runEvaluation: (body: EvaluationRequest) => unwrap(http.POST("/api/v1/evaluations/run", { body })),
  getEvaluation: (evaluationId: string) => unwrap(http.GET("/api/v1/evaluations/{evaluation_id}", { params: { path: { evaluation_id: evaluationId } } })),
  listDatasets: (offset = 0) => unwrap(http.GET("/api/v1/datasets", { params: { query: { offset, limit: 20 } } })),
  datasetStarters: () => unwrap(http.GET("/api/v1/datasets/starters")),
  importDatasetStarter: (key: string) => unwrap(http.POST("/api/v1/datasets/starters/{key}", { params: { path: { key } } })),
  datasetExamples: (datasetId: string, split: "dev" | "val" | "test", offset = 0) => unwrap(http.GET("/api/v1/datasets/{dataset_id}/examples", {
    params: { path: { dataset_id: datasetId }, query: { split, offset, limit: 10 } },
  })),
  importDataset: (name: string, file: File) => unwrap(http.POST("/api/v1/datasets/import", {
    params: { query: { name } }, headers: { "Content-Type": "application/x-ndjson" },
    body: file as unknown as string, bodySerializer: () => file,
  })),
  saveCheckpoint: (modelId: string, body: SaveCheckpointRequest) => unwrap(http.POST("/api/v1/models/{model_id}/save", { params: { path: { model_id: modelId } }, body })),
  uploadFactors: (modelId: string, targetLayer: string, file: File) => unwrap(http.POST("/api/v1/transforms/factors", {
    params: { query: { model_id: modelId, target_layer: targetLayer } },
    headers: { "Content-Type": "application/octet-stream" },
    // OpenAPI represents binary bodies as strings; preserve the File's raw bytes on the wire.
    body: file as unknown as string, bodySerializer: () => file,
  })),
  savedPatchJournals: (offset = 0) => unwrap(http.GET("/api/v1/models/patch-journals/saved", { params: { query: { offset, limit: 50 } } })),
  restorePatchJournal: (modelId: string, journalId: string) => unwrap(http.POST("/api/v1/models/{model_id}/patches/restore", { params: { path: { model_id: modelId } }, body: { journal_id: journalId } })),
  patchStack: (modelId: string) => unwrap(http.GET("/api/v1/models/{model_id}/patches", { params: { path: { model_id: modelId } } })),
  revertPatch: (modelId: string, patchId: string) => unwrap(http.POST("/api/v1/models/{model_id}/patches/{patch_id}/revert", { params: { path: { model_id: modelId, patch_id: patchId } } })),
  verifyModel: (modelId: string, mode: "fast" | "full") => unwrap(http.POST("/api/v1/models/{model_id}/verify", { params: { path: { model_id: modelId } }, body: { mode } })),
  resetModel: (modelId: string, recoverCorruption: boolean) => unwrap(http.POST("/api/v1/models/{model_id}/reset", { params: { path: { model_id: modelId } }, body: { recover_corruption: recoverCorruption } })),
  intervene: (modelId: string, body: InterventionRequest) => unwrap(http.POST("/api/v1/models/{model_id}/interventions", { params: { path: { model_id: modelId } }, body })),
  sweepInterventions: (modelId: string, body: SweepRequest) => unwrap(http.POST("/api/v1/models/{model_id}/interventions/sweep", { params: { path: { model_id: modelId } }, body })),
  createVector: (modelId: string, body: VectorRequest) => unwrap(http.POST("/api/v1/models/{model_id}/vectors", { params: { path: { model_id: modelId } }, body })),
  traceTokens: (modelId: string, body: RealTraceRequest) => unwrap(http.POST("/api/v1/models/{model_id}/traces", { params: { path: { model_id: modelId } }, body })),
  cachedTrace: (modelId: string, traceId: string) => unwrap(http.GET("/api/v1/models/{model_id}/traces/{trace_id}", { params: { path: { model_id: modelId, trace_id: traceId } } })),
  modelStructure: (modelId: string) => unwrap(http.GET("/api/v1/models/{model_id}/structure", { params: { path: { model_id: modelId } } })),
  traceModule: (modelId: string, body: ModuleTraceRequest) => unwrap(http.POST("/api/v1/models/{model_id}/trace", { params: { path: { model_id: modelId } }, body })),
  listModels: () => unwrap(http.GET("/api/v1/models")),
  loadModel: (body: LoadModelRequest) => unwrap(http.POST("/api/v1/models/load", { body })),
  unloadModel: (modelId: string) => unwrap(http.DELETE("/api/v1/models/{model_id}", { params: { path: { model_id: modelId } } })),
  getSystemResources: () => unwrap(http.GET("/api/v1/system/resources")),

  inspectModel: (checkpointPath: string, modelType?: string) =>
    unwrap(http.POST("/api/v1/models/inspect", { body: { checkpoint_path: checkpointPath, model_type: modelType, allow_pickle: false } })),

  inspectTensor: (modelId: string, tensorName: string, maxSingularValues = 8, exactSvd = false) =>
    unwrap(
      http.POST("/api/v1/models/inspect/tensor", {
        body: { model_id: modelId, tensor_name: tensorName, max_singular_values: maxSingularValues, exact_svd: exactSvd },
      }),
    ),

  traceActivations: (modelId: string, prompt: string, targetLayers: string[]) =>
    unwrap(http.POST("/api/v1/activations/trace", { body: { model_id: modelId, prompt, target_layers: targetLayers } })),

  causalIntervene: (body: CausalInterventionSpec) => unwrap(http.POST("/api/v1/activations/intervene", { body })),

  applyPatch: (body: PatchManifest) => unwrap(http.POST("/api/v1/transforms/apply", { body })),

  rollbackPatch: (modelId: string, patchId: string) =>
    unwrap(http.POST("/api/v1/transforms/rollback", { body: { model_id: modelId, patch_id: patchId } })),

  runBenchmark: (body: BenchmarkRunRequest) => unwrap(http.POST("/api/v1/benchmarks/run", { body })),

  createAgentSession: (body: CreateSessionRequest) => unwrap(http.POST("/api/v1/agent/session", { body })),

  getAgentSession: (sessionId: string) =>
    unwrap(http.GET("/api/v1/agent/sessions/{session_id}", { params: { path: { session_id: sessionId } } })),

  updateAgentSessionStatus: (sessionId: string, body: UpdateSessionStatusRequest) =>
    unwrap(http.POST("/api/v1/agent/sessions/{session_id}/status", { params: { path: { session_id: sessionId } }, body })),

  listSessionApprovals: (sessionId: string) =>
    unwrap(http.GET("/api/v1/agent/sessions/{session_id}/approvals", { params: { path: { session_id: sessionId } } })),

  decideSessionApproval: (sessionId: string, approvalId: string, body: ApprovalDecisionRequest) =>
    unwrap(
      http.POST("/api/v1/agent/sessions/{session_id}/approvals/{approval_id}/decide", {
        params: { path: { session_id: sessionId, approval_id: approvalId } },
        body,
      }),
    ),

  executeAgentTool: (body: ToolCallRequest) => unwrap(http.POST("/api/v1/agent/tool_call", { body })),

  listAgentTools: () => unwrap(http.GET("/api/v1/agent/tools")),

  listAgentRecipes: () => unwrap(http.GET("/api/v1/agent/recipes")),

  runResearchAgent: (body: AgentRunRequest) => unwrap(http.POST("/api/v1/agent/run", { body })),

  getAgentTranscript: (sessionId: string) =>
    unwrap(http.GET("/api/v1/agent/sessions/{session_id}/transcript", { params: { path: { session_id: sessionId } } })),

  listAgentHarnessTasks: () => unwrap(http.GET("/api/v1/agent/harness/tasks")),

  runAgentHarnessTrial: (body: AgentHarnessTrialRequest) => unwrap(http.POST("/api/v1/agent/harness/run", { body })),

  getAgentHarnessLeaderboard: (agentConfigName?: string) =>
    unwrap(
      http.GET("/api/v1/agent/harness/leaderboard", {
        params: { query: agentConfigName ? { agent_config_name: agentConfigName } : {} },
      }),
    ),

  getSessionLineage: (sessionId: string) =>
    unwrap(http.GET("/api/v1/experiments/{session_id}/lineage", { params: { path: { session_id: sessionId } } })),

  getCatalogEntries: (query?: string, targetLayer?: string, limit = 20, offset = 0) =>
    unwrap(
      http.GET("/api/v1/catalog/entries", {
        params: { query: { query: query || undefined, target_layer: targetLayer || undefined, offset, limit } },
      }),
    ),

  registerCatalogEntry: (body: CatalogRegistrationRequest) => unwrap(http.POST("/api/v1/catalog/register", { body })),

  getCatalogEntryDetail: (catalogId: string) =>
    unwrap(http.GET("/api/v1/catalog/entries/{catalog_id}", { params: { path: { catalog_id: catalogId } } })),

  replayCatalogEntry: (catalogId: string, body: CatalogReplayRequest) =>
    unwrap(http.POST("/api/v1/catalog/entries/{catalog_id}/replay", { params: { path: { catalog_id: catalogId } }, body })),

  importCatalogWfpatch: (file: File, targetModelId?: string) =>
    unwrap(
      http.POST("/api/v1/catalog/import", {
        params: { query: targetModelId ? { target_model_id: targetModelId } : {} },
        headers: { "Content-Type": "application/zip" },
        body: file as unknown as string,
        bodySerializer: () => file,
      }),
    ),
};

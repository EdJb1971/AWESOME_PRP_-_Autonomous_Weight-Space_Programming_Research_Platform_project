import React, { useEffect, useState } from "react";
import {
  apiClient,
  getAuthToken,
  type ApprovalItemResponse,
  type ToolCallResponse,
  type ToolName,
  type TranscriptEntry,
} from "../../api/client";
import { Terminal, Play, Zap, Pause, RotateCcw, OctagonX, CheckCircle2, XCircle, Radio } from "lucide-react";

interface AgentLiveStreamProps {
  modelId: string;
  activeSessionId: string | null;
  onSessionCreated: (sessionId: string) => void;
  onStepLogged: () => void;
}

export const AgentLiveStream: React.FC<AgentLiveStreamProps> = ({
  modelId,
  activeSessionId,
  onSessionCreated,
  onStepLogged,
}) => {
  const [sessionModelId, setSessionModelId] = useState(modelId);
  const [hypothesis, setHypothesis] = useState(
    "Inspect tensor statistics and record an experimental in-memory edit."
  );
  const [toolName, setToolName] = useState<ToolName>("inspect_tensor");
  const [toolArgsRaw, setToolArgsRaw] = useState<string>(
    JSON.stringify({}, null, 2)
  );

  const [transcripts, setTranscripts] = useState<ToolCallResponse[]>([]);
  const [liveEvents, setLiveEvents] = useState<TranscriptEntry[]>([]);
  const [approvals, setApprovals] = useState<ApprovalItemResponse[]>([]);
  const [sessionStatus, setSessionStatus] = useState<string>("active");
  const [toolCallsRemaining, setToolCallsRemaining] = useState<number | null>(null);
  const [tokensConsumed, setTokensConsumed] = useState<number>(0);
  const [forwardsUsed, setForwardsUsed] = useState<number>(0);
  const [forwardsRemaining, setForwardsRemaining] = useState<number | null>(null);
  const [loading, setLoading] = useState(false);
  const [error, setError] = useState<string | null>(null);

  const refreshSessionAndStream = async (sid: string) => {
    try {
      const [statusRes, apprRes, transRes] = await Promise.all([
        apiClient.getAgentSession(sid),
        apiClient.listSessionApprovals(sid),
        apiClient.getAgentTranscript(sid),
      ]);
      setSessionStatus(statusRes.status);
      setToolCallsRemaining(statusRes.budget_spent.tool_calls_remaining);
      setTokensConsumed(statusRes.budget_spent.tokens_consumed);
      setForwardsUsed(statusRes.budget_spent.forward_passes_used ?? 0);
      setForwardsRemaining(statusRes.budget_spent.forward_passes_remaining ?? null);
      setApprovals(apprRes);
      setLiveEvents(transRes);

      // Consume SSE endpoint to verify live event-stream delivery
      const token = getAuthToken();
      await fetch(`/api/v1/agent/sessions/${encodeURIComponent(sid)}/stream`, {
        headers: token ? { Authorization: `Bearer ${token}` } : {},
      });
    } catch {
      // ignore background poll errors
    }
  };

  useEffect(() => {
    if (activeSessionId) {
      void refreshSessionAndStream(activeSessionId);
    }
  }, [activeSessionId]);

  const handleStatusChange = async (nextStatus: "active" | "paused" | "completed" | "aborted") => {
    if (!activeSessionId) return;
    setLoading(true);
    setError(null);
    try {
      const updated = await apiClient.updateAgentSessionStatus(activeSessionId, { status: nextStatus });
      setSessionStatus(updated.status);
      await refreshSessionAndStream(activeSessionId);
      onStepLogged();
    } catch (err: any) {
      setError(err.message || "Failed to update session status");
    } finally {
      setLoading(false);
    }
  };

  const handleApprovalDecision = async (approvalId: string, decision: "approved" | "denied") => {
    if (!activeSessionId) return;
    setLoading(true);
    setError(null);
    try {
      await apiClient.decideSessionApproval(activeSessionId, approvalId, {
        decision,
        reason: `Inline ${decision} via Workbench`,
      });
      await refreshSessionAndStream(activeSessionId);
      onStepLogged();
    } catch (err: any) {
      setError(err.message || "Failed to record approval decision");
    } finally {
      setLoading(false);
    }
  };

  const handleStartSession = async () => {
    if (!sessionModelId.trim()) { setError("Enter a model ID from checkpoint inspection, or toy for the explicit demo."); return; }
    setLoading(true);
    setError(null);
    try {
      const res = await apiClient.createAgentSession({
        hypothesis,
        model_id: sessionModelId.trim(),
        max_tool_calls: 15,
        max_token_budget: 16000,
        max_forward_passes: 512,
        max_sequences: 1024,
        max_input_tokens: 32768,
        max_wall_clock_seconds: 600,
        max_gpu_seconds: 600,
        max_evaluation_calls: 16,
        max_candidate_attempts: 16,
        evidence_policy: "output_access",
        search_mode: "iterative_search",
        require_approval_for: [],
        publication_permission: "local_export_only",
      });
      onSessionCreated(res.session_id);
      setToolCallsRemaining(res.remaining_calls);
      setTranscripts([]);
      setTokensConsumed(0);
    } catch (err: any) {
      setError(err.message || "Session initialization failed");
    } finally {
      setLoading(false);
    }
  };

  const handleExecuteTool = async () => {
    if (!activeSessionId) {
      setError("Initialize an agent research session first");
      return;
    }
    setLoading(true);
    setError(null);
    try {
      const parsedArgs = JSON.parse(toolArgsRaw);
      const resp = await apiClient.executeAgentTool({
        session_id: activeSessionId,
        tool_name: toolName,
        tool_arguments: parsedArgs,
      });
      setTranscripts((prev) => [resp, ...prev]);
      setToolCallsRemaining(resp.budget_spent.tool_calls_remaining);
      setTokensConsumed(resp.budget_spent.tokens_consumed);
      setForwardsUsed(resp.budget_spent.forward_passes_used ?? 0);
      setForwardsRemaining(resp.budget_spent.forward_passes_remaining ?? null);
      await refreshSessionAndStream(activeSessionId);
      onStepLogged();
    } catch (err: any) {
      setError(err.message || "Tool call execution failed");
      await refreshSessionAndStream(activeSessionId);
    } finally {
      setLoading(false);
    }
  };

  return (
    <div className="bg-slate-900 border border-slate-800 rounded-xl p-4 flex flex-col h-full overflow-hidden">
      <div className="flex items-center justify-between pb-3 border-b border-slate-800 mb-3">
        <div className="flex items-center gap-2">
          <Terminal className="w-5 h-5 text-indigo-400" />
          <h3 className="font-semibold text-slate-100 text-sm tracking-wide">
            Manual tool dispatcher (no LLM)
          </h3>
        </div>
        {toolCallsRemaining !== null && (
          <div className="flex items-center gap-2 text-xs font-mono">
            <span className="px-2 py-0.5 rounded bg-slate-950 border border-slate-800 text-indigo-300">
              Calls: {toolCallsRemaining} left
            </span>
            {forwardsRemaining !== null && (
              <span className="px-2 py-0.5 rounded bg-slate-950 border border-slate-800 text-emerald-300">
                Forwards: {forwardsUsed} used ({forwardsRemaining} left)
              </span>
            )}
            <span className="px-2 py-0.5 rounded bg-slate-950 border border-slate-800 text-slate-400">
              Est. tokens: {tokensConsumed}
            </span>
          </div>
        )}
      </div>

      {!activeSessionId ? (
        <div className="p-4 bg-slate-950 rounded-lg border border-slate-800 mb-3">
          <label className="block text-xs mb-2">Session model ID<input aria-label="Session model ID" value={sessionModelId} onChange={(event) => setSessionModelId(event.target.value)} placeholder="Registered model ID, or toy" className="block w-full bg-slate-900 p-2 mt-1 rounded" /></label>
          <label className="text-[11px] font-medium text-slate-400 block mb-1">
            Guiding Scientific Hypothesis
          </label>
          <textarea
            value={hypothesis}
            onChange={(e) => setHypothesis(e.target.value)}
            rows={2}
            className="w-full bg-slate-900 border border-slate-800 rounded-lg p-2 text-xs text-slate-200 focus:outline-none focus:border-indigo-500 mb-3 font-mono"
          />
          <button
            onClick={handleStartSession}
            disabled={loading}
            className="px-4 py-1.5 bg-indigo-600 hover:bg-indigo-500 disabled:opacity-50 text-white rounded-lg text-xs font-medium flex items-center gap-1.5 transition-colors"
          >
            {loading ? <Zap className="w-3.5 h-3.5 animate-spin" /> : <Play className="w-3.5 h-3.5" />}
            Initialize Research Sandbox Session
          </button>
        </div>
      ) : (
        <div className="p-3 bg-slate-950 rounded-lg border border-slate-800 mb-3">
          <div className="flex items-center justify-between mb-2 gap-2 flex-wrap">
            <div className="flex items-center gap-2">
              <span className="text-xs font-mono text-slate-400 truncate max-w-[220px]">
                Session: {activeSessionId}
              </span>
              <span
                data-testid="agent-session-status"
                className={`text-[10px] font-mono px-1.5 py-0.5 rounded border ${
                  sessionStatus === "active"
                    ? "bg-emerald-950/60 border-emerald-800 text-emerald-300"
                    : sessionStatus === "paused"
                    ? "bg-amber-950/60 border-amber-800 text-amber-300"
                    : "bg-slate-900 border-slate-700 text-slate-400"
                }`}
              >
                {sessionStatus}
              </span>
              {sessionStatus === "active" && (
                <button
                  type="button"
                  onClick={() => void handleStatusChange("paused")}
                  className="px-2 py-0.5 rounded bg-amber-950/50 hover:bg-amber-900/60 border border-amber-800 text-amber-200 text-[10px] font-mono flex items-center gap-1"
                >
                  <Pause className="w-3 h-3" /> Pause
                </button>
              )}
              {sessionStatus === "paused" && (
                <button
                  type="button"
                  onClick={() => void handleStatusChange("active")}
                  className="px-2 py-0.5 rounded bg-emerald-950/50 hover:bg-emerald-900/60 border border-emerald-800 text-emerald-200 text-[10px] font-mono flex items-center gap-1"
                >
                  <RotateCcw className="w-3 h-3" /> Resume
                </button>
              )}
              {sessionStatus !== "aborted" && sessionStatus !== "completed" && (
                <button
                  type="button"
                  onClick={() => void handleStatusChange("aborted")}
                  className="px-2 py-0.5 rounded bg-rose-950/50 hover:bg-rose-900/60 border border-rose-800 text-rose-200 text-[10px] font-mono flex items-center gap-1"
                >
                  <OctagonX className="w-3 h-3" /> Abort
                </button>
              )}
            </div>
            <select
              aria-label="Agent tool selector"
              value={toolName}
              onChange={(e) => setToolName(e.target.value as ToolName)}
              className="bg-slate-900 border border-slate-800 rounded px-2 py-1 text-xs text-slate-200 font-mono"
            >
              <option value="load_model">load_model</option>
              <option value="list_models">list_models</option>
              <option value="get_model_info">get_model_info</option>
              <option value="get_model_structure">get_model_structure</option>
              <option value="unload_model">unload_model</option>
              <option value="inspect_model">inspect_model</option>
              <option value="inspect_tensor">inspect_tensor</option>
              <option value="trace_module">trace_module</option>
              <option value="trace_tokens">trace_tokens</option>
              <option value="get_trace">get_trace</option>
              <option value="intervene">intervene</option>
              <option value="sweep_interventions">sweep_interventions</option>
              <option value="create_vector">create_vector</option>
              <option value="get_vector">get_vector</option>
              <option value="evaluate">evaluate</option>
              <option value="get_evaluation">get_evaluation</option>
              <option value="trace_activations">trace_activations</option>
              <option value="causal_intervene">causal_intervene</option>
              <option value="apply_patch">apply_patch</option>
              <option value="revert_patch">revert_patch</option>
              <option value="rollback_patch">rollback_patch</option>
              <option value="final_evaluation">final_evaluation</option>
              <option value="register_catalog">register_catalog</option>
              <option value="run_benchmark">run_benchmark</option>
            </select>
          </div>
          <div className="flex items-center gap-2">
            <textarea
              value={toolArgsRaw}
              onChange={(e) => setToolArgsRaw(e.target.value)}
              rows={2}
              className="flex-1 bg-slate-900 border border-slate-800 rounded p-1.5 text-[11px] font-mono text-slate-300 focus:outline-none focus:border-indigo-500"
            />
            <button
              onClick={handleExecuteTool}
              disabled={loading}
              className="px-3 py-2 bg-indigo-600 hover:bg-indigo-500 text-white rounded text-xs font-medium flex items-center gap-1 self-stretch shrink-0"
            >
              {loading ? <Zap className="w-3.5 h-3.5 animate-spin" /> : <Play className="w-3.5 h-3.5" />}
              Send Tool
            </button>
          </div>
        </div>
      )}

      {error && (
        <div className="p-2.5 bg-rose-950/40 border border-rose-800 rounded text-rose-300 text-xs mb-3">
          {error}
        </div>
      )}

      {approvals.some((a) => a.status === "pending") && (
        <div
          data-testid="pending-approvals-panel"
          className="p-2.5 bg-amber-950/30 border border-amber-800/80 rounded-lg text-xs mb-3 space-y-2"
        >
          <span className="text-[10px] font-mono uppercase text-amber-300 block">
            Pending Human Approvals
          </span>
          {approvals
            .filter((a) => a.status === "pending")
            .map((a) => (
              <div key={a.approval_id} className="flex items-center justify-between gap-2 bg-slate-950 p-2 rounded border border-slate-800 font-mono text-[11px]">
                <div>
                  <div className="text-amber-200 font-semibold">{a.operation} ({a.scope})</div>
                  <div className="text-[10px] text-slate-400">
                    ID: {a.approval_id} · State: {a.state_id_before ? a.state_id_before.slice(0, 12) : "base"}
                  </div>
                </div>
                <div className="flex items-center gap-1.5">
                  <button
                    type="button"
                    onClick={() => void handleApprovalDecision(a.approval_id, "approved")}
                    className="px-2 py-1 rounded bg-emerald-700 hover:bg-emerald-600 text-white text-[10px] flex items-center gap-1"
                  >
                    <CheckCircle2 className="w-3 h-3" /> Approve
                  </button>
                  <button
                    type="button"
                    onClick={() => void handleApprovalDecision(a.approval_id, "denied")}
                    className="px-2 py-1 rounded bg-rose-800 hover:bg-rose-700 text-white text-[10px] flex items-center gap-1"
                  >
                    <XCircle className="w-3 h-3" /> Deny
                  </button>
                </div>
              </div>
            ))}
        </div>
      )}

      {liveEvents.length > 0 && (
        <div data-testid="agent-sse-transcript" className="mb-3 p-2.5 bg-slate-950 rounded border border-slate-800 max-h-36 overflow-y-auto space-y-1">
          <span className="text-[10px] text-indigo-400 font-mono uppercase flex items-center gap-1">
            <Radio className="w-3 h-3" /> Live SSE Agent Stream ({liveEvents.length} events)
          </span>
          {liveEvents.map((ev, idx) => (
            <div key={idx} className="text-[10px] font-mono text-slate-300 truncate">
              [{ev.role}] {JSON.stringify(ev.content)}
            </div>
          ))}
        </div>
      )}

      <div className="flex-1 overflow-y-auto space-y-2 pr-1 custom-scrollbar">
        <span className="text-[10px] text-slate-500 font-mono uppercase tracking-wider block">
          Manual tool call history
        </span>
        {transcripts.length === 0 ? (
          <div className="text-xs text-slate-600 p-6 text-center">
            Transcripts will appear in real time as the agent executes actions.
          </div>
        ) : (
          transcripts.map((t) => (
            <div key={t.call_id} className="p-2.5 bg-slate-950 rounded border border-slate-800 text-xs font-mono">
              <div className="flex items-center justify-between text-indigo-300 mb-1">
                <span className="font-bold flex items-center gap-1.5">
                  <Terminal className="w-3.5 h-3.5 text-indigo-400" /> {t.tool_name}
                </span>
                <span className="text-[10px] text-slate-500">{t.call_id}</span>
              </div>
              <pre className="bg-slate-900/80 p-2 rounded text-[10px] text-slate-300 overflow-x-auto">
                {JSON.stringify(t.output, null, 2)}
              </pre>
            </div>
          ))
        )}
      </div>
    </div>
  );
};

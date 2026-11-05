import React from "react";
import { useQuery } from "@tanstack/react-query";
import { apiClient } from "../../api/client";
import { GitBranch, Clock, RefreshCw } from "lucide-react";

interface LineageGraphProps {
  sessionId: string | null;
}

export const LineageGraph: React.FC<LineageGraphProps> = ({
  sessionId,
}) => {
  const query = useQuery({
    queryKey: ["lineage", sessionId],
    queryFn: () => apiClient.getSessionLineage(sessionId!),
    enabled: Boolean(sessionId),
  });
  const lineage = query.data ?? null;
  const loading = query.isFetching;
  const fetchLineage = () => query.refetch();

  if (!sessionId) {
    return (
      <div className="bg-slate-900 border border-slate-800 rounded-xl p-8 flex flex-col items-center justify-center text-center h-full text-slate-500">
        <GitBranch className="w-10 h-10 text-slate-700 mb-2" />
        <p className="text-xs">The session log records manually invoked tools; branching DAG support is planned.</p>
      </div>
    );
  }

  return (
    <div className="bg-slate-900 border border-slate-800 rounded-xl p-4 flex flex-col h-full overflow-hidden">
      <div className="flex items-center justify-between pb-3 border-b border-slate-800 mb-3">
        <div className="flex items-center gap-2">
          <GitBranch className="w-5 h-5 text-indigo-400" />
          <h3 className="font-semibold text-slate-100 text-sm tracking-wide">
            Experiment Log
          </h3>
        </div>
        <button
          onClick={fetchLineage}
          disabled={loading}
          className="p-1 text-slate-400 hover:text-slate-200 transition-colors"
        >
          <RefreshCw className={`w-3.5 h-3.5 ${loading ? "animate-spin" : ""}`} />
        </button>
      </div>

      {lineage && (
        <div className="mb-3 p-2.5 bg-slate-950 rounded-lg border border-slate-800 text-xs space-y-1">
          <span className="text-[10px] text-slate-500 block uppercase font-mono">Hypothesis</span>
          <p className="text-slate-300 font-medium italic">"{lineage.hypothesis}"</p>
          {lineage.branches && lineage.branches.length > 0 && (
            <p className="text-[11px] text-indigo-300 font-mono">
              DAG branches: {lineage.branches.length} · Head: {lineage.head_run_id ? lineage.head_run_id.slice(0, 12) : "baseline"}
            </p>
          )}
        </div>
      )}

      <div className="flex-1 overflow-y-auto space-y-2 pr-1 custom-scrollbar">
        {!lineage || lineage.steps.length === 0 ? (
          <div className="p-8 text-center text-xs text-slate-500">
            No lineage steps recorded yet for this session.
          </div>
        ) : (
          lineage.steps.map((step, idx) => (
            <div
              key={step.step_id}
              className="p-3 bg-slate-950/70 border border-slate-800/80 rounded-lg flex flex-col gap-2 text-xs"
            >
              <div className="flex items-start gap-3">
                <div className="w-6 h-6 rounded-full bg-indigo-950 border border-indigo-700/80 text-indigo-300 flex items-center justify-center font-mono text-[10px] shrink-0">
                  {idx + 1}
                </div>
                <div className="flex-1 min-w-0">
                  <div className="flex items-center justify-between mb-1">
                    <span className="font-mono font-semibold text-indigo-300">
                      {step.action}
                    </span>
                    <span className="text-[10px] font-mono text-slate-500 flex items-center gap-1">
                      <Clock className="w-3 h-3" />
                      {new Date(step.timestamp).toLocaleTimeString()}
                    </span>
                  </div>
                  <span className="text-[10px] px-1.5 py-0.5 rounded bg-slate-900 border border-slate-800 text-slate-400 font-mono">
                    Phase: {step.phase}
                  </span>
                  {step.parent_step_id && (
                    <span className="ml-2 text-[10px] px-1.5 py-0.5 rounded bg-slate-900 border border-slate-800 text-indigo-300 font-mono">
                      Parent: {step.parent_step_id.slice(0, 10)}
                    </span>
                  )}
                  {step.state_id && (
                    <span className="ml-2 text-[10px] px-1.5 py-0.5 rounded bg-slate-900 border border-slate-800 text-emerald-300 font-mono">
                      State: {step.state_id.slice(0, 12)}…
                    </span>
                  )}
                </div>
              </div>
              <details className="text-[10px] font-mono text-slate-400">
                <summary className="cursor-pointer hover:text-slate-200">Inputs & outputs provenance</summary>
                <div className="mt-1 space-y-1 bg-slate-900/80 p-2 rounded border border-slate-800 overflow-x-auto">
                  {step.content_digest_after && <div>Digest after: {step.content_digest_after}</div>}
                  <div>Args: {JSON.stringify(step.tool_arguments)}</div>
                </div>
              </details>
            </div>
          ))
        )}
      </div>
    </div>
  );
};

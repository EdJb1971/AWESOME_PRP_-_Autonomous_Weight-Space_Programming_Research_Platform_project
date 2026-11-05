import React, { useState } from "react";
import { useMutation, useQuery, useQueryClient } from "@tanstack/react-query";
import { apiClient } from "../../api/client";
import { Database, Search, ChevronRight, X, CheckCircle2, Play } from "lucide-react";

export const CatalogBrowser: React.FC = () => {
  const queryClient = useQueryClient();
  const [query, setQuery] = useState("");
  const [targetLayer, setTargetLayer] = useState("");
  const [offset, setOffset] = useState(0);
  const [selectedId, setSelectedId] = useState<string | null>(null);
  const [regressionId, setRegressionId] = useState("");
  const [replayModelId, setReplayModelId] = useState("");
  const [wfpatchFile, setWfpatchFile] = useState<File | null>(null);

  const models = useQuery({ queryKey: ["models"], queryFn: apiClient.listModels });
  const importMutation = useMutation({
    mutationFn: () => apiClient.importCatalogWfpatch(wfpatchFile!, models.data?.[0]?.model_id),
    onSuccess: (imported) => {
      setWfpatchFile(null);
      setSelectedId(imported.catalog_id);
      void queryClient.invalidateQueries({ queryKey: ["catalog", "entries"] });
    },
  });
  const entries = useQuery({
    queryKey: ["catalog", "entries", query, targetLayer, offset],
    queryFn: () => apiClient.getCatalogEntries(query, targetLayer, 20, offset),
    placeholderData: (previous) => previous,
  });
  const detail = useQuery({
    queryKey: ["catalog", "entry", selectedId],
    queryFn: () => apiClient.getCatalogEntryDetail(selectedId!),
    enabled: Boolean(selectedId),
  });
  const registerMutation = useMutation({
    mutationFn: () => apiClient.registerCatalogEntry({ regression_id: regressionId.trim() }),
    onSuccess: (created) => {
      setRegressionId("");
      setSelectedId(created.catalog_id);
      void queryClient.invalidateQueries({ queryKey: ["catalog", "entries"] });
    },
  });
  const replayMutation = useMutation({
    mutationFn: ({ catalogId, modelId }: { catalogId: string; modelId: string }) =>
      apiClient.replayCatalogEntry(catalogId, { model_id: modelId, simulate_cross_device_logit_delta: 0 }),
  });

  const catalogData = entries.data ?? null;
  const selectedEntry = selectedId ? detail.data ?? null : null;
  const activeReplayModel = replayModelId || models.data?.[0]?.model_id || "";

  return (
    <div className="bg-slate-900 border border-slate-800 rounded-xl p-4 flex flex-col h-full overflow-hidden gap-3">
      <div className="flex items-center justify-between pb-3 border-b border-slate-800">
        <div className="flex items-center gap-2">
          <Database className="w-5 h-5 text-indigo-400" />
          <h3 className="font-semibold text-slate-100 text-sm tracking-wide">
            Transformation Catalog & Reproducible Artifacts
          </h3>
        </div>
        <span className="text-xs font-mono text-indigo-300 bg-indigo-950 px-2 py-0.5 rounded border border-indigo-800">
          {catalogData ? catalogData.total : 0} Total Entries
        </span>
      </div>

      <form
        aria-label="Register verified artifact"
        className="flex flex-wrap items-end gap-2 bg-slate-950 p-3 rounded-lg border border-slate-800"
        onSubmit={(e) => {
          e.preventDefault();
          if (regressionId.trim()) registerMutation.mutate();
        }}
      >
        <label className="grid gap-1 text-xs flex-1 min-w-64">
          Passed regression report ID
          <input
            value={regressionId}
            onChange={(e) => setRegressionId(e.target.value)}
            placeholder="32-char hex regression_id that passed target + preservation gates"
            pattern="[0-9a-f]{32}"
            required
            className="bg-slate-900 border border-slate-800 rounded px-2.5 py-1.5 font-mono text-xs text-slate-200"
          />
        </label>
        <button
          disabled={!regressionId.trim() || registerMutation.isPending}
          className="rounded bg-indigo-600 px-3 py-1.5 text-xs font-medium disabled:opacity-50"
        >
          {registerMutation.isPending ? "Registering…" : "Register to catalog"}
        </button>
      </form>
      <div className="flex flex-wrap items-center gap-2 bg-slate-950 p-2.5 rounded-lg border border-slate-800 text-xs">
        <label className="flex items-center gap-2">
          <span>Import .wfpatch:</span>
          <input
            aria-label="Import .wfpatch file"
            type="file"
            accept=".wfpatch,.zip"
            onChange={(e) => setWfpatchFile(e.target.files?.[0] ?? null)}
            className="text-xs max-w-60"
          />
        </label>
        <button
          type="button"
          disabled={!wfpatchFile || importMutation.isPending}
          onClick={() => importMutation.mutate()}
          className="rounded bg-slate-800 px-3 py-1 text-xs disabled:opacity-50"
        >
          {importMutation.isPending ? "Importing…" : "Import .wfpatch"}
        </button>
      </div>
      {(registerMutation.error || importMutation.error) && (
        <p role="alert" className="text-xs text-rose-300">
          {(registerMutation.error || importMutation.error)?.message}
        </p>
      )}

      <div className="grid grid-cols-1 md:grid-cols-2 gap-2.5">
        <div className="relative">
          <Search className="w-4 h-4 text-slate-400 absolute left-2.5 top-2.5" />
          <input
            type="text"
            value={query}
            onChange={(e) => {
              setQuery(e.target.value);
              setOffset(0);
            }}
            placeholder="Search by hypothesis or category..."
            className="w-full bg-slate-950 border border-slate-800 rounded-lg pl-8 pr-3 py-1.5 text-xs text-slate-200 focus:outline-none focus:border-indigo-500"
          />
        </div>
        <input
          type="text"
          value={targetLayer}
          onChange={(e) => {
            setTargetLayer(e.target.value);
            setOffset(0);
          }}
          placeholder="Filter by target layer (e.g., lm_head.weight)..."
          className="w-full bg-slate-950 border border-slate-800 rounded-lg px-3 py-1.5 text-xs text-slate-200 font-mono focus:outline-none focus:border-indigo-500"
        />
      </div>

      <div className="flex-1 overflow-y-auto space-y-2 pr-1 custom-scrollbar">
        {!catalogData || (catalogData.entries ?? []).length === 0 ? (
          <div className="p-12 text-center text-xs text-slate-500">
            No catalog entries match the filter criteria.
          </div>
        ) : (
          (catalogData.entries ?? []).map((entry) => (
            <div
              key={entry.catalog_id}
              onClick={() => setSelectedId(entry.catalog_id)}
              className="p-3 bg-slate-950 hover:bg-slate-800/50 border border-slate-800 rounded-lg transition-all cursor-pointer flex items-center justify-between group"
            >
              <div className="min-w-0 pr-3">
                <div className="flex items-center gap-2 mb-1">
                  <span className="font-mono font-bold text-xs text-indigo-300">
                    {entry.patch_name}
                  </span>
                  <span
                    className={`text-[10px] font-mono px-1.5 py-0.5 rounded border ${
                      entry.verification_status === "verified"
                        ? "bg-emerald-950 border-emerald-800 text-emerald-300"
                        : "bg-amber-950 border-amber-800 text-amber-300"
                    }`}
                  >
                    {entry.verification_status}
                  </span>
                  <span className="text-[10px] font-mono px-1.5 py-0.5 rounded bg-slate-900 border border-slate-800 text-slate-400">
                    {entry.transform_category}
                  </span>
                  <span className="text-[10px] font-mono text-slate-500">
                    {entry.target_layer}
                  </span>
                </div>
                <p className="text-xs text-slate-300 truncate max-w-xl">
                  {entry.hypothesis}
                </p>
              </div>
              <div className="flex items-center gap-3 shrink-0">
                <div className="text-right text-xs font-mono">
                  <span className="text-slate-500 block text-[10px]">Score delta</span>
                  <span className="text-emerald-300 font-semibold">
                    {(entry.candidate_score - entry.baseline_score).toFixed(3)}
                  </span>
                </div>
                <ChevronRight className="w-4 h-4 text-slate-600 group-hover:text-indigo-400 transition-colors" />
              </div>
            </div>
          ))
        )}
      </div>

      {catalogData && catalogData.total > 20 && (
        <div className="flex justify-between text-xs pt-2 border-t border-slate-800">
          <button
            disabled={offset === 0}
            onClick={() => setOffset(Math.max(0, offset - 20))}
            className="px-2 py-1 rounded bg-slate-800 disabled:opacity-50"
          >
            Previous page
          </button>
          <button
            disabled={offset + 20 >= catalogData.total}
            onClick={() => setOffset(offset + 20)}
            className="px-2 py-1 rounded bg-slate-800 disabled:opacity-50"
          >
            Next page
          </button>
        </div>
      )}

      {selectedEntry && (
        <div className="fixed inset-0 bg-slate-950/80 backdrop-blur-sm z-50 flex items-center justify-center p-4">
          <div className="bg-slate-900 border border-slate-800 rounded-xl p-5 max-w-2xl w-full max-h-[85vh] overflow-y-auto custom-scrollbar shadow-2xl space-y-3 text-xs">
            <div className="flex items-center justify-between pb-3 border-b border-slate-800">
              <div className="flex items-center gap-2">
                <CheckCircle2 className="w-5 h-5 text-emerald-400" />
                <h4 className="font-semibold text-slate-100 text-sm">
                  {selectedEntry.verification_status === "verified" ? "Verified Artifact" : "Unverified Legacy Record"}: {selectedEntry.patch_name}
                </h4>
              </div>
              <button
                onClick={() => {
                  setSelectedId(null);
                  replayMutation.reset();
                }}
                className="p-1 text-slate-400 hover:text-slate-200"
              >
                <X className="w-4 h-4" />
              </button>
            </div>

            <div>
              <span className="text-slate-500 uppercase font-mono text-[10px] block">Hypothesis</span>
              <p className="text-slate-200 mt-0.5">{selectedEntry.hypothesis}</p>
            </div>

            {selectedEntry.verification_status === "verified" && (
              <div className="p-3 bg-slate-950 rounded border border-slate-800 space-y-2">
                <p className="font-mono text-[11px] break-all">
                  Base: {selectedEntry.base_fingerprint}<br />
                  State: {selectedEntry.state_id}<br />
                  Content: {selectedEntry.content_digest}
                </p>
                <div className="flex flex-wrap items-center gap-2 pt-1">
                  <select
                    aria-label="Replay target model"
                    value={activeReplayModel}
                    onChange={(e) => setReplayModelId(e.target.value)}
                    className="rounded bg-slate-900 border border-slate-800 p-1.5 text-xs"
                  >
                    <option value="">Select loaded base model</option>
                    {models.data?.map((m) => (
                      <option key={m.model_id} value={m.model_id}>
                        {m.model_type} · {m.model_id.slice(0, 8)}
                      </option>
                    ))}
                  </select>
                  <button
                    disabled={!activeReplayModel || replayMutation.isPending}
                    onClick={() =>
                      replayMutation.mutate({ catalogId: selectedEntry.catalog_id, modelId: activeReplayModel })
                    }
                    className="flex items-center gap-1 rounded bg-emerald-700 px-3 py-1.5 text-xs font-medium text-white disabled:opacity-50"
                  >
                    <Play className="w-3.5 h-3.5" />
                    {replayMutation.isPending ? "Replaying…" : "Replay artifact"}
                  </button>
                </div>
                {replayMutation.error && (
                  <p role="alert" className="text-rose-300">
                    {replayMutation.error.message}
                  </p>
                )}
                {replayMutation.data && (
                  <div role="region" aria-label="Replay report" className="p-2.5 bg-slate-900 rounded border border-emerald-800/60 space-y-1">
                    <p role="status" className="text-emerald-300 font-semibold">
                      Replay achieved: {replayMutation.data.achieved_level} · Weights R1: {String(replayMutation.data.weights_r1)}
                    </p>
                    <p className="font-mono text-[11px]">
                      Max metric delta: {replayMutation.data.max_abs_metric_delta.toExponential(3)} · R2: {String(replayMutation.data.outputs_r2)} · R3: {String(replayMutation.data.outputs_r3)} · R4: {String(replayMutation.data.outputs_r4)}
                    </p>
                  </div>
                )}
              </div>
            )}

            <div>
              <span className="text-slate-500 uppercase font-mono text-[10px] block mb-1">Mathematical Definition</span>
              <pre className="bg-slate-950 p-2 rounded border border-slate-800 font-mono text-[11px] text-slate-300 overflow-x-auto">
                {JSON.stringify(selectedEntry.mathematical_definition, null, 2)}
              </pre>
            </div>
            <div>
              <span className="text-slate-500 uppercase font-mono text-[10px] block mb-1">Regression Matrix</span>
              <pre className="bg-slate-950 p-2 rounded border border-slate-800 font-mono text-[11px] text-emerald-300 overflow-x-auto">
                {JSON.stringify(selectedEntry.regression_matrix, null, 2)}
              </pre>
            </div>
          </div>
        </div>
      )}
    </div>
  );
};

import React, { useState } from "react";
import { useQuery } from "@tanstack/react-query";
import { apiClient } from "../../api/client";
import { BarChart2, Activity, Zap, CheckCircle2, AlertCircle, Grid } from "lucide-react";

interface TensorInspectorProps {
  modelId: string;
  selectedTensor: string | null;
}

export const TensorInspector: React.FC<TensorInspectorProps> = ({
  modelId,
  selectedTensor,
}) => {
  const [svdLogScale, setSvdLogScale] = useState(true);
  const query = useQuery({
    queryKey: ["tensor", modelId, selectedTensor],
    queryFn: () => apiClient.inspectTensor(modelId, selectedTensor!, 8),
    enabled: Boolean(modelId && selectedTensor),
  });
  const summary = query.data ?? null;
  const singularValues = summary?.singular_values ?? [];
  const histCounts = summary?.histogram_counts ?? [];
  const histEdges = summary?.histogram_edges ?? [];
  const rowNorms = summary?.row_norms ?? [];
  const colNorms = summary?.col_norms ?? [];
  const patchedElements = summary?.patched_elements ?? 0;
  const patchedCoords = summary?.patched_coordinates ?? [];
  const loading = query.isFetching;
  const error = query.isError ? query.error.message || "Failed to analyze tensor" : null;

  if (!selectedTensor) {
    return (
      <div className="bg-slate-900 border border-slate-800 rounded-xl p-8 flex flex-col items-center justify-center text-center h-full text-slate-500">
        <Activity className="w-10 h-10 text-slate-700 mb-2 animate-pulse" />
        <p className="text-xs">Select a parameter tensor from the parameter table to inspect spectral properties.</p>
      </div>
    );
  }

  return (
    <div className="bg-slate-900 border border-slate-800 rounded-xl p-4 flex flex-col h-full overflow-y-auto custom-scrollbar">
      <div className="flex items-center justify-between pb-3 border-b border-slate-800 mb-3">
        <div className="flex items-center gap-2">
          <BarChart2 className="w-5 h-5 text-indigo-400" />
          <h3 className="font-semibold text-slate-100 text-sm tracking-wide">
            Tensor Parameter Inspector
          </h3>
        </div>
        <span className="px-2 py-0.5 text-xs font-mono bg-slate-950 text-indigo-400 rounded border border-slate-800 truncate max-w-[200px]">
          {selectedTensor}
        </span>
      </div>

      {loading ? (
        <div className="flex-1 flex items-center justify-center text-xs text-indigo-400 gap-2">
          <Zap className="w-4 h-4 animate-spin" /> Computing spectral decomposition (SVD) & distribution stats...
        </div>
      ) : error ? (
        <div className="p-4 bg-rose-950/40 border border-rose-800/80 rounded-lg text-rose-300 text-xs flex items-center gap-2">
          <AlertCircle className="w-4 h-4 text-rose-400 shrink-0" />
          <span>{error}</span>
        </div>
      ) : summary ? (
        <div className="space-y-4">
          <div className="grid grid-cols-2 md:grid-cols-4 gap-2.5">
            <div className="bg-slate-950 p-2.5 rounded-lg border border-slate-800">
              <span className="text-[10px] text-slate-400 uppercase tracking-wider block">Shape</span>
              <span className="text-xs font-mono font-medium text-slate-200">
                [{summary.shape.join(", ")}]
              </span>
            </div>
            <div className="bg-slate-950 p-2.5 rounded-lg border border-slate-800">
              <span className="text-[10px] text-slate-400 uppercase tracking-wider block">Sparsity</span>
              <span className="text-xs font-mono font-medium text-slate-200">
                {(summary.sparsity_ratio * 100).toFixed(2)}%
              </span>
            </div>
            <div className="bg-slate-950 p-2.5 rounded-lg border border-slate-800">
              <span className="text-[10px] text-slate-400 uppercase tracking-wider block">L1 Norm</span>
              <span className="text-xs font-mono font-medium text-slate-200">
                {summary.l1_norm.toFixed(3)}
              </span>
            </div>
            <div className="bg-slate-950 p-2.5 rounded-lg border border-slate-800">
              <span className="text-[10px] text-slate-400 uppercase tracking-wider block">L2 Frobenius</span>
              <span className="text-xs font-mono font-medium text-slate-200">
                {summary.l2_norm.toFixed(3)}
              </span>
            </div>
          </div>

          {singularValues.length > 0 && (
            <div className="bg-slate-950 p-3 rounded-lg border border-slate-800" aria-label="SVD spectrum">
              <div className="flex items-center justify-between mb-2">
                <span className="text-xs font-medium text-slate-300">Top Singular Values (SVD Spectrum)</span>
                <label className="flex items-center gap-1 text-[10px] font-mono text-slate-400 cursor-pointer">
                  <input
                    type="checkbox"
                    checked={svdLogScale}
                    onChange={(e) => setSvdLogScale(e.target.checked)}
                  />
                  Log-scale
                </label>
              </div>
              <div className="flex items-end gap-1.5 h-20 pt-2 px-1 border-b border-slate-800">
                {(() => {
                  const scaled = singularValues.map((v) =>
                    svdLogScale ? Math.log10(Math.max(v, 1e-6) + 1) : v,
                  );
                  const maxVal = Math.max(...scaled, 1e-4);
                  return singularValues.map((val, idx) => {
                    const heightPct = Math.max(8, (scaled[idx] / maxVal) * 100);
                    return (
                      <div key={idx} className="flex-1 flex flex-col items-center gap-1 group">
                        <div
                          style={{ height: `${heightPct}%` }}
                          className="w-full bg-gradient-to-t from-indigo-600 to-indigo-400 rounded-t transition-all group-hover:from-indigo-500 group-hover:to-indigo-300"
                        />
                        <span className="text-[9px] font-mono text-slate-400">{val.toFixed(2)}</span>
                      </div>
                    );
                  });
                })()}
              </div>
            </div>
          )}

          {histCounts.length > 0 && (
            <div className="bg-slate-950 p-3 rounded-lg border border-slate-800" aria-label="Value histogram">
              <div className="flex items-center justify-between mb-2">
                <span className="text-xs font-medium text-slate-300">Value Distribution Histogram</span>
                <span className="text-[10px] font-mono text-slate-500">
                  [{histEdges[0]?.toFixed(3)} .. {histEdges[histEdges.length - 1]?.toFixed(3)}]
                </span>
              </div>
              <div className="flex items-end gap-1 h-16 pt-1 px-1 border-b border-slate-800">
                {(() => {
                  const maxCount = Math.max(...histCounts, 1);
                  return histCounts.map((count, idx) => {
                    const heightPct = count === 0 ? 4 : Math.max(8, (count / maxCount) * 100);
                    return (
                      <div
                        key={idx}
                        title={`Bin ${idx + 1}: ${count} elements`}
                        style={{ height: `${heightPct}%` }}
                        className="flex-1 bg-emerald-600/80 hover:bg-emerald-400 rounded-t transition-all"
                      />
                    );
                  });
                })()}
              </div>
            </div>
          )}

          {(rowNorms.length > 0 || colNorms.length > 0) && (
            <div className="bg-slate-950 p-3 rounded-lg border border-slate-800 space-y-2" aria-label="Norm heatmaps">
              <span className="text-xs font-medium text-slate-300 block">Row & Column L2 Norm Heatmaps</span>
              <div className="space-y-1.5">
                <div className="flex items-center gap-2 text-[10px] font-mono text-slate-400">
                  <span className="w-12">Rows</span>
                  <div className="flex-1 flex gap-0.5 h-3">
                    {(() => {
                      const maxRow = Math.max(...rowNorms, 1e-6);
                      return rowNorms.map((v, i) => (
                        <div
                          key={i}
                          title={`Row bucket ${i}: L2=${v.toFixed(4)}`}
                          style={{ opacity: Math.max(0.15, v / maxRow) }}
                          className="flex-1 bg-indigo-500 rounded-xs"
                        />
                      ));
                    })()}
                  </div>
                </div>
                <div className="flex items-center gap-2 text-[10px] font-mono text-slate-400">
                  <span className="w-12">Cols</span>
                  <div className="flex-1 flex gap-0.5 h-3">
                    {(() => {
                      const maxCol = Math.max(...colNorms, 1e-6);
                      return colNorms.map((v, i) => (
                        <div
                          key={i}
                          title={`Col bucket ${i}: L2=${v.toFixed(4)}`}
                          style={{ opacity: Math.max(0.15, v / maxCol) }}
                          className="flex-1 bg-cyan-500 rounded-xs"
                        />
                      ));
                    })()}
                  </div>
                </div>
              </div>
            </div>
          )}

          <div className="bg-slate-950 p-3 rounded-lg border border-slate-800 space-y-1.5" aria-label="Patched cells overlay">
            <div className="flex items-center justify-between">
              <span className="text-xs font-medium text-slate-300 flex items-center gap-1.5">
                <Grid className="w-3.5 h-3.5 text-amber-400" />
                Patched Cells Overlay
              </span>
              <span className="text-[10px] font-mono text-amber-300">
                {patchedElements} active patched elements
              </span>
            </div>
            {patchedCoords.length > 0 ? (
              <div className="flex flex-wrap gap-1 pt-1">
                {patchedCoords.slice(0, 16).map((coord, idx) => (
                  <span
                    key={idx}
                    className="px-1.5 py-0.5 text-[10px] font-mono rounded bg-amber-950/70 border border-amber-700/80 text-amber-200"
                  >
                    [{coord.join(", ")}]
                  </span>
                ))}
                {patchedCoords.length > 16 && (
                  <span className="text-[10px] font-mono text-slate-400">
                    +{patchedCoords.length - 16} more
                  </span>
                )}
              </div>
            ) : (
              <p className="text-[11px] text-slate-500">No active sparse patches on this tensor.</p>
            )}
          </div>

          <div className="bg-slate-950 p-3 rounded-lg border border-slate-800">
            <div className="flex items-center justify-between mb-1">
              <span className="text-xs font-medium text-slate-300">Compact LLM Representation</span>
              <span className="text-[10px] font-mono text-emerald-400 flex items-center gap-1">
                <CheckCircle2 className="w-3 h-3" /> Token-Bounded
              </span>
            </div>
            <pre className="bg-slate-900/90 p-2 rounded text-[11px] font-mono text-indigo-300 overflow-x-auto whitespace-pre-wrap border border-slate-800">
              {summary.compact_summary_tokens}
            </pre>
          </div>
        </div>
      ) : null}
    </div>
  );
};

import React, { useState } from "react";
import { apiClient, type PatchManifest, type PatchApplicationResult, type VerificationReport } from "../../api/client";
import { useMutation, useQueryClient } from "@tanstack/react-query";
import { Sliders, Zap, Undo2, CheckCircle2, ShieldCheck, AlertCircle } from "lucide-react";

interface PatchComposerProps {
  modelId: string;
  selectedTensor: string | null;
  onPatchApplied?: (patchId: string) => void;
}

function numericInput(raw: string, name: string, integer = false): number {
  const value = Number(raw);
  if (!raw.trim() || !Number.isFinite(value) || (integer && (!Number.isInteger(value) || value < 0))) {
    throw new Error(`${name} must be ${integer ? "a non-negative integer" : "a finite number"}`);
  }
  return value;
}

export const PatchComposer: React.FC<PatchComposerProps> = ({
  modelId,
  selectedTensor,
  onPatchApplied,
}) => {
  const [patchName, setPatchName] = useState("intervention_patch_1");
  const [transformType, setTransformType] = useState<"DIRECT_WSP" | "HYBRID_WSP" | "CONVENTIONAL">("DIRECT_WSP");
  const [operation, setOperation] = useState<"sparse_edit" | "low_rank_update" | "scalar_scale">("sparse_edit");
  const [coordRow, setCoordRow] = useState("0");
  const [coordCol, setCoordCol] = useState("1");
  const [editValue, setEditValue] = useState("0.25");
  const [scaleFactor, setScaleFactor] = useState("1.2");
  const [maxDeltaL2, setMaxDeltaL2] = useState("1.0");

  const [appliedPatch, setAppliedPatch] = useState<PatchApplicationResult | null>(null);
  const [rollbackReport, setRollbackReport] = useState<VerificationReport | null>(null);
  const [loading, setLoading] = useState(false);
  const [error, setError] = useState<string | null>(null);
  const queryClient = useQueryClient();
  const refresh = async () => { await Promise.all([
    queryClient.invalidateQueries({ queryKey: ["models"] }),
    queryClient.invalidateQueries({ queryKey: ["structure", modelId] }),
    queryClient.invalidateQueries({ queryKey: ["tensor", modelId] }),
  ]); };
  const apply = useMutation({ mutationFn: apiClient.applyPatch, onSuccess: refresh });
  const rollback = useMutation({ mutationFn: (patchId: string) => apiClient.rollbackPatch(modelId, patchId), onSuccess: refresh });

  const handleApply = async () => {
    if (!selectedTensor) {
      setError("Select target layer from parameter table");
      return;
    }
    setLoading(true);
    setError(null);
    setRollbackReport(null);

    try {
      const payload: PatchManifest = {
        model_id: modelId,
        patch_name: patchName,
        target_layer: selectedTensor,
        transform_type: transformType,
        operation,
        max_delta_l2: numericInput(maxDeltaL2, "L2 budget"),
      };

      if (operation === "sparse_edit") {
        payload.indices = [[numericInput(coordRow, "Row", true), numericInput(coordCol, "Column", true)]];
        payload.values = [numericInput(editValue, "Delta")];
      } else if (operation === "scalar_scale") {
        payload.scale_factor = numericInput(scaleFactor, "Scale");
      }

      const result = await apply.mutateAsync(payload);
      setAppliedPatch(result);
      if (onPatchApplied) onPatchApplied(result.patch_id);
    } catch (err: unknown) {
      setError(err instanceof Error ? err.message : "Patch application failed");
    } finally {
      setLoading(false);
    }
  };

  const handleRollback = async () => {
    if (!appliedPatch) return;
    setLoading(true);
    setError(null);
    try {
      const report = await rollback.mutateAsync(appliedPatch.patch_id);
      setRollbackReport(report);
      setAppliedPatch(null);
    } catch (err: unknown) {
      setError(err instanceof Error ? err.message : "Rollback verification failed");
    } finally {
      setLoading(false);
    }
  };

  return (
    <div className="bg-slate-900 border border-slate-800 rounded-xl p-4 flex flex-col h-full overflow-y-auto custom-scrollbar">
      <p role="note" className="text-xs text-amber-200 mb-3">Edits change the selected model’s actual parameters. Baseline restoration verifies the live parameter but resets earlier edits on that parameter. Stacked undo and persistence ship in 2.1–2.2. Low-rank factors can be supplied through the API; their workbench editor is planned in 2.3.</p>
      <div className="flex items-center justify-between pb-3 border-b border-slate-800 mb-3">
        <div className="flex items-center gap-2">
          <Sliders className="w-5 h-5 text-indigo-400" />
          <h3 className="font-semibold text-slate-100 text-sm tracking-wide">
            Declarative Weight Transformation Composer
          </h3>
        </div>
        <span className="text-xs font-mono text-slate-400 bg-slate-950 px-2 py-0.5 rounded border border-slate-800">
          Parameter: {selectedTensor || "None"}
        </span>
      </div>

      <div className="grid grid-cols-1 md:grid-cols-3 gap-3 mb-3">
        <div>
          <label className="text-[10px] text-slate-400 block mb-1 uppercase tracking-wider">Patch Name</label>
          <input
            type="text"
            value={patchName}
            onChange={(e) => setPatchName(e.target.value)}
            className="w-full bg-slate-950 border border-slate-800 rounded-lg px-2.5 py-1.5 text-xs text-slate-200 font-mono focus:outline-none focus:border-indigo-500"
          />
        </div>
        <div>
          <label className="text-[10px] text-slate-400 block mb-1 uppercase tracking-wider">Category</label>
          <select
            value={transformType}
            onChange={(e) => setTransformType(e.target.value as PatchManifest["transform_type"])}
            className="w-full bg-slate-950 border border-slate-800 rounded-lg px-2.5 py-1.5 text-xs text-slate-200 font-mono focus:outline-none focus:border-indigo-500"
          >
            <option value="DIRECT_WSP">Direct WSP</option>
            <option value="HYBRID_WSP">Hybrid WSP</option>
            <option value="CONVENTIONAL">Conventional</option>
          </select>
        </div>
        <div>
          <label className="text-[10px] text-slate-400 block mb-1 uppercase tracking-wider">Operation</label>
          <select
            value={operation}
            onChange={(e) => setOperation(e.target.value as PatchManifest["operation"])}
            className="w-full bg-slate-950 border border-slate-800 rounded-lg px-2.5 py-1.5 text-xs text-slate-200 font-mono focus:outline-none focus:border-indigo-500"
          >
            <option value="sparse_edit">Sparse Coordinate Edit</option>
            <option value="scalar_scale">Scalar Scale</option>
          </select>
        </div>
      </div>

      {operation === "sparse_edit" && (
        <div className="grid grid-cols-3 gap-3 p-3 bg-slate-950 rounded-lg border border-slate-800 mb-3">
          <div>
            <label className="text-[10px] text-slate-400 block mb-1">Row Index</label>
            <input
              type="number"
              value={coordRow}
              onChange={(e) => setCoordRow(e.target.value)}
              className="w-full bg-slate-900 border border-slate-800 rounded px-2 py-1 text-xs text-slate-200 font-mono"
            />
          </div>
          <div>
            <label className="text-[10px] text-slate-400 block mb-1">Col Index</label>
            <input
              type="number"
              value={coordCol}
              onChange={(e) => setCoordCol(e.target.value)}
              className="w-full bg-slate-900 border border-slate-800 rounded px-2 py-1 text-xs text-slate-200 font-mono"
            />
          </div>
          <div>
            <label className="text-[10px] text-slate-400 block mb-1">Delta Value</label>
            <input
              type="number"
              step="0.01"
              value={editValue}
              onChange={(e) => setEditValue(e.target.value)}
              className="w-full bg-slate-900 border border-slate-800 rounded px-2 py-1 text-xs text-slate-200 font-mono"
            />
          </div>
        </div>
      )}

      {operation === "scalar_scale" && (
        <div className="p-3 bg-slate-950 rounded-lg border border-slate-800 mb-3">
          <label className="text-[10px] text-slate-400 block mb-1">Scale Multiplier (alpha)</label>
          <input
            type="number"
            step="0.05"
            value={scaleFactor}
            onChange={(e) => setScaleFactor(e.target.value)}
            className="w-full bg-slate-900 border border-slate-800 rounded px-2 py-1 text-xs text-slate-200 font-mono max-w-xs"
          />
        </div>
      )}

      <div className="flex items-center justify-between mb-4">
        <div className="flex items-center gap-2">
          <span className="text-xs text-slate-400">Max L2 Budget:</span>
          <input
            type="number"
            value={maxDeltaL2}
            onChange={(e) => setMaxDeltaL2(e.target.value)}
            className="w-20 bg-slate-950 border border-slate-800 rounded px-2 py-1 text-xs text-slate-200 font-mono"
          />
        </div>
        <div className="flex items-center gap-2">
          {appliedPatch && (
            <button
              onClick={handleRollback}
              disabled={loading}
              className="px-3 py-1.5 bg-amber-950/60 border border-amber-800 hover:bg-amber-900/60 text-amber-200 rounded-lg text-xs font-medium flex items-center gap-1.5 transition-colors"
            >
              <Undo2 className="w-3.5 h-3.5" /> Rollback to Baseline
            </button>
          )}
          <button
            onClick={handleApply}
            disabled={loading || !selectedTensor}
            className="px-4 py-1.5 bg-indigo-600 hover:bg-indigo-500 disabled:opacity-50 text-white rounded-lg text-xs font-medium flex items-center gap-1.5 transition-colors shadow-sm shadow-indigo-900/50"
          >
            {loading ? <Zap className="w-3.5 h-3.5 animate-spin" /> : <Sliders className="w-3.5 h-3.5" />}
            Apply In-Memory Patch
          </button>
        </div>
      </div>

      {error && (
        <div className="p-3 bg-rose-950/40 border border-rose-800 rounded-lg text-rose-300 text-xs flex items-center gap-2 mb-3">
          <AlertCircle className="w-4 h-4 text-rose-400 shrink-0" />
          <span>{error}</span>
        </div>
      )}

      {appliedPatch && (
        <div className="p-3 bg-slate-950 rounded-lg border border-indigo-900/60 space-y-2 mb-3">
          <div className="flex items-center justify-between">
            <span className="text-xs font-semibold text-indigo-300 flex items-center gap-1.5">
              <CheckCircle2 className="w-4 h-4 text-emerald-400" /> Patch Applied Successfully
            </span>
            <span className="text-[10px] font-mono bg-indigo-950 text-indigo-200 px-2 py-0.5 rounded border border-indigo-800">
              {appliedPatch.category}
            </span>
          </div>
          <div className="grid grid-cols-2 gap-2 text-[11px] font-mono">
            <div>
              <span className="text-slate-500 block">Baseline SHA-256:</span>
              <span className="text-slate-300 truncate block">{appliedPatch.baseline_hash}</span>
            </div>
            <div>
              <span className="text-slate-500 block">Patched SHA-256:</span>
              <span className="text-indigo-400 truncate block">{appliedPatch.patched_hash}</span>
            </div>
          </div>
          <div className="text-[11px] font-mono text-slate-400">
            Constructed delta L2 norm: <span className="text-slate-200">{appliedPatch.delta_norm.toFixed(4)}</span> (Within Budget: {appliedPatch.budget_cleared ? "YES" : "NO"})
          </div>
        </div>
      )}

      {rollbackReport && (
        <div className="p-3 bg-emerald-950/40 border border-emerald-800 rounded-lg text-xs font-mono text-emerald-300 flex items-center gap-2">
          <ShieldCheck className="w-4 h-4 text-emerald-400 shrink-0" />
          <span>Checkpoint baseline restored and live parameter verified. Stacked undo is not implemented.</span>
        </div>
      )}
      {appliedPatch?.state_id && <details className="text-xs font-mono break-all"><summary>Edited model identity</summary><p>State ID: {appliedPatch.state_id}</p><p>Content digest: {appliedPatch.content_digest}</p></details>}
    </div>
  );
};

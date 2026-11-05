import { useState } from "react";
import { useMutation, useQueryClient } from "@tanstack/react-query";
import { apiClient, type FactorArtifact, type PatchApplicationResult, type PatchManifest } from "../../api/client";
import { PatchStack } from "./PatchStack";
import { CheckpointSave } from "./CheckpointSave";

interface Props {
  modelId: string;
  selectedTensor: string | null;
  onPatchApplied?: (patchId: string) => void;
}

function number(raw: string, label: string, integer = false) {
  const value = Number(raw);
  if (!raw.trim() || !Number.isFinite(value) || value < 0 || (integer && !Number.isInteger(value))) {
    throw new Error(`${label} must be a finite non-negative ${integer ? "integer" : "number"}`);
  }
  return value;
}

const field = "block w-full bg-slate-950 border border-slate-700 rounded p-2 mt-1 text-xs font-mono";

export function PatchComposer({ modelId, selectedTensor, onPatchApplied }: Props) {
  const query = useQueryClient();
  const [patchName, setPatchName] = useState("intervention_patch_1");
  const [operation, setOperation] = useState<PatchManifest["operation"]>("sparse_edit");
  const [coordinates, setCoordinates] = useState("[[0,1]]");
  const [values, setValues] = useState("[0.25]");
  const [axisIndices, setAxisIndices] = useState("[0]");
  const [scale, setScale] = useState("1.2");
  const [l2, setL2] = useState("1.0");
  const [linf, setLinf] = useState("");
  const [touched, setTouched] = useState("");
  const [relative, setRelative] = useState("");
  const [file, setFile] = useState<File | null>(null);
  const [factor, setFactor] = useState<FactorArtifact | null>(null);
  const [result, setResult] = useState<PatchApplicationResult | null>(null);
  const [error, setError] = useState<string | null>(null);
  const refresh = async () => { await Promise.all(["models", "patches", "patch-journals", "structure", "tensor"].map((key) => query.invalidateQueries({ queryKey: key === "models" || key === "patch-journals" ? [key] : [key, modelId] }))); };
  const apply = useMutation({ mutationFn: apiClient.applyPatch, onSuccess: (data) => data.committed ? refresh() : undefined });
  const upload = useMutation({ mutationFn: async () => {
    if (!file || !selectedTensor) throw new Error("Choose a safetensors factor file and a target parameter");
    return apiClient.uploadFactors(modelId, selectedTensor, file);
  }, onSuccess: setFactor });

  const submit = async (dryRun: boolean) => {
    if (!selectedTensor) return;
    setError(null);
    setResult(null);
    try {
      const body: PatchManifest = { model_id: modelId, target_layer: selectedTensor, patch_name: patchName, operation, dry_run: dryRun };
      if (l2.trim()) body.max_delta_l2 = number(l2, "L2 budget");
      if (linf.trim()) body.max_delta_linf = number(linf, "L-infinity budget");
      if (touched.trim()) body.max_touched_elements = number(touched, "Touched-element budget", true);
      if (relative.trim()) body.max_relative_norm = number(relative, "Relative-norm budget");
      if (operation === "sparse_edit") { body.indices = JSON.parse(coordinates); body.values = JSON.parse(values); }
      else if (operation === "row_edit" || operation === "column_edit") { body.axis_indices = JSON.parse(axisIndices); body.values = JSON.parse(values); }
      else if (operation === "scalar_scale") {
        const value = Number(scale);
        if (!scale.trim() || !Number.isFinite(value)) throw new Error("Scale must be finite");
        body.scale_factor = value;
      } else {
        if (!factor) throw new Error("Upload and validate U/V factors first");
        body.factor_id = factor.factor_id;
      }
      const data = await apply.mutateAsync(body);
      setResult(data);
      if (data.committed && data.patch_id) onPatchApplied?.(data.patch_id);
    } catch (cause) { setError(cause instanceof Error ? cause.message : "Edit failed"); }
  };

  return <div className="bg-slate-900 border border-slate-800 rounded-xl p-4 h-full overflow-y-auto custom-scrollbar space-y-4">
    <p role="note" className="text-xs text-amber-200">Edits change the selected model's actual weights. Preview measures the final cast values without committing. Inference-model journals save automatically; individual revert preserves disjoint edits.</p>
    <PatchStack modelId={modelId} />
    <CheckpointSave modelId={modelId} />
    <section aria-label="Weight edit composer" className="space-y-4 text-xs">
      <h3 className="font-semibold text-sm">Declarative Weight Transformation Composer</h3>
      <p className="font-mono break-all">Parameter: {selectedTensor || "Select a parameter in Model Explorer"}</p>
      <div className="grid md:grid-cols-2 gap-3">
        <label>Patch name<input aria-label="Patch name" className={field} value={patchName} onChange={(event) => setPatchName(event.target.value)} /></label>
        <label>Operation<select aria-label="Edit operation" className={field} value={operation} onChange={(event) => { setOperation(event.target.value as PatchManifest["operation"]); setResult(null); }}>
          <option value="sparse_edit">N-D sparse coordinates</option><option value="row_edit">Rows</option><option value="column_edit">Columns</option><option value="scalar_scale">Scalar scale</option><option value="low_rank_update">Low-rank U/V factors</option>
        </select></label>
      </div>
      {operation === "sparse_edit" && <label className="block">Coordinates (JSON, one N-D coordinate per delta)<textarea aria-label="Sparse coordinates" className={field} value={coordinates} onChange={(event) => setCoordinates(event.target.value)} /></label>}
      {(operation === "row_edit" || operation === "column_edit") && <label className="block">Axis indices (JSON, unique rows or columns)<input aria-label="Row or column indices" className={field} value={axisIndices} onChange={(event) => setAxisIndices(event.target.value)} /></label>}
      {(operation === "sparse_edit" || operation === "row_edit" || operation === "column_edit") && <label className="block">Delta values (JSON; row/column edits accept one broadcast value or concatenated vectors)<textarea aria-label="Delta values" className={field} value={values} onChange={(event) => setValues(event.target.value)} /></label>}
      {operation === "scalar_scale" && <label className="block">Scale factor<input aria-label="Scale factor" className={field} value={scale} onChange={(event) => setScale(event.target.value)} /></label>}
      {operation === "low_rank_update" && <div className="border border-slate-700 rounded p-3 space-y-2">
        <p>Upload one safetensors file containing matrices U (rows × rank) and V (rank × columns). Their product must match the selected matrix. fp32/fp16/bf16 factors are supported; the server validates the upload before loading tensors.</p>
        <input aria-label="Safetensors factor file" type="file" accept=".safetensors" onChange={(event) => { setFile(event.target.files?.[0] ?? null); setFactor(null); }} />
        <button disabled={!file || !modelId || !selectedTensor || upload.isPending} onClick={() => upload.mutate()} className="rounded bg-indigo-700 px-3 py-2 disabled:opacity-50">Upload and validate factors</button>
        {upload.error && <p role="alert" className="text-rose-300">{upload.error.message}</p>}
        {factor && <p className="font-mono break-all">Validated factors: {factor.factor_id} · U [{factor.u_shape.join(", ")}] · V [{factor.v_shape.join(", ")}]</p>}
      </div>}
      <fieldset className="border border-slate-700 rounded p-3"><legend>Budgets on realised values (blank means no limit)</legend>
        <div className="grid grid-cols-2 md:grid-cols-4 gap-3">
          <label>L2<input aria-label="Maximum L2" className={field} value={l2} onChange={(event) => setL2(event.target.value)} /></label>
          <label>L-infinity<input aria-label="Maximum L-infinity" className={field} value={linf} onChange={(event) => setLinf(event.target.value)} /></label>
          <label>Addressed elements<input aria-label="Maximum touched elements" className={field} value={touched} onChange={(event) => setTouched(event.target.value)} /></label>
          <label>Relative L2 (0.1 = 10%)<input aria-label="Maximum relative norm" className={field} value={relative} onChange={(event) => setRelative(event.target.value)} /></label>
        </div>
      </fieldset>
      <div className="flex gap-3"><button className="border border-indigo-500 rounded px-3 py-2 disabled:opacity-50" disabled={!selectedTensor || apply.isPending} onClick={() => submit(true)}>Preview edit</button><button className="bg-indigo-600 rounded px-3 py-2 disabled:opacity-50" disabled={!selectedTensor || apply.isPending} onClick={() => submit(false)}>Apply In-Memory Patch</button></div>
      {error && <p role="alert" className="text-rose-300">{error}</p>}
      {result && <section aria-label="Edit measurements" className="bg-slate-950 border border-slate-700 rounded p-3 space-y-2">
        <h4 className={result.budget_cleared ? "text-emerald-300" : "text-amber-300"}>{result.committed ? "Patch Applied Successfully" : "Dry-run complete"} · {result.category}</h4>
        <p>{result.committed ? "Live weights updated and verified." : "No patch or journal was written. Apply recalculates against current weights."}</p>
        <dl className="grid grid-cols-2 md:grid-cols-4 gap-2 font-mono">
          <div><dt>Realised L2</dt><dd>{result.delta_norm.toPrecision(6)}</dd></div><div><dt>Realised L-infinity</dt><dd>{result.delta_linf.toPrecision(6)}</dd></div>
          <div><dt>Intended L2</dt><dd>{result.intended_delta_norm.toPrecision(6)}</dd></div><div><dt>Relative L2</dt><dd>{result.relative_norm?.toPrecision(6) ?? "Undefined: zero baseline"}</dd></div>
          <div><dt>Cast rounding L2</dt><dd>{result.rounding_l2.toPrecision(6)}</dd></div><div><dt>Cast rounding L-infinity</dt><dd>{result.rounding_linf.toPrecision(6)}</dd></div>
          <div><dt>Addressed elements</dt><dd>{result.touched_elements}</dd></div><div><dt>Changed elements</dt><dd>{result.changed_elements}</dd></div>
        </dl>
        {l2.trim() && Number(l2) > 0 && (
          <div aria-label="L2 budget meter" className="space-y-1">
            <div className="flex justify-between text-[10px] font-mono text-slate-400">
              <span>L2 budget meter</span>
              <span>{((result.delta_norm / Number(l2)) * 100).toFixed(1)}% of {l2}</span>
            </div>
            <div className="h-2 w-full bg-slate-900 rounded overflow-hidden border border-slate-800">
              <div
                style={{ width: `${Math.min(100, (result.delta_norm / Number(l2)) * 100)}%` }}
                className={`h-full ${result.delta_norm <= Number(l2) ? "bg-emerald-500" : "bg-rose-500"}`}
              />
            </div>
          </div>
        )}
        <p className={result.budget_cleared ? "text-emerald-300" : "text-amber-300"}>{result.budget_cleared ? "All configured budgets passed." : `Budget violations: ${result.budget_violations.join(", ")}`}</p>
        <details className="font-mono break-all"><summary>{result.committed ? "Edited model identity" : "Preview model identity"}</summary><p>State ID: {result.state_id}</p><p>Content digest: {result.content_digest}</p><p>Candidate model digest: {result.candidate_content_digest}</p><p>Pre-edit parameter SHA-256: {result.pre_patch_hash}</p><p>Candidate parameter SHA-256: {result.patched_hash}</p></details>
      </section>}
    </section>
  </div>;
}

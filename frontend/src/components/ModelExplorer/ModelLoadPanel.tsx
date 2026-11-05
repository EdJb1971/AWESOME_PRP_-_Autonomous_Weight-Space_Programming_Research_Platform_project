import { useState } from "react";
import { useMutation, useQuery, useQueryClient } from "@tanstack/react-query";
import { apiClient, type LoadModelRequest, type ModelInfo } from "../../api/client";

export function ModelLoadPanel({ selectedId, onSelect, onUnload }: { selectedId: string; onSelect: (model: ModelInfo) => void; onUnload: (id: string) => void }) {
  const client = useQueryClient();
  const [source, setSource] = useState("");
  const [sourceKind, setSourceKind] = useState<"local" | "hub">("local");
  const [allowPickle, setAllowPickle] = useState(false);
  const models = useQuery({ queryKey: ["models"], queryFn: apiClient.listModels });
  const load = useMutation({
    mutationFn: (body: LoadModelRequest) => apiClient.loadModel(body),
    onSuccess: (model) => { onSelect(model); return client.invalidateQueries({ queryKey: ["models"] }); },
  });
  const unload = useMutation({
    mutationFn: apiClient.unloadModel,
    onSuccess: (result) => { onUnload(result.model_id); return client.invalidateQueries({ queryKey: ["models"] }); },
  });
  return <section aria-label="Model runtime" className="rounded-lg border border-slate-800 bg-slate-900 p-4 space-y-3">
    <h2 className="font-semibold">Load a real model</h2>
    <p className="text-xs text-slate-400">GPT-2, Llama and Qwen2 with a local tokenizer. Safetensors by default. Model-shipped code is never enabled.</p>
    <form className="flex flex-wrap gap-2 items-center" onSubmit={(event) => {
      event.preventDefault();
      const value = source.trim();
      if (value) load.mutate({ ...(sourceKind === "local" ? { checkpoint_path: value } : { hf_id: value }), allow_pickle: allowPickle, dtype: "float32", quantization: "none", revision: "main" });
    }}>
      <label className="text-xs">Source <select aria-label="Model source" value={sourceKind} onChange={(event) => setSourceKind(event.target.value as "local" | "hub")} className="bg-slate-950 p-2 rounded">
        <option value="local">Local directory</option><option value="hub">Download from Hugging Face</option>
      </select></label>
      <input aria-label="Checkpoint path or Hub ID" value={source} onChange={(event) => setSource(event.target.value)} placeholder={sourceKind === "local" ? "Directory under configured model roots" : "organization/model-name"} className="bg-slate-950 border border-slate-700 rounded p-2 text-xs flex-1 min-w-64" required />
      <button disabled={!source.trim() || load.isPending} className="bg-indigo-600 rounded px-3 py-2 text-xs disabled:opacity-50">{load.isPending ? "Loading model…" : "Load model"}</button>
      {sourceKind === "local" && <label className="text-xs text-amber-200"><input type="checkbox" checked={allowPickle} onChange={(event) => setAllowPickle(event.target.checked)} /> Allow weights-only pickle</label>}
    </form>
    {sourceKind === "hub" && <p className="text-xs text-amber-200">This explicitly downloads public model files into your WeightForge data directory. It can use substantial disk space and memory.</p>}
    {(load.error || unload.error || models.error) && <p role="alert" className="text-sm text-rose-300">{(load.error || unload.error || models.error)?.message}</p>}
    {models.data?.length === 0 && <p className="text-xs text-slate-400">No real models loaded.</p>}
    <div className="space-y-2">{models.data?.map((model) => <article key={model.model_id} className="border border-slate-700 rounded p-3 text-xs space-y-1">
      <div className="flex justify-between gap-3"><strong>{model.model_type} · {model.num_parameters.toLocaleString()} parameters · {model.device} · {model.dtype}</strong>
        <button disabled={unload.isPending} onClick={() => unload.mutate(model.model_id)} className="text-rose-300 disabled:opacity-50" aria-label={`Unload ${model.model_type}`}>Unload</button></div>
      <p className="break-all text-slate-400">{model.checkpoint_path}</p>
      {model.integrity_error && <p role="alert" className="text-rose-300">{model.integrity_error} Select Weight Transforms for baseline recovery.</p>}
      <details><summary className="cursor-pointer">{model.integrity === "corrupted" ? "Corrupted model identity" : "Verified load identity and hook points"}</summary>
        <dl className="font-mono break-all space-y-1 py-2"><dt>Model ID</dt><dd>{model.model_id}</dd><dt>Base fingerprint / content digest</dt><dd>{model.content_digest}</dd><dt>Logical state ID</dt><dd>{model.state_id}</dd></dl>
        <p>{Object.keys(model.hook_points).length} canonical hook points validated against the loaded module.</p>
      </details>
      <button className="rounded bg-indigo-700 px-3 py-1 disabled:opacity-50" disabled={selectedId === model.model_id} onClick={() => onSelect(model)}>{selectedId === model.model_id ? "Selected for inspection and edits" : "Select for inspection and edits"}</button>
      <p className="text-amber-200">Edits change this live model. Manage individual edits, verification and baseline recovery in Weight Transforms. Select an inference module to trace its canonical hook.</p>
    </article>)}</div>
  </section>;
}

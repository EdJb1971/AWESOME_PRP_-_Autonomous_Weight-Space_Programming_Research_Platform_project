import { useState } from "react";
import { useMutation } from "@tanstack/react-query";
import { apiClient, type ModelStructure, type RealTraceRequest } from "../../api/client";
import { RealTraceView } from "./RealTraceView";
import { InterventionControls } from "./InterventionControls";

export function ModuleTree({ modelId, structure, selectedModule, onSelectModule }: {
  modelId: string; structure?: ModelStructure; selectedModule: string | null; onSelectModule: (path: string) => void;
}) {
  const [prompt, setPrompt] = useState("clean corrupt");
  const [point, setPoint] = useState("");
  const [lens, setLens] = useState(true);
  const [save, setSave] = useState(false);
  const trace = useMutation({ mutationFn: (body: RealTraceRequest) => apiClient.traceTokens(modelId, body) });
  const selected = structure?.modules.find((module) => module.path === selectedModule);
  const hook = selected?.hook_points.includes(point) ? point : selected?.hook_points[0] ?? "";
  return <section aria-label="Module tree" className="bg-slate-900 border border-slate-800 rounded-xl p-4 flex flex-col min-h-0 gap-3 overflow-auto">
    <h3 className="font-semibold text-sm">Inference Modules</h3>
    <p className="text-xs text-slate-400">Modules execute operations. Parameters are the separately listed weight tensors.</p>
    {!structure && <p className="text-xs text-slate-400">Load and select a real model.</p>}
    <div className="max-h-64 overflow-auto space-y-1">{structure?.modules.map((module) => <button key={module.path} aria-pressed={selectedModule === module.path} onClick={() => { onSelectModule(module.path); trace.reset(); }}
      className={`block w-full text-left text-xs font-mono p-1 rounded ${selectedModule === module.path ? "bg-indigo-800" : "hover:bg-slate-800"}`} style={{ paddingLeft: `${8 + (module.path ? module.path.split(".").length : 0) * 8}px` }}>
      {module.path || "(root)"} <span className="text-slate-400">{module.class_name}</span>
    </button>)}</div>
    {selected && <div className="space-y-2 border-t border-slate-700 pt-2">
      <p className="text-xs break-all">Selected module: {selected.path || "(root)"}</p>
      {selected.hook_points.length ? <>
        <label className="text-xs block">Canonical hook point<select aria-label="Canonical hook point" className="w-full p-2 bg-slate-950 text-xs" value={hook} onChange={(event) => { setPoint(event.target.value); trace.reset(); }}>{selected.hook_points.map((name) => <option key={name}>{name}</option>)}</select></label>
        <label className="text-xs block">Trace prompt<textarea aria-label="Trace prompt" maxLength={4096} className="w-full p-2 bg-slate-950" value={prompt} onChange={(event) => setPrompt(event.target.value)} /></label>
        <p className="text-xs text-slate-400">One prompt per line; up to 4 prompts and 128 tokens per prompt.</p>
        <label className="block text-xs"><input type="checkbox" checked={lens} onChange={(event) => setLens(event.target.checked)} /> Include logit lens</label>
        <label className="block text-xs"><input type="checkbox" checked={save} onChange={(event) => setSave(event.target.checked)} /> Save full activations locally</label>
        <button disabled={!prompt.trim() || trace.isPending} onClick={() => trace.mutate({ prompts: prompt.split("\n").filter((text) => text.trim()), hook_points: [hook], include_logit_lens: lens, cache_activations: save, top_k: 5 })} className="bg-indigo-600 rounded px-3 py-2 text-xs disabled:opacity-50">{trace.isPending ? "Tracing…" : "Trace selected module"}</button>
      </> : <p className="text-xs text-slate-400">Select a module with a canonical hook to trace it.</p>}
    </div>}
    {trace.error && <p role="alert" className="text-xs text-rose-300">{trace.error.message}</p>}
    {trace.data && <RealTraceView key={trace.data.trace_id} result={trace.data} />}
    {hook && <details><summary className="cursor-pointer text-xs font-semibold">Activation interventions</summary><InterventionControls key={hook} modelId={modelId} hookPoint={hook} prompt={prompt.split("\n")[0] ?? ""} /></details>}
  </section>;
}

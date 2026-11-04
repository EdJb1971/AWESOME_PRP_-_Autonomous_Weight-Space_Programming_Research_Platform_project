import { useState } from "react";
import { useMutation } from "@tanstack/react-query";
import { apiClient, type ModelStructure, type ModuleTraceRequest } from "../../api/client";

export function ModuleTree({ modelId, structure, selectedModule, onSelectModule }: {
  modelId: string; structure?: ModelStructure; selectedModule: string | null; onSelectModule: (path: string) => void;
}) {
  const [prompt, setPrompt] = useState("clean corrupt");
  const [point, setPoint] = useState("");
  const trace = useMutation({ mutationFn: (body: ModuleTraceRequest) => apiClient.traceModule(modelId, body) });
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
        <button disabled={!prompt.trim() || trace.isPending} onClick={() => trace.mutate({ prompt, hook_point: hook })} className="bg-indigo-600 rounded px-3 py-2 text-xs disabled:opacity-50">{trace.isPending ? "Tracing…" : "Trace selected module"}</button>
      </> : <p className="text-xs text-slate-400">Select a module with a canonical hook to trace it.</p>}
    </div>}
    {trace.error && <p role="alert" className="text-xs text-rose-300">{trace.error.message}</p>}
    {trace.data && <div data-testid="module-trace" className="text-xs space-y-1 break-all">
      <strong>Measured real-model activation</strong><p>{trace.data.hook_point} ({trace.data.hook_kind}) · [{trace.data.shape.join(", ")}]</p>
      <p>Recorded prompt: {trace.variables?.prompt}</p>
      <p>Tokens: {trace.data.tokens.join(" · ")}</p><p>L2 norm: {trace.data.l2_norm.toPrecision(6)}</p>
      <details><summary>Trace identity</summary><p>State ID: {trace.data.state_id}</p><p>Content digest: {trace.data.content_digest}</p></details>
      <p className="text-slate-400">Aggregate for one canonical hook. Per-token views and the logit lens follow in Slice 1.4.</p>
    </div>}
  </section>;
}

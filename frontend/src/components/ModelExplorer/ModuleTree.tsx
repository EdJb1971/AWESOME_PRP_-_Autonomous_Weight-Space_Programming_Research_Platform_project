import { useMemo, useState } from "react";
import { useMutation } from "@tanstack/react-query";
import { apiClient, type ModelStructure, type RealTraceRequest } from "../../api/client";
import { RealTraceView } from "./RealTraceView";
import { InterventionControls } from "./InterventionControls";

const ROW_HEIGHT = 28;
const VIEWPORT_HEIGHT = 224;

export function ModuleTree({ modelId, structure, selectedModule, onSelectModule }: {
  modelId: string; structure?: ModelStructure; selectedModule: string | null; onSelectModule: (path: string) => void;
}) {
  const [filter, setFilter] = useState("");
  const [hooksOnly, setHooksOnly] = useState(false);
  const [scrollTop, setScrollTop] = useState(0);
  const [prompt, setPrompt] = useState("clean corrupt");
  const [point, setPoint] = useState("");
  const [lens, setLens] = useState(true);
  const [save, setSave] = useState(false);
  const trace = useMutation({ mutationFn: (body: RealTraceRequest) => apiClient.traceTokens(modelId, body) });

  const filteredModules = useMemo(() => {
    const all = structure?.modules ?? [];
    return all.filter((m) => {
      if (hooksOnly && m.hook_points.length === 0) return false;
      if (!filter.trim()) return true;
      const q = filter.toLowerCase();
      return m.path.toLowerCase().includes(q) || m.class_name.toLowerCase().includes(q);
    });
  }, [structure, filter, hooksOnly]);

  const totalHeight = filteredModules.length * ROW_HEIGHT;
  const startIndex = Math.max(0, Math.floor(scrollTop / ROW_HEIGHT) - 4);
  const endIndex = Math.min(
    filteredModules.length,
    Math.ceil((scrollTop + VIEWPORT_HEIGHT) / ROW_HEIGHT) + 4,
  );
  const visibleModules = filteredModules.slice(startIndex, endIndex);

  const selected = structure?.modules.find((module) => module.path === selectedModule);
  const hook = selected?.hook_points.includes(point) ? point : selected?.hook_points[0] ?? "";
  return <section aria-label="Module tree" className="bg-slate-900 border border-slate-800 rounded-xl p-4 flex flex-col min-h-0 gap-3 overflow-auto">
    <div className="flex items-center justify-between">
      <h3 className="font-semibold text-sm">Inference Modules</h3>
      <span className="text-[10px] font-mono text-slate-400">{filteredModules.length} modules</span>
    </div>
    <p className="text-xs text-slate-400">Modules execute operations. Parameters are the separately listed weight tensors.</p>
    {structure && (
      <div className="flex flex-wrap gap-2 items-center text-xs">
        <input
          aria-label="Filter modules"
          value={filter}
          onChange={(e) => { setFilter(e.target.value); setScrollTop(0); }}
          placeholder="Filter module path or class..."
          className="bg-slate-950 border border-slate-800 rounded px-2.5 py-1 text-xs flex-1 min-w-36"
        />
        <label className="flex items-center gap-1 text-[11px] text-slate-300">
          <input type="checkbox" checked={hooksOnly} onChange={(e) => { setHooksOnly(e.target.checked); setScrollTop(0); }} />
          Hookable only
        </label>
      </div>
    )}
    {!structure && <p className="text-xs text-slate-400">Load and select a real model.</p>}
    <div
      className="h-56 overflow-y-auto relative custom-scrollbar border border-slate-800/60 rounded bg-slate-950/40"
      onScroll={(e) => setScrollTop(e.currentTarget.scrollTop)}
    >
      <div style={{ height: `${totalHeight}px`, position: "relative" }}>
        {visibleModules.map((module, idx) => {
          const index = startIndex + idx;
          return (
            <button
              key={module.path}
              aria-pressed={selectedModule === module.path}
              onClick={() => { onSelectModule(module.path); trace.reset(); }}
              className={`block w-full text-left text-xs font-mono px-2 py-1 rounded truncate ${
                selectedModule === module.path ? "bg-indigo-800 text-white" : "hover:bg-slate-800 text-slate-200"
              }`}
              style={{
                position: "absolute",
                top: `${index * ROW_HEIGHT}px`,
                height: `${ROW_HEIGHT}px`,
                paddingLeft: `${8 + (module.path ? module.path.split(".").length : 0) * 8}px`,
              }}
            >
              {module.path || "(root)"} <span className="text-slate-400">{module.class_name}</span>
            </button>
          );
        })}
      </div>
    </div>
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

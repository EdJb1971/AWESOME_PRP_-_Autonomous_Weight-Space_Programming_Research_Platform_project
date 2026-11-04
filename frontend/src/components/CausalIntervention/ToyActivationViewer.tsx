import { useState } from "react";
import { useMutation } from "@tanstack/react-query";
import { apiClient } from "../../api/client";

export function ActivationViewer() {
  const [enabled, setEnabled] = useState(false);
  const [prompt, setPrompt] = useState("A small toy demonstration");
  const [layer, setLayer] = useState("layers.0");
  const trace = useMutation({ mutationFn: () => apiClient.traceActivations("toy", prompt, [layer]) });
  const ablate = useMutation({ mutationFn: () => apiClient.causalIntervene({
    model_id: "toy", base_prompt: prompt, target_layer: layer, intervention_type: "ablate", steering_scale: 1,
  }) });
  const busy = trace.isPending || ablate.isPending;

  function clearResults() { trace.reset(); ablate.reset(); }

  return <section className="rounded-xl border border-slate-800 bg-slate-900 p-6 space-y-4 h-full overflow-auto">
    <h2 className="text-lg font-semibold">Activation toy demo</h2>
    <p className="text-sm text-amber-200">Real-model tracing is unavailable until Phase 1. This opt-in demo runs a seeded residual MLP with no attention or training, using whitespace/hash encoding. Block outputs are not residual-stream measurements.</p>
    {!enabled ? <button onClick={() => setEnabled(true)} className="rounded bg-indigo-600 px-4 py-2">Enable toy demo</button> : <>
      <span className="inline-block rounded border border-amber-700 px-2 py-1 text-xs text-amber-200">Toy demo · model_id=toy · seed=0</span>
      <label className="block text-sm">Toy prompt<input aria-label="Toy prompt" disabled={busy} value={prompt} maxLength={4096}
        onChange={(event) => { setPrompt(event.target.value); clearResults(); }} className="block w-full rounded bg-slate-950 p-2 mt-1" /></label>
      <label className="block text-sm">Toy block<select aria-label="Toy block" disabled={busy} value={layer}
        onChange={(event) => { setLayer(event.target.value); clearResults(); }} className="block rounded bg-slate-950 p-2 mt-1">
        {[0, 1, 2, 3].map((index) => <option key={index} value={`layers.${index}`}>layers.{index}</option>)}
      </select></label>
      <div className="flex gap-3">
        <button disabled={busy || !prompt.trim()} onClick={() => { clearResults(); trace.mutate(); }} className="rounded bg-indigo-600 px-4 py-2 disabled:opacity-50">Trace toy</button>
        <button disabled={busy || !prompt.trim()} onClick={() => { clearResults(); ablate.mutate(); }} className="rounded bg-indigo-600 px-4 py-2 disabled:opacity-50">Ablate toy</button>
      </div>
      {(trace.error || ablate.error) && <p role="alert" className="text-rose-400">{(trace.error || ablate.error)?.message}</p>}
      {trace.data && <div data-testid="toy-trace" className="rounded bg-slate-950 p-4">
        <h3 className="font-medium">Measured toy block output</h3>
        <p className="text-sm">Tokens: {trace.data.tokens.join(" · ")}</p>
        {Object.entries(trace.data.activations).map(([name, stats]) => <p key={name} className="text-sm font-mono">{name}: mean {stats.mean}, std {stats.std}, L2 norm {stats.l2_norm}</p>)}
      </div>}
      {ablate.data && <div data-testid="toy-ablation" className="rounded bg-slate-950 p-4">
        <h3 className="font-medium">Measured toy ablation</h3>
        <p className="text-sm">Last-token KL: {ablate.data.kl_divergence}; probability-vector L2 distance: {ablate.data.causal_effect_score}</p>
        <p className="text-xs text-slate-400">These values describe this toy network only.</p>
      </div>}
    </>}
  </section>;
}

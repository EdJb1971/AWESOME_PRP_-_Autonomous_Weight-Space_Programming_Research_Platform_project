import { useState } from "react";
import { useQuery } from "@tanstack/react-query";
import { apiClient, type RealTraceResult } from "../../api/client";

export function RealTraceView({ result }: { result: RealTraceResult }) {
  const [inputIndex, setInputIndex] = useState(0);
  const [position, setPosition] = useState<number | null>(null);
  const input = result.inputs[inputIndex]!;
  const tokenPosition = Math.min(position ?? input.token_ids.length - 1, input.token_ids.length - 1);
  const cache = useQuery({ queryKey: ["trace-cache", result.model_id, result.trace_id],
    queryFn: () => apiClient.cachedTrace(result.model_id, result.trace_id), enabled: false });
  return <div data-testid="module-trace" className="text-xs space-y-3 break-all">
    <strong>Measured real-model activation</strong>
    <p>Captured snapshot · {result.inputs.length} input(s). Padding is excluded from statistics.</p>
    {Object.entries(result.activations).map(([name, activation]) => {
      const normsForInput = activation.position_norms[inputIndex] ?? [];
      const maxNorm = Math.max(...normsForInput, 1e-6);
      return <div key={name} className="space-y-1.5">
        <p>{name} ({activation.hook_kind}) · [{activation.shape.join(", ")}] · {activation.dtype}</p>
        <p>L2 norm: {activation.l2_norm.toPrecision(6)}</p>
        {normsForInput.length > 0 && (
          <div aria-label={`Token heat strip ${name}`} className="flex flex-wrap gap-1 py-1">
            {normsForInput.map((norm, t) => {
              const intensity = Math.max(0.15, Math.min(1, norm / maxNorm));
              return (
                <button
                  key={t}
                  type="button"
                  onClick={() => setPosition(t)}
                  style={{ backgroundColor: `rgba(99, 102, 241, ${intensity * 0.65})` }}
                  className={`px-1.5 py-0.5 rounded font-mono text-[11px] border ${
                    tokenPosition === t ? "border-indigo-400 text-white" : "border-slate-700 text-slate-200"
                  }`}
                  title={`Pos ${t}: norm ${norm.toPrecision(4)}`}
                >
                  {result.inputs[inputIndex]?.tokens[t]} <span className="text-[9px] opacity-80">({norm.toFixed(2)})</span>
                </button>
              );
            })}
          </div>
        )}
        <table aria-label={`Token norms ${name}`} className="w-full text-left"><thead><tr><th>Input</th><th>Position / token</th><th>L2 norm</th></tr></thead><tbody>
          {activation.position_norms.flatMap((row, b) => row.map((norm, t) => <tr key={`${b}:${t}`}><td>{b + 1}</td><td>{t}: {JSON.stringify(result.inputs[b]?.tokens[t])}</td><td>{norm.toPrecision(5)}</td></tr>))}
        </tbody></table>
      </div>;
    })}
    {result.logit_lens.length > 0 && <section aria-label="Logit lens" className="space-y-2">
      <h4 className="font-semibold">Logit lens</h4><p className="text-slate-400">Each residual passes through the model’s final normalization and unembedding. Intermediate predictions are a diagnostic.</p>
      <div className="flex flex-wrap gap-3">
        <label>Input <select aria-label="Lens input" className="bg-slate-950 p-1 rounded" value={inputIndex} onChange={(event) => { setInputIndex(Number(event.target.value)); setPosition(null); }}>{result.inputs.map((_, index) => <option key={index} value={index}>{index + 1}</option>)}</select></label>
        <label>Position <select aria-label="Lens position" className="bg-slate-950 p-1 rounded max-w-full" value={tokenPosition} onChange={(event) => setPosition(Number(event.target.value))}>{input.tokens.map((token, index) => <option key={index} value={index}>{index}: {token}</option>)}</select></label>
      </div>
      <table aria-label="Layer predictions" className="w-full text-left"><thead><tr><th>Residual</th><th>Top tokens (logit)</th></tr></thead><tbody>{result.logit_lens.map((layer) => <tr key={layer.hook_point}><td>{layer.hook_point}</td><td>{layer.top_tokens[inputIndex]?.[tokenPosition]?.map((token) => <span key={token.token_id} className="inline-block mr-2">{JSON.stringify(token.token)}{token.token_truncated ? "…" : ""} ({token.logit.toFixed(3)})</span>)}</td></tr>)}</tbody></table>
      <details><summary className="cursor-pointer text-[11px] font-semibold text-indigo-300">Logit-lens layer × position heatmap grid</summary>
        <div className="overflow-x-auto pt-1">
          <table aria-label="Logit lens grid" className="w-full text-[10px] font-mono border-collapse">
            <thead>
              <tr>
                <th className="p-1 border border-slate-800">Layer \ Pos</th>
                {input.tokens.map((tok, posIdx) => (
                  <th key={posIdx} className="p-1 border border-slate-800">{posIdx}: {tok}</th>
                ))}
              </tr>
            </thead>
            <tbody>
              {result.logit_lens.map((layer) => (
                <tr key={layer.hook_point}>
                  <td className="p-1 border border-slate-800 font-semibold">{layer.hook_point}</td>
                  {input.tokens.map((_, posIdx) => {
                    const top1 = layer.top_tokens[inputIndex]?.[posIdx]?.[0];
                    const logit = top1?.logit ?? 0;
                    const alpha = Math.min(0.65, Math.max(0.1, (logit + 5) / 15));
                    return (
                      <td
                        key={posIdx}
                        style={{ backgroundColor: `rgba(16, 185, 129, ${alpha})` }}
                        className="p-1 border border-slate-800 cursor-pointer"
                        onClick={() => setPosition(posIdx)}
                      >
                        {top1 ? `${JSON.stringify(top1.token)} (${logit.toFixed(2)})` : "n/a"}
                      </td>
                    );
                  })}
                </tr>
              ))}
            </tbody>
          </table>
        </div>
      </details>
    </section>}
    {result.cache_available && <div><button className="rounded bg-slate-700 px-2 py-1 disabled:opacity-50" disabled={cache.isFetching} onClick={() => void cache.refetch()}>Verify saved snapshot</button>
      {cache.data && <p role="status">Saved activation payload hash verified.</p>}{cache.error && <p role="alert">{cache.error.message}</p>}</div>}
    <details><summary>Trace identity and environment</summary><p>Trace ID: {result.trace_id}</p><p>State ID: {result.state_id}</p><p>Content digest: {result.content_digest}</p><p>Config digest: {result.config_digest}</p><p>Tokenizer digest: {result.tokenizer_digest}</p><pre className="whitespace-pre-wrap">{JSON.stringify(result.environment, null, 2)}</pre></details>
  </div>;
}

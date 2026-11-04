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
    {Object.entries(result.activations).map(([name, activation]) => <div key={name}>
      <p>{name} ({activation.hook_kind}) · [{activation.shape.join(", ")}] · {activation.dtype}</p>
      <p>L2 norm: {activation.l2_norm.toPrecision(6)}</p>
      <table aria-label={`Token norms ${name}`} className="w-full text-left"><thead><tr><th>Input</th><th>Position / token</th><th>L2 norm</th></tr></thead><tbody>
        {activation.position_norms.flatMap((row, b) => row.map((norm, t) => <tr key={`${b}:${t}`}><td>{b + 1}</td><td>{t}: {JSON.stringify(result.inputs[b]?.tokens[t])}</td><td>{norm.toPrecision(5)}</td></tr>))}
      </tbody></table>
    </div>)}
    {result.logit_lens.length > 0 && <section aria-label="Logit lens" className="space-y-2">
      <h4 className="font-semibold">Logit lens</h4><p className="text-slate-400">Each residual passes through the model’s final normalization and unembedding. Intermediate predictions are a diagnostic.</p>
      <label>Input <select aria-label="Lens input" className="bg-slate-950 p-1" value={inputIndex} onChange={(event) => { setInputIndex(Number(event.target.value)); setPosition(null); }}>{result.inputs.map((_, index) => <option key={index} value={index}>{index + 1}</option>)}</select></label>
      <label>Position <select aria-label="Lens position" className="bg-slate-950 p-1 max-w-full" value={tokenPosition} onChange={(event) => setPosition(Number(event.target.value))}>{input.tokens.map((token, index) => <option key={index} value={index}>{index}: {token}</option>)}</select></label>
      <table aria-label="Layer predictions" className="w-full text-left"><thead><tr><th>Residual</th><th>Top tokens (logit)</th></tr></thead><tbody>{result.logit_lens.map((layer) => <tr key={layer.hook_point}><td>{layer.hook_point}</td><td>{layer.top_tokens[inputIndex]?.[tokenPosition]?.map((token) => <span key={token.token_id} className="inline-block mr-2">{JSON.stringify(token.token)}{token.token_truncated ? "…" : ""} ({token.logit.toFixed(3)})</span>)}</td></tr>)}</tbody></table>
    </section>}
    {result.cache_available && <div><button className="rounded bg-slate-700 px-2 py-1 disabled:opacity-50" disabled={cache.isFetching} onClick={() => void cache.refetch()}>Verify saved snapshot</button>
      {cache.data && <p role="status">Saved activation payload hash verified.</p>}{cache.error && <p role="alert">{cache.error.message}</p>}</div>}
    <details><summary>Trace identity and environment</summary><p>Trace ID: {result.trace_id}</p><p>State ID: {result.state_id}</p><p>Content digest: {result.content_digest}</p><p>Config digest: {result.config_digest}</p><p>Tokenizer digest: {result.tokenizer_digest}</p><pre className="whitespace-pre-wrap">{JSON.stringify(result.environment, null, 2)}</pre></details>
  </div>;
}

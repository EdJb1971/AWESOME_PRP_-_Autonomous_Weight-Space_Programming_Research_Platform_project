import { useState } from "react";
import { useMutation, useQuery } from "@tanstack/react-query";
import { apiClient } from "../../api/client";
import type { EvaluationMetric, EvaluationRequest } from "../../api/client";
import { ComparisonControls } from "./ComparisonControls";
import { FinalEvaluationControls } from "./FinalEvaluationControls";
import { RegressionControls } from "./RegressionControls";

const METRICS: EvaluationMetric[] = ["accuracy", "mean_target_logprob", "logit_difference", "perplexity"];
const metricName = (value: string) => value.replaceAll("_", " ");

export function EvaluationControls({ datasetId }: { datasetId: string }) {
  const models = useQuery({ queryKey: ["models"], queryFn: apiClient.listModels });
  const [modelId, setModelId] = useState("");
  const [split, setSplit] = useState<"dev" | "val">("dev");
  const [role, setRole] = useState<"desired_change" | "preservation" | "baseline">("baseline");
  const [objective, setObjective] = useState("Descriptive model-state evaluation");
  const [metrics, setMetrics] = useState<EvaluationMetric[]>(["accuracy", "mean_target_logprob"]);
  const [maxTokens, setMaxTokens] = useState(8);
  const [batchSize, setBatchSize] = useState(2);
  const [truncate, setTruncate] = useState(false);
  const [cache, setCache] = useState(true);
  const [examplePage, setExamplePage] = useState(0);
  const mutation = useMutation({ mutationFn: (request: EvaluationRequest) => apiClient.runEvaluation(request), onSuccess: () => setExamplePage(0) });
  const selectedModel = modelId || models.data?.[0]?.model_id || "";
  const result = mutation.data;
  return <section aria-label="Model evaluation" className="border-t border-slate-700 pt-5 space-y-4">
    <h3 className="text-lg font-semibold">Model evaluation</h3>
    <p className="text-sm text-slate-400">Measure a loaded model against the selected dataset. Results describe behaviour; they do not verify an edit or prove preservation. Test evaluation is locked until exposure controls ship.</p>
    {!datasetId && <p>Select a registered dataset above to evaluate it.</p>}
    {models.data?.length === 0 && <p>Load a real model in Model Explorer before evaluating.</p>}
    <form className="space-y-3" onSubmit={event => {
      event.preventDefault();
      mutation.mutate({ model_id: selectedModel, seed: 0, use_cache: cache, protocol: {
        schema_version: 1, generation: "greedy", stop_on_eos: true, match: "strip", choice_score: "sum_logprob",
        prompt_format: "raw_completion_role_lines_conversation_v1", required_controls: [], decision_rule: "descriptive",
        objective, max_new_tokens: maxTokens, batch_size: batchSize, context_policy: truncate ? "truncate_left" : "reject",
        panels: [{ dataset_id: datasetId, split, role, requirements: metrics.map(metric => ({ metric, direction: "describe" })) }],
      } });
    }}>
      <div className="flex flex-wrap gap-3">
        <label className="grid gap-1 text-sm">Evaluation model<select value={selectedModel} onChange={event => setModelId(event.target.value)} className="rounded bg-slate-800 p-2"><option value="">Select a model</option>{models.data?.map(model => <option key={model.model_id} value={model.model_id}>{model.model_type} · {model.model_id.slice(0, 8)}</option>)}</select></label>
        <label className="grid gap-1 text-sm">Evaluation split<select value={split} onChange={event => setSplit(event.target.value as typeof split)} className="rounded bg-slate-800 p-2"><option>dev</option><option>val</option></select></label>
        <label className="grid gap-1 text-sm">Panel role<select value={role} onChange={event => setRole(event.target.value as typeof role)} className="rounded bg-slate-800 p-2"><option value="baseline">Baseline</option><option value="desired_change">Desired change</option><option value="preservation">Preservation measurement</option></select></label>
        <label className="grid gap-1 text-sm">Maximum new tokens<input type="number" min={1} max={32} required value={maxTokens} onChange={event => setMaxTokens(Number(event.target.value))} className="w-24 rounded bg-slate-800 p-2" /></label>
        <label className="grid gap-1 text-sm">Evaluation batch size<input type="number" min={1} max={4} required value={batchSize} onChange={event => setBatchSize(Number(event.target.value))} className="w-24 rounded bg-slate-800 p-2" /></label>
      </div>
      <label className="grid gap-1 text-sm">Research objective<input value={objective} required maxLength={1024} onChange={event => setObjective(event.target.value)} className="rounded bg-slate-800 p-2" /></label>
      <fieldset className="flex flex-wrap gap-4"><legend className="text-sm mb-2">Metrics</legend>{METRICS.map(metric => <label key={metric} className="text-sm flex gap-2 items-center"><input type="checkbox" checked={metrics.includes(metric)} onChange={event => setMetrics(event.target.checked ? [...metrics, metric] : metrics.filter(value => value !== metric))} />{metricName(metric)}</label>)}</fieldset>
      <p className="text-xs text-slate-400">Likelihood averages target tokens. Perplexity uses LM records; logit difference requires single-token alternatives. Missing coverage is reported, never scored as zero.</p>
      <div className="flex flex-wrap gap-4 text-sm"><label><input type="checkbox" checked={cache} onChange={event => setCache(event.target.checked)} /> Use verified cache</label><label><input type="checkbox" checked={truncate} onChange={event => setTruncate(event.target.checked)} /> Explicitly truncate context from the left</label></div>
      <button disabled={!datasetId || !selectedModel || metrics.length === 0 || mutation.isPending} className="rounded bg-indigo-600 px-4 py-2 disabled:opacity-50">{mutation.isPending ? "Evaluating…" : "Run evaluation"}</button>
    </form>
    {models.error && <p role="alert" className="text-red-300">{models.error.message}</p>}
    {mutation.error && <p role="alert" className="text-red-300">{mutation.error.message}</p>}
    {result && <div aria-label="Evaluation report" role="region" className="space-y-3 rounded border border-slate-700 p-4">
      <p role="status" className={result.status === "completed" ? "text-emerald-300" : result.status === "failed" ? "text-red-300" : "text-amber-200"}>Evaluation {result.status} · {result.cache_hit ? "Cache hit" : "Fresh measurement"} · {result.decision}</p>
      <p className="text-xs text-amber-200">{result.limitation}</p>
      {result.error_code && <p role="alert">Measurement stopped: {result.error_code}. Recorded work is retained.</p>}
      <p className="text-xs font-mono break-all">Report {result.evaluation_id}<br />State {result.state_id}<br />Content {result.content_digest}<br />Protocol {result.protocol_digest}</p>
      <p className="text-sm">This request: {result.request_counts.forward_invocations} forwards · {result.request_counts.sequences} sequences · {result.request_counts.input_tokens} input tokens · {result.request_counts.generated_tokens} generated tokens</p>
      <p className="text-xs text-slate-400">Original measurement: {result.counts.forward_invocations} forwards. Greedy decoding, seed {result.seed}, {result.environment.device}, {result.environment.dtype}.</p>
      {result.panels.map((panel, panelIndex) => <div key={panelIndex} className="space-y-3">
        <h4 className="font-semibold">{metricName(panel.role)} · {panel.split} · {panel.eligible_records} records</h4>
        <p className="text-xs font-mono break-all">Dataset {panel.dataset_id}</p>
        <table className="w-full text-sm text-left"><thead><tr><th>Metric</th><th>Value</th><th>Coverage</th></tr></thead><tbody>{Object.entries(panel.metrics).map(([metric, observation]) => <tr key={metric}><td>{metricName(metric)}</td><td>{observation.value === null ? "Unavailable" : observation.value.toPrecision(7)}</td><td>{observation.examples} scores · {observation.tokens} tokens{observation.missing_reason && <span className="block text-amber-200">{observation.missing_reason}</span>}</td></tr>)}</tbody></table>
        <p className="text-xs text-slate-400">EOS stop rate: {panel.completion_rate === null ? "n/a" : `${(panel.completion_rate * 100).toFixed(1)}%`} · Token-limit rate: {panel.token_limit_rate === null ? "n/a" : `${(panel.token_limit_rate * 100).toFixed(1)}%`} · {Object.keys(panel.groups).length} related-example groups. Turns within a group are not independent observations.</p>
        <details><summary className="cursor-pointer text-sm">Per-example and turn evidence</summary><div className="overflow-x-auto"><table className="w-full text-xs text-left"><thead><tr><th>Example / turn</th><th>Group</th><th>Accuracy</th><th>Target log-prob sum</th><th>Stop / truncation</th></tr></thead><tbody>{panel.examples.slice(examplePage * 20, examplePage * 20 + 20).map(example => <tr key={`${example.example_id}-${example.turn}`}><td>{example.example_id}{example.turn !== null && ` / ${example.turn}`}{example.challenge && " (challenge)"}</td><td>{example.group}</td><td>{example.accuracy ?? "n/a"}</td><td>{example.target_logprob_sum?.toPrecision(6) ?? "n/a"}</td><td>{example.stop_reason ?? "n/a"} / {example.truncated_context_tokens}</td></tr>)}</tbody></table></div>{panel.examples.length > 20 && <div className="flex gap-4"><button disabled={examplePage === 0} onClick={() => setExamplePage(examplePage - 1)}>Previous scores</button><button disabled={(examplePage + 1) * 20 >= panel.examples.length} onClick={() => setExamplePage(examplePage + 1)}>Next scores</button></div>}</details>
      </div>)}
    </div>}
    <ComparisonControls modelId={selectedModel} datasetId={datasetId} />
    <RegressionControls modelId={selectedModel} datasetId={datasetId} />
    <FinalEvaluationControls modelId={selectedModel} datasetId={datasetId} />
  </section>;
}

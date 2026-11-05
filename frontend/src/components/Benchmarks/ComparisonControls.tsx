import { useState } from "react";
import { useMutation, useQuery } from "@tanstack/react-query";
import { apiClient } from "../../api/client";
import type { ComparisonRequest, EvaluationMetric } from "../../api/client";

export function ComparisonControls({ modelId, datasetId }: { modelId: string; datasetId: string }) {
  const stack = useQuery({ queryKey: ["patches", modelId], queryFn: () => apiClient.patchStack(modelId), enabled: Boolean(modelId) });
  const [metric, setMetric] = useState<EvaluationMetric>("mean_target_logprob");
  const [direction, setDirection] = useState<"maximize" | "minimize">("maximize");
  const [split, setSplit] = useState<"dev" | "val">("dev");
  const [controls, setControls] = useState(20);
  const [candidates, setCandidates] = useState(1);
  const [feedback, setFeedback] = useState(0);
  const mutation = useMutation({ mutationFn: (body: ComparisonRequest) => apiClient.runComparison(body) });
  const patch = stack.data?.patches.length === 1 ? stack.data.patches[0] : undefined;
  const result = mutation.data;
  return <section aria-label="Controlled comparison" className="border-t border-slate-700 pt-4 space-y-3">
    <h3 className="text-lg font-semibold">Controlled comparison</h3>
    <p className="text-sm text-slate-400">Compare one active candidate patch with its original checkpoint, matched random edits, a shuffle and verified apply/revert repeats. A separate model copy runs the trials. The live candidate stays unchanged.</p>
    {!patch && <p className="text-sm text-amber-200">Select a model with exactly one active patch on its original base. Stacked candidates are not supported yet.</p>}
    <form className="space-y-3" onSubmit={event => {
      event.preventDefault();
      if (!patch) return;
      mutation.mutate({ schema_version: 1, model_id: modelId, patch_id: patch.patch_id, random_seeds: Array.from({ length: controls }, (_, index) => index),
        statistics_seed: 0, resamples: 1999, alpha: 0.05, candidate_count: candidates, feedback_evaluations: feedback, norm_relative_tolerance: 0.0001, confirmatory: false,
        protocol: { schema_version: 1, objective: "Controlled exploratory candidate comparison", decision_rule: "requirements", required_controls: ["baseline", "random_subspace", "shuffle", "no_op"],
          generation: "greedy", max_new_tokens: 1, stop_on_eos: true, match: "strip", choice_score: "sum_logprob", prompt_format: "raw_completion_role_lines_conversation_v1", context_policy: "reject", batch_size: 2,
          panels: [{ dataset_id: datasetId, split, role: "desired_change", requirements: [{ metric, direction }] }] } });
    }}>
      <div className="flex flex-wrap gap-3">
        <label className="grid gap-1 text-sm">Comparison metric<select value={metric} onChange={event => setMetric(event.target.value as EvaluationMetric)} className="rounded bg-slate-800 p-2">{["accuracy", "mean_target_logprob", "logit_difference", "perplexity"].map(value => <option key={value}>{value}</option>)}</select></label>
        <label className="grid gap-1 text-sm">Desired direction<select value={direction} onChange={event => setDirection(event.target.value as typeof direction)} className="rounded bg-slate-800 p-2"><option value="maximize">Increase</option><option value="minimize">Decrease</option></select></label>
        <label className="grid gap-1 text-sm">Comparison split<select value={split} onChange={event => setSplit(event.target.value as typeof split)} className="rounded bg-slate-800 p-2"><option>dev</option><option>val</option></select></label>
        <label className="grid gap-1 text-sm">Random control count<input type="number" min={19} max={256} required value={controls} onChange={event => setControls(Number(event.target.value))} className="w-24 rounded bg-slate-800 p-2" /></label>
        <label className="grid gap-1 text-sm">Candidates considered<input type="number" min={1} max={10000} required value={candidates} onChange={event => setCandidates(Number(event.target.value))} className="w-24 rounded bg-slate-800 p-2" /></label>
        <label className="grid gap-1 text-sm">Prior feedback evaluations<input type="number" min={0} max={1000000} required value={feedback} onChange={event => setFeedback(Number(event.target.value))} className="w-24 rounded bg-slate-800 p-2" /></label>
      </div>
      <p className="text-xs text-slate-400">Selection counts are self-reported. Candidate count adjusts the statistical family; more controls may be needed. At least six independent declared groups are required. This form uses greedy decoding with one new token.</p>
      <button disabled={!modelId || !datasetId || !patch || mutation.isPending} className="rounded bg-indigo-600 px-4 py-2 disabled:opacity-50">{mutation.isPending ? "Running controls…" : "Run controlled comparison"}</button>
    </form>
    {stack.error && <p role="alert">{stack.error.message}</p>}
    {mutation.error && <p role="alert" className="text-red-300">{mutation.error.message}</p>}
    {result && <div role="region" aria-label="Comparison report" className="space-y-3 border border-slate-700 rounded p-4">
      <p role="status" className={result.decision === "supported" ? "text-emerald-300" : "text-amber-200"}>Comparison {result.status} · {result.decision}</p>
      <p className="text-xs text-amber-200">{result.limitation}</p>
      <p className="text-xs font-mono break-all">Report {result.comparison_id}<br />Source state {result.source_state_id}<br />Content {result.source_content_digest}<br />Comparison protocol {result.protocol_digest}</p>
      <p className="text-sm">Source unchanged: {String(result.source_unchanged)} · R1 no-op: {String(result.no_op_r1)} · R2 no-op: {String(result.no_op_r2)} · R2 candidate repeat: {String(result.candidate_r2)}</p>
      <p className="text-sm">{result.counts.forward_invocations} forwards · {result.counts.sequences} sequences · {result.counts.generated_tokens} generated tokens · family size {result.family_size}</p>
      {result.claims.map((claim, index) => <div key={index} className="space-y-1 text-sm">
        <h4 className="font-semibold">{claim.metric} · {claim.direction}: {claim.decision}</h4><p>{claim.reason}</p>
        <p>Raw candidate − baseline effect: {claim.effect?.toPrecision(6) ?? "unavailable"} · 95% interval: {claim.ci95?.map(value => value.toPrecision(6)).join(" to ") ?? "unavailable"}</p>
        <p>Adjusted paired p: {claim.adjusted_p_value?.toPrecision(5) ?? "unavailable"} · Random-control rank p: {claim.random_p_value?.toPrecision(5) ?? "unavailable"} · Groups: {claim.independent_groups}</p>
        <p>Oriented random-control 95th percentile: {claim.random_percentile95?.toPrecision(6) ?? "unavailable"} · Shuffle effect: {claim.shuffle_effect?.toPrecision(6) ?? "unavailable"}</p>
        {claim.effect !== null && claim.effect !== undefined && claim.ci95 && (
          <div aria-label="Candidate vs controls forest plot" className="p-2 bg-slate-950 rounded border border-slate-800 space-y-1 text-xs font-mono">
            <div className="flex justify-between text-[10px] text-slate-400">
              <span>Candidate CI [{claim.ci95[0]?.toFixed(3)}, {claim.ci95[1]?.toFixed(3)}]</span>
              <span>95th pct control: {claim.random_percentile95?.toFixed(3) ?? "n/a"}</span>
            </div>
            <div className="flex items-center gap-2">
              <span className="text-emerald-300">Candidate: {claim.effect.toFixed(4)}</span>
              {claim.random_percentile95 !== null && claim.random_percentile95 !== undefined && (
                <span className={claim.effect > claim.random_percentile95 ? "text-emerald-400" : "text-amber-300"}>
                  ({claim.effect > claim.random_percentile95 ? "beats 95th percentile control" : "within control distribution"})
                </span>
              )}
            </div>
          </div>
        )}
        <details><summary className="cursor-pointer">Random-control effects</summary><p className="text-xs font-mono break-words">{claim.random_effects?.map(value => value.toPrecision(5)).join(", ")}</p></details>
      </div>)}
      <details><summary className="cursor-pointer text-sm">Trial identities and realised norms</summary><div className="overflow-x-auto"><table className="w-full text-xs text-left"><thead><tr><th>Trial / seed</th><th>Delta L2</th><th>Matched</th><th>Evaluation</th></tr></thead><tbody>{result.runs.map((run, index) => <tr key={index}><td>{run.kind} {run.seed}</td><td>{run.delta_l2.toPrecision(6)}</td><td>{String(run.norm_matched)}</td><td className="font-mono">{run.evaluation_id}</td></tr>)}</tbody></table></div></details>
      <p className="text-xs text-amber-200">Not eligible for catalog registration: off-target preservation gates are still pending.</p>
    </div>}
  </section>;
}

import { useState } from "react";
import { useMutation, useQuery } from "@tanstack/react-query";
import { apiClient } from "../../api/client";
import type { EvaluationMetric, RegressionCheck, RegressionRequest } from "../../api/client";

type CheckDraft = {
  name: string;
  category: RegressionCheck["category"];
  datasetId: string;
  split: "dev" | "val";
  metric: EvaluationMetric;
  maxLoss: number;
  basis: "confidence_bound" | "observed";
};

const INITIAL_CHECKS: CheckDraft[] = [
  { name: "General text perplexity", category: "general_lm", datasetId: "", split: "dev", metric: "perplexity", maxLoss: 0.25, basis: "confidence_bound" },
  { name: "Neighbourhood consistency", category: "neighbourhood", datasetId: "", split: "dev", metric: "logit_difference", maxLoss: 0.25, basis: "confidence_bound" },
  { name: "Unrelated task A", category: "unrelated", datasetId: "", split: "dev", metric: "logit_difference", maxLoss: 0.25, basis: "confidence_bound" },
  { name: "Unrelated task B", category: "unrelated", datasetId: "", split: "dev", metric: "logit_difference", maxLoss: 0.25, basis: "confidence_bound" },
];

export function RegressionControls({ modelId, datasetId }: { modelId: string; datasetId: string }) {
  const stack = useQuery({ queryKey: ["patches", modelId], queryFn: () => apiClient.patchStack(modelId), enabled: Boolean(modelId) });
  const datasets = useQuery({ queryKey: ["datasets", 0], queryFn: () => apiClient.listDatasets(0) });
  const [mode, setMode] = useState<"candidate" | "baseline_only">("candidate");
  const [targetMetric, setTargetMetric] = useState<EvaluationMetric>("logit_difference");
  const [targetDirection, setTargetDirection] = useState<"maximize" | "minimize">("maximize");
  const [targetSplit, setTargetSplit] = useState<"dev" | "val">("dev");
  const [checks, setChecks] = useState<CheckDraft[]>(INITIAL_CHECKS);
  const mutation = useMutation({ mutationFn: (body: RegressionRequest) => apiClient.runRegression(body) });
  const patch = stack.data?.patches.length === 1 ? stack.data.patches[0] : undefined;
  const available = datasets.data?.items ?? [];

  const resolvedChecks = checks.map((check, index) => {
    const fallback = available.filter(item => item.dataset_id !== datasetId)[index]?.dataset_id ?? "";
    return { ...check, datasetId: check.datasetId || fallback };
  });
  const ready = Boolean(modelId && datasetId && resolvedChecks.every(check => check.datasetId) && (mode === "baseline_only" || patch));
  const result = mutation.data;

  function updateCheck(index: number, partial: Partial<CheckDraft>) {
    setChecks(current => current.map((item, idx) => idx === index ? { ...item, ...partial } : item));
  }

  return <section aria-label="Off-target regression suite" className="border-t border-slate-700 pt-4 space-y-3">
    <h3 className="text-lg font-semibold">Off-target regression suite</h3>
    <p className="text-sm text-slate-400">Evaluate target behaviour alongside a preservation suite (general LM perplexity, neighbourhood prompts, and two or three unrelated tasks). Off-target regressions block candidate acceptance even when the target improves.</p>
    {mode === "candidate" && !patch && <p className="text-sm text-amber-200">Candidate mode requires a model with one active patch on its original base, or switch to baseline-only panel audit.</p>}
    <form className="space-y-3" onSubmit={event => {
      event.preventDefault();
      if (!ready) return;
      const suite = {
        schema_version: 1 as const,
        require_semantic_consistency: false,
        checks: resolvedChecks.map(check => ({
          name: check.name,
          category: check.category,
          dataset_id: check.datasetId,
          split: check.split,
          metric: check.category === "general_lm" ? "perplexity" : check.metric,
          max_absolute_loss: check.maxLoss,
          minimum_groups: 6,
          minimum_examples: 1,
          required_relations: [],
          minimum_challenges: 0,
          basis: check.basis,
        })),
      };
      if (mode === "candidate" && patch) {
        mutation.mutate({
          mode: "candidate",
          suite,
          comparison: {
            schema_version: 1,
            model_id: modelId,
            patch_id: patch.patch_id,
            random_seeds: Array.from({ length: 20 }, (_, index) => index),
            statistics_seed: 0,
            resamples: 999,
            alpha: 0.05,
            candidate_count: 1,
            feedback_evaluations: 0,
            norm_relative_tolerance: 0.0001,
            confirmatory: false,
            protocol: {
              schema_version: 1,
              objective: "Controlled target comparison with preservation gate",
              decision_rule: "requirements",
              required_controls: ["baseline", "random_subspace", "shuffle", "no_op"],
              generation: "greedy",
              max_new_tokens: 1,
              stop_on_eos: true,
              match: "strip",
              choice_score: "sum_logprob",
              prompt_format: "raw_completion_role_lines_conversation_v1",
              context_policy: "reject",
              batch_size: 2,
              panels: [{ dataset_id: datasetId, split: targetSplit, role: "desired_change", requirements: [{ metric: targetMetric, direction: targetDirection }] }],
            },
          },
        });
      } else {
        mutation.mutate({
          mode: "baseline_only",
          suite,
          measurement: {
            model_id: modelId,
            seed: 0,
            use_cache: false,
            protocol: {
              schema_version: 1,
              objective: "Baseline off-target preservation panel audit",
              decision_rule: "descriptive",
              required_controls: [],
              generation: "greedy",
              max_new_tokens: 1,
              stop_on_eos: true,
              match: "strip",
              choice_score: "sum_logprob",
              prompt_format: "raw_completion_role_lines_conversation_v1",
              context_policy: "reject",
              batch_size: 2,
              panels: [{ dataset_id: datasetId, split: targetSplit, role: "baseline", requirements: [{ metric: targetMetric, direction: "describe" }] }],
            },
          },
        });
      }
    }}>
      <div className="flex flex-wrap gap-3">
        <label className="grid gap-1 text-sm">Suite mode<select value={mode} onChange={event => setMode(event.target.value as typeof mode)} className="rounded bg-slate-800 p-2"><option value="candidate">Candidate gate</option><option value="baseline_only">Baseline-only audit</option></select></label>
        <label className="grid gap-1 text-sm">Target metric<select value={targetMetric} onChange={event => setTargetMetric(event.target.value as EvaluationMetric)} className="rounded bg-slate-800 p-2">{["accuracy", "mean_target_logprob", "logit_difference", "perplexity"].map(value => <option key={value}>{value}</option>)}</select></label>
        <label className="grid gap-1 text-sm">Target direction<select value={targetDirection} onChange={event => setTargetDirection(event.target.value as typeof targetDirection)} className="rounded bg-slate-800 p-2"><option value="maximize">Increase</option><option value="minimize">Decrease</option></select></label>
        <label className="grid gap-1 text-sm">Target split<select value={targetSplit} onChange={event => setTargetSplit(event.target.value as typeof targetSplit)} className="rounded bg-slate-800 p-2"><option>dev</option><option>val</option></select></label>
      </div>
      <div className="space-y-2">
        <h4 className="text-sm font-medium">Preservation panel thresholds</h4>
        {resolvedChecks.map((check, index) => <div key={index} className="grid grid-cols-1 md:grid-cols-5 gap-2 rounded bg-slate-800/60 p-2 text-xs items-end">
          <label className="grid gap-1">Check {index + 1} ({check.category})<input value={check.name} required maxLength={80} onChange={event => updateCheck(index, { name: event.target.value })} className="rounded bg-slate-900 p-1.5" /></label>
          <label className="grid gap-1">Check {index + 1} dataset<select value={check.datasetId} onChange={event => updateCheck(index, { datasetId: event.target.value })} className="rounded bg-slate-900 p-1.5"><option value="">Select dataset</option>{available.map(ds => <option key={ds.dataset_id} value={ds.dataset_id}>{ds.name}</option>)}</select></label>
          <label className="grid gap-1">Check {index + 1} metric<select disabled={check.category === "general_lm"} value={check.category === "general_lm" ? "perplexity" : check.metric} onChange={event => updateCheck(index, { metric: event.target.value as EvaluationMetric })} className="rounded bg-slate-900 p-1.5">{["accuracy", "mean_target_logprob", "logit_difference", "perplexity"].map(value => <option key={value}>{value}</option>)}</select></label>
          <label className="grid gap-1">Check {index + 1} max loss<input type="number" min={0} step="any" required value={check.maxLoss} onChange={event => updateCheck(index, { maxLoss: Number(event.target.value) })} className="rounded bg-slate-900 p-1.5" /></label>
          <label className="grid gap-1">Check {index + 1} basis<select value={check.basis} onChange={event => updateCheck(index, { basis: event.target.value as CheckDraft["basis"] })} className="rounded bg-slate-900 p-1.5"><option value="confidence_bound">Confidence bound</option><option value="observed">Observed</option></select></label>
        </div>)}
      </div>
      <button disabled={!ready || mutation.isPending} className="rounded bg-indigo-600 px-4 py-2 disabled:opacity-50">{mutation.isPending ? "Running regression suite…" : "Run regression suite"}</button>
    </form>
    {mutation.error && <p role="alert" className="text-red-300">{mutation.error.message}</p>}
    {result && <div role="region" aria-label="Regression report" className="space-y-3 border border-slate-700 rounded p-4">
      <p role="status" className={result.decision === "passed" ? "text-emerald-300" : result.decision === "blocked" ? "text-rose-300" : "text-amber-200"}>Regression {result.status} · {result.decision} · target {result.target_decision ?? "none"} · gate {result.scientific_gate_passed ? "passed" : "blocked"}</p>
      <p className="text-xs text-amber-200">{result.limitation}</p>
      <p className="text-xs font-mono break-all">Report {result.regression_id}<br />Policy {result.policy_digest}<br />Source state {result.source_state_id}<br />Content {result.source_content_digest}</p>
      <p className="text-sm">Source unchanged: {String(result.source_unchanged)} · Family size: {result.preservation_family_size} · Semantic consistency: {result.semantic_consistency_status} · {result.counts.forward_invocations} forwards</p>
      <div className="overflow-x-auto">
        <table className="w-full text-xs text-left" aria-label="Regression matrix">
          <thead><tr><th>Check</th><th>Category</th><th>Metric</th><th>Baseline</th><th>Candidate</th><th>Loss</th><th>Status</th><th>Reason</th></tr></thead>
          <tbody>{result.matrix.map(cell => <tr key={cell.check_index}>
            <td>{cell.name}</td>
            <td>{cell.category}</td>
            <td>{cell.metric}</td>
            <td>{cell.baseline?.toPrecision(5) ?? "n/a"}</td>
            <td>{cell.candidate?.toPrecision(5) ?? "n/a"}</td>
            <td>{cell.loss?.toPrecision(5) ?? "n/a"}</td>
            <td className={cell.status === "passed" ? "text-emerald-300" : cell.status === "failed" ? "text-rose-300" : "text-amber-200"}>{cell.status}</td>
            <td>{cell.reason}</td>
          </tr>)}</tbody>
        </table>
      </div>
    </div>}
  </section>;
}

import { useState } from "react";
import { useMutation, useQuery } from "@tanstack/react-query";
import { apiClient } from "../../api/client";
import type { EvaluationMetric, FinalEvaluationRequest, FrozenProtocolRequest } from "../../api/client";

export function FinalEvaluationControls({ modelId, datasetId }: { modelId: string; datasetId: string }) {
  const stack = useQuery({ queryKey: ["patches", modelId], queryFn: () => apiClient.patchStack(modelId), enabled: Boolean(modelId) });
  const leakage = useQuery({ queryKey: ["split-leakage", datasetId], queryFn: () => apiClient.datasetSplitLeakage(datasetId), enabled: Boolean(datasetId) });
  const [metric, setMetric] = useState<EvaluationMetric>("logit_difference");
  const [direction, setDirection] = useState<"maximize" | "minimize">("maximize");
  const [candidates, setCandidates] = useState(1);
  const [feedback, setFeedback] = useState(0);
  const [overrideOverlap, setOverrideOverlap] = useState(false);
  const [freezeId, setFreezeId] = useState("");
  const freezeMutation = useMutation({
    mutationFn: (body: FrozenProtocolRequest) => apiClient.freezeProtocol(body),
    onSuccess: (info) => setFreezeId(info.freeze_id),
  });
  const finalMutation = useMutation({
    mutationFn: (body: FinalEvaluationRequest) => apiClient.runFinalEvaluation(body),
  });
  const patch = stack.data?.patches.length === 1 ? stack.data.patches[0] : undefined;
  const frozen = freezeMutation.data;
  const result = finalMutation.data;

  return <section aria-label="Final locked-test evaluation" className="border-t border-slate-700 pt-4 space-y-3">
    <h3 className="text-lg font-semibold">Final locked-test evaluation</h3>
    <p className="text-sm text-slate-400">Freeze a confirmatory protocol before running on the locked test split. Cross-split group overlap is rejected unless explicitly overridden as contaminated, and each execution consumes one atomic exposure count.</p>
    {leakage.data && <p className={leakage.data.contaminated ? "text-xs text-amber-200" : "text-xs text-emerald-300"}>Split group check: {leakage.data.contaminated ? `${leakage.data.overlapping_group_count} overlapping group(s) across ${leakage.data.overlapping_splits.join(", ")} (contaminated)` : "0 cross-split group overlaps (clean)"}</p>}
    <form className="space-y-3" onSubmit={event => {
      event.preventDefault();
      if (!datasetId) return;
      freezeMutation.mutate({
        schema_version: 1,
        random_seeds: Array.from({ length: 20 }, (_, index) => index),
        statistics_seed: 0,
        resamples: 999,
        alpha: 0.05,
        candidate_count: candidates,
        feedback_evaluations: feedback,
        norm_relative_tolerance: 0.0001,
        protocol: {
          schema_version: 1,
          objective: "Frozen confirmatory locked-test protocol",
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
          panels: [{ dataset_id: datasetId, split: "test", role: "desired_change", requirements: [{ metric, direction }] }],
        },
      });
    }}>
      <div className="flex flex-wrap gap-3">
        <label className="grid gap-1 text-sm">Final metric<select value={metric} onChange={event => setMetric(event.target.value as EvaluationMetric)} className="rounded bg-slate-800 p-2">{["accuracy", "mean_target_logprob", "logit_difference", "perplexity"].map(value => <option key={value}>{value}</option>)}</select></label>
        <label className="grid gap-1 text-sm">Final direction<select value={direction} onChange={event => setDirection(event.target.value as typeof direction)} className="rounded bg-slate-800 p-2"><option value="maximize">Increase</option><option value="minimize">Decrease</option></select></label>
        <label className="grid gap-1 text-sm">Prior candidates<input type="number" min={1} max={10000} required value={candidates} onChange={event => setCandidates(Number(event.target.value))} className="w-24 rounded bg-slate-800 p-2" /></label>
        <label className="grid gap-1 text-sm">Prior feedback evals<input type="number" min={0} max={1000000} required value={feedback} onChange={event => setFeedback(Number(event.target.value))} className="w-24 rounded bg-slate-800 p-2" /></label>
      </div>
      <button disabled={!datasetId || freezeMutation.isPending} className="rounded bg-slate-700 px-4 py-2 text-sm disabled:opacity-50">{freezeMutation.isPending ? "Freezing…" : "Freeze confirmatory protocol"}</button>
    </form>
    {frozen && <p className="text-xs font-mono break-all">Frozen ID {frozen.freeze_id} · Protocol digest {frozen.protocol_digest}</p>}
    <form className="space-y-3" onSubmit={event => {
      event.preventDefault();
      if (!freezeId || !modelId || !patch) return;
      finalMutation.mutate({
        schema_version: 1,
        freeze_id: freezeId,
        model_id: modelId,
        patch_id: patch.patch_id,
        allow_group_overlap_override: overrideOverlap,
        derivation_splits_used: ["dev"],
      });
    }}>
      <div className="flex flex-wrap gap-4 items-center text-sm">
        <label className="grid gap-1">Frozen protocol ID<input value={freezeId} required pattern="[0-9a-f]{32}" onChange={event => setFreezeId(event.target.value)} className="w-72 rounded bg-slate-800 p-2 font-mono text-xs" /></label>
        <label className="flex gap-2 items-center"><input type="checkbox" checked={overrideOverlap} onChange={event => setOverrideOverlap(event.target.checked)} /> Override cross-split group overlap (marks report contaminated)</label>
      </div>
      <button disabled={!freezeId || !modelId || !patch || finalMutation.isPending} className="rounded bg-indigo-600 px-4 py-2 disabled:opacity-50">{finalMutation.isPending ? "Running locked test…" : "Run final evaluation"}</button>
    </form>
    {[freezeMutation.error, finalMutation.error, leakage.error].filter(Boolean).map((err, i) => <p key={i} role="alert" className="text-red-300">{err!.message}</p>)}
    {result && <div role="region" aria-label="Final evaluation report" className="space-y-2 border border-slate-700 rounded p-4 text-sm">
      <p role="status" className={result.confirmatory_claim_valid ? "text-emerald-300" : "text-amber-200"}>Final evaluation {result.decision} · {result.clean_held_out ? "Clean held-out" : "Contaminated override"} · Confirmatory valid: {String(result.confirmatory_claim_valid)}</p>
      <p className="text-xs text-amber-200">{result.limitation}</p>
      <p className="text-xs font-mono break-all">Final ID {result.final_evaluation_id} · Freeze {result.freeze_id} · Protocol {result.protocol_digest}</p>
      <p>Exposures used: {Object.entries(result.exposures_used).map(([ds, count]) => `${ds.slice(0, 8)}…: ${count}/${result.exposure_cap}`).join(", ")} · Candidates: {result.candidate_count} · Prior feedback: {result.feedback_evaluations}</p>
    </div>}
  </section>;
}

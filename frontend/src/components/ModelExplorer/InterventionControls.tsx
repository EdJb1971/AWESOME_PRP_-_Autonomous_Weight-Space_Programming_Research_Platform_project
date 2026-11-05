import { useState } from "react";
import { useMutation } from "@tanstack/react-query";
import { apiClient, type InterventionRequest, type SweepRequest, type VectorRequest } from "../../api/client";

const textClass = "w-full bg-slate-950 border border-slate-700 rounded p-1.5 text-xs";
const buttonClass = "rounded bg-indigo-700 px-3 py-2 text-xs disabled:opacity-50";
function lines(text: string) { return text.split("\n").filter((line) => line.trim()); }
function number(text: string, label: string) {
  if (!text.trim() || !Number.isFinite(Number(text))) throw new Error(`${label} must be a finite number`);
  return Number(text);
}
function vectorValues(text: string): NonNullable<InterventionRequest["vector"]> {
  const parsed: unknown = JSON.parse(text);
  if (!Array.isArray(parsed) || parsed.some((value) => typeof value !== "number" || !Number.isFinite(value))) throw new Error("Direction must be a JSON array of finite numbers");
  return parsed;
}
function alignment(text: string): NonNullable<InterventionRequest["position_map"]> {
  const parsed: unknown = JSON.parse(text);
  if (!Array.isArray(parsed)) throw new Error("Alignment must be a JSON array of [donor, recipient] pairs");
  const result: NonNullable<InterventionRequest["position_map"]> = [];
  for (const pair of parsed) {
    if (!Array.isArray(pair) || pair.length !== 2 || pair.some((value) => !Number.isInteger(value) || value < 0)) throw new Error("Alignment pairs must contain non-negative integer positions");
    result.push([pair[0], pair[1]]);
  }
  return result;
}

export function InterventionControls({ modelId, hookPoint, prompt }: { modelId: string; hookPoint: string; prompt: string }) {
  const [operation, setOperation] = useState<InterventionRequest["operation"]>("zero");
  const [target, setTarget] = useState(" target");
  const [contrast, setContrast] = useState("");
  const [donor, setDonor] = useState("");
  const [references, setReferences] = useState("");
  const [positions, setPositions] = useState("");
  const [positionMap, setPositionMap] = useState("");
  const [alpha, setAlpha] = useState("1");
  const [scale, setScale] = useState("0");
  const [seed, setSeed] = useState("0");
  const [source, setSource] = useState<"provided" | "stored" | "means">("provided");
  const [vector, setVector] = useState("");
  const [vectorId, setVectorId] = useState("");
  const [positive, setPositive] = useState("");
  const [negative, setNegative] = useState("");
  const [sweepPoints, setSweepPoints] = useState(hookPoint);
  const [localError, setLocalError] = useState("");
  const run = useMutation({ mutationFn: (body: InterventionRequest) => apiClient.intervene(modelId, body) });
  const sweep = useMutation({ mutationFn: (body: SweepRequest) => apiClient.sweepInterventions(modelId, body) });
  const save = useMutation({ mutationFn: (body: VectorRequest) => apiClient.createVector(modelId, body), onSuccess: (profile) => { setVectorId(profile.vector_id); setSource("stored"); } });
  const busy = run.isPending || sweep.isPending || save.isPending;
  function direction() {
    if (source === "stored") return { vector_id: vectorId };
    if (source === "means") return { positive_prompts: lines(positive), negative_prompts: lines(negative) };
    return { vector: vectorValues(vector) };
  }
  function common(): Omit<InterventionRequest, "hook_point"> {
    const body: Omit<InterventionRequest, "hook_point"> = { operation, prompt, target_token: target,
      contrast_token: contrast.length ? contrast : undefined, alpha: number(alpha, "Alpha"), seed: number(seed, "Seed"), output_position: -1, top_k: 5 };
    if (positions.trim()) body.positions = positions.split(",").map((text) => {
      const value = number(text, "Position"); if (!Number.isInteger(value) || value < 0) throw new Error("Positions must be non-negative integers"); return value;
    });
    if (operation === "patch") {
      body.donor_prompt = donor;
      if (positionMap.trim()) { if (body.positions) throw new Error("Use positions or an explicit alignment map, not both"); body.position_map = alignment(positionMap); }
    }
    if (operation === "mean" || operation === "resample") body.reference_prompts = lines(references);
    if (operation === "scale") body.scale_factor = number(scale, "Scale");
    if (operation === "steer") Object.assign(body, direction());
    return body;
  }
  function submit(action: () => void) {
    setLocalError("");
    if (run.isError) run.reset();
    if (sweep.isError) sweep.reset();
    if (save.isError) save.reset();
    try { action(); } catch (error) { setLocalError(error instanceof Error ? error.message : "Invalid experiment inputs"); }
  }
  const error = localError || run.error?.message || sweep.error?.message || save.error?.message;
  const maxEffect = Math.max(1e-12, ...sweep.data?.effects.flat().map(Math.abs) ?? []);
  return <section aria-label="Real activation interventions" className="border-t border-slate-700 pt-3 text-xs space-y-2">
    <h4 className="font-semibold">Causal activation experiments</h4>
    <p className="text-slate-400">Uses the first trace prompt above and the selected hook. Positions are zero-based; blank means all. Parameters remain unchanged.</p>
    <label className="block">Operation<select aria-label="Intervention operation" className={textClass} value={operation} onChange={(event) => setOperation(event.target.value as InterventionRequest["operation"])}>
      <option value="zero">Zero ablation</option><option value="mean">Reference mean ablation</option><option value="resample">Reference resample ablation</option><option value="patch">Donor activation patch</option><option value="steer">Add a direction vector</option><option value="scale">Scalar scale</option>
    </select></label>
    <label className="block">Target token text<input aria-label="Target token text" className={textClass} value={target} onChange={(event) => setTarget(event.target.value)} /></label>
    <label className="block">Contrast token text (optional)<input aria-label="Contrast token text" className={textClass} value={contrast} onChange={(event) => setContrast(event.target.value)} /></label>
    <p className="text-slate-400">Each metric token must encode to exactly one token. Include its leading space when needed by the tokenizer.</p>
    <label className="block">Positions (comma separated)<input aria-label="Intervention positions" className={textClass} value={positions} onChange={(event) => setPositions(event.target.value)} /></label>
    {operation === "patch" && <><label className="block">Donor prompt<textarea aria-label="Donor prompt" className={textClass} maxLength={4096} value={donor} onChange={(event) => setDonor(event.target.value)} /></label><label className="block">Explicit alignment JSON (optional)<input aria-label="Position alignment" className={textClass} placeholder="[[donor_position, recipient_position]]" value={positionMap} onChange={(event) => setPositionMap(event.target.value)} /></label><p>Different encoded lengths require an explicit map.</p></>}
    {(operation === "mean" || operation === "resample") && <label className="block">Reference prompts (one per line)<textarea aria-label="Reference prompts" className={textClass} value={references} onChange={(event) => setReferences(event.target.value)} /></label>}
    {operation === "resample" && <label className="block">Resample seed<input aria-label="Resample seed" className={textClass} value={seed} onChange={(event) => setSeed(event.target.value)} /></label>}
    {operation === "scale" && <label className="block">Scale factor<input aria-label="Activation scale" className={textClass} value={scale} onChange={(event) => setScale(event.target.value)} /></label>}
    {operation === "steer" && <div className="space-y-2">
      <label className="block">Direction source<select aria-label="Direction source" className={textClass} value={source} onChange={(event) => setSource(event.target.value as typeof source)}><option value="provided">Provided JSON vector</option><option value="stored">Stored direction ID</option><option value="means">Difference of reference means</option></select></label>
      {source === "provided" && <label className="block">Direction vector<textarea aria-label="Direction vector" className={textClass} placeholder="Finite JSON array matching the activation width" value={vector} onChange={(event) => setVector(event.target.value)} /></label>}
      {source === "stored" && <label className="block">Stored direction ID<input aria-label="Stored direction ID" className={textClass} value={vectorId} onChange={(event) => setVectorId(event.target.value)} /></label>}
      {source === "means" && <><label className="block">Positive reference prompts<textarea aria-label="Positive reference prompts" className={textClass} value={positive} onChange={(event) => setPositive(event.target.value)} /></label><label className="block">Negative reference prompts<textarea aria-label="Negative reference prompts" className={textClass} value={negative} onChange={(event) => setNegative(event.target.value)} /></label><p>Means pool valid reference tokens at this hook. No implicit normalization.</p></>}
      <label className="block">Alpha<div className="flex items-center gap-2"><input type="range" min={-10} max={10} step={0.1} value={Number(alpha) || 0} onChange={(event) => setAlpha(event.target.value)} className="w-28" /><input aria-label="Steering alpha" className={textClass} value={alpha} onChange={(event) => setAlpha(event.target.value)} /></div></label>
      {source !== "stored" && <button className={buttonClass} disabled={busy} onClick={() => submit(() => save.mutate({ hook_point: hookPoint, ...direction() }))}>Save direction</button>}
      {save.data && <p className="break-all">Saved direction: {save.data.vector_id} · {save.data.dimension} elements · {save.data.source}</p>}
    </div>}
    <button className={buttonClass} disabled={busy || !prompt.trim()} onClick={() => submit(() => run.mutate({ ...common(), hook_point: hookPoint }))}>Run intervention</button>
    <details><summary>Layer / position sweep</summary><label className="block">Canonical hooks (one per line, up to 16)<textarea aria-label="Sweep hook points" className={textClass} value={sweepPoints} onChange={(event) => setSweepPoints(event.target.value)} /></label><p>Each cell changes one hook at one selected position. At most 256 cells. Click any sweep cell to drill into that position.</p><button className={buttonClass} disabled={busy} onClick={() => submit(() => sweep.mutate({ ...common(), hook_points: lines(sweepPoints) }))}>Run sweep</button></details>
    {error && <p role="alert" className="text-rose-300 whitespace-pre-wrap">{error}</p>}
    {run.data && <div data-testid="intervention-result" className="space-y-1">
      <strong>Measured activation intervention</strong><p>{run.data.operation} · {run.data.hook_point} ({run.data.hook_kind})</p>
      <p>Target {JSON.stringify(run.data.target.token)} · logit: {run.data.baseline.target_logit.toPrecision(6)} → {run.data.intervened.target_logit.toPrecision(6)}</p>
      <p>Target probability: {run.data.baseline.target_probability.toPrecision(6)} → {run.data.intervened.target_probability.toPrecision(6)}</p>
      {run.data.delta_logit_difference !== null && <p>Logit-difference change: {run.data.delta_logit_difference.toPrecision(6)}</p>}
      <p>Full-vocabulary KL (baseline || intervened): {run.data.kl_baseline_to_intervened.toPrecision(6)} nats</p>
      <p>{run.data.counts.forward_passes} forward passes · {run.data.counts.sequences_processed} sequences · {run.data.counts.input_tokens_processed} valid input tokens</p>
      <div className="grid grid-cols-2 gap-2 p-2 bg-slate-950 rounded border border-slate-800">
        <div>
          <span className="text-[10px] text-slate-400 uppercase font-mono block">Baseline Top shifts</span>
          {run.data.top_probability_changes.slice(0, 3).map((change) => (
            <div key={change.token_id} className="font-mono text-[11px]">{JSON.stringify(change.token)}: {(change.baseline_probability * 100).toFixed(1)}%</div>
          ))}
        </div>
        <div>
          <span className="text-[10px] text-indigo-300 uppercase font-mono block">Intervened Top shifts</span>
          {run.data.top_probability_changes.slice(0, 3).map((change) => (
            <div key={change.token_id} className="font-mono text-[11px] text-emerald-300">{JSON.stringify(change.token)}: {(change.intervened_probability * 100).toFixed(1)}% ({change.probability_delta >= 0 ? "+" : ""}{(change.probability_delta * 100).toFixed(1)}%)</div>
          ))}
        </div>
      </div>
      <details><summary>Probability changes and experiment record</summary>{run.data.top_probability_changes.map((change) => <p key={change.token_id}>{JSON.stringify(change.token)}: Δp {change.probability_delta.toPrecision(5)}</p>)}<pre className="whitespace-pre-wrap break-all">{JSON.stringify(run.data, null, 2)}</pre></details>
    </div>}
    {sweep.data && <div data-testid="intervention-sweep"><h4>Measured sweep: {sweep.data.effect_metric}</h4><p>Blue = positive; red = negative. Click any cell to set that position and drill in.</p><table aria-label="Intervention effect grid" className="w-full"><thead><tr><th>Hook / position</th>{sweep.data.positions.map((position) => <th key={position}>{position}</th>)}</tr></thead><tbody>{sweep.data.hook_points.map((point, row) => <tr key={point}><th>{point}</th>{sweep.data?.effects[row]?.map((effect, column) => {
      const posVal = sweep.data?.positions[column] ?? column;
      return <td key={column} onClick={() => setPositions(String(posVal))} className="cursor-pointer hover:ring-1 hover:ring-indigo-400" style={{ backgroundColor: effect >= 0 ? `rgba(99,102,241,${Math.abs(effect) / maxEffect * .75})` : `rgba(244,63,94,${Math.abs(effect) / maxEffect * .75})` }}>{effect.toPrecision(4)}</td>;
    })}</tr>)}</tbody></table><p>{sweep.data.counts.forward_passes} forward passes</p><details><summary>Sweep record</summary><pre className="whitespace-pre-wrap break-all">{JSON.stringify(sweep.data, null, 2)}</pre></details></div>}
  </section>;
}

import { useState } from "react";
import { useMutation } from "@tanstack/react-query";
import { apiClient, type SaveCheckpointRequest } from "../../api/client";

export function CheckpointSave({ modelId }: { modelId: string }) {
  const [path, setPath] = useState("edited-checkpoint");
  const [mode, setMode] = useState<SaveCheckpointRequest["mode"]>("merged");
  const [overwrite, setOverwrite] = useState(false);
  const save = useMutation({ mutationFn: () => apiClient.saveCheckpoint(modelId, { output_path: path, mode, overwrite }) });
  return <details className="border border-slate-700 rounded p-3 text-xs">
    <summary className="font-semibold cursor-pointer">Save edited checkpoint</summary>
    <section aria-label="Checkpoint save" className="space-y-3 pt-3">
      <p>Save a verified snapshot of the loaded model. Relative output folders resolve under models/saved in your WeightForge data directory. Saving preserves the live model and its patch stack.</p>
      <div className="grid md:grid-cols-2 gap-3">
        <label>Output folder<input aria-label="Checkpoint output folder" className="block w-full bg-slate-950 rounded border border-slate-700 p-2 mt-1" value={path} onChange={(event) => setPath(event.target.value)} /></label>
        <label>Save format<select aria-label="Checkpoint save format" className="block w-full bg-slate-950 rounded border border-slate-700 p-2 mt-1" value={mode} onChange={(event) => setMode(event.target.value as SaveCheckpointRequest["mode"])}>
          <option value="merged">Merged model with config and tokenizer</option><option value="delta">Delta-only: touched parameter postimages</option>
        </select></label>
      </div>
      <p className="text-slate-400">{mode === "merged" ? "Load the saved folder from Model Explorer or plain Transformers. Its weights match this state; reloading starts a new base with source lineage in weightforge.json." : "Delta-only output stores exact post-edit values for touched parameters. It requires the matching original base and is not a standalone model."}</p>
      <label className="block text-amber-200"><input type="checkbox" aria-label="Replace existing checkpoint output" checked={overwrite} onChange={(event) => setOverwrite(event.target.checked)} /> Replace existing output and retain its previous directory as a backup</label>
      <button disabled={!modelId || !path.trim() || save.isPending} onClick={() => save.mutate()} className="bg-indigo-600 rounded px-3 py-2 disabled:opacity-50">{save.isPending ? "Saving and verifying…" : "Save verified snapshot"}</button>
      {save.error && <p role="alert" className="text-rose-300">{save.error.message}</p>}
      {save.data && <div role="status" className="rounded border border-emerald-800 p-3 space-y-2">
        <p className="text-emerald-300">{save.data.mode === "merged" ? "Verified merged checkpoint saved." : "Verified parameter overlay saved."}</p>
        <p className="font-mono break-all">{save.data.output_path}</p>
        <p>{save.data.saved_parameters.length} parameters · {save.data.size_bytes.toLocaleString()} bytes · {save.data.verification}</p>
        {save.data.previous_output_path && <p className="break-all text-amber-200">Previous output retained: {save.data.previous_output_path}</p>}
        <details className="font-mono break-all"><summary>Saved snapshot identity</summary><p>Source state ID: {save.data.state_id}</p><p>Source model digest: {save.data.content_digest}</p><p>Manifest SHA-256: {save.data.manifest_sha256}</p></details>
      </div>}
    </section>
  </details>;
}

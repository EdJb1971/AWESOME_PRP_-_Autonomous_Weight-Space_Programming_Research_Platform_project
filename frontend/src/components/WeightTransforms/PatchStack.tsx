import { useState } from "react";
import { useMutation, useQuery, useQueryClient } from "@tanstack/react-query";
import { apiClient, type VerificationReport } from "../../api/client";

export function PatchStack({ modelId }: { modelId: string }) {
  const client = useQueryClient();
  const [report, setReport] = useState<VerificationReport | null>(null);
  const [confirmReset, setConfirmReset] = useState(false);
  const [journalId, setJournalId] = useState("");
  const [offset, setOffset] = useState(0);
  const journals = useQuery({ queryKey: ["patch-journals", offset], queryFn: () => apiClient.savedPatchJournals(offset) });
  const stack = useQuery({ queryKey: ["patches", modelId], queryFn: () => apiClient.patchStack(modelId), enabled: !!modelId });
  const action = useMutation({
    mutationFn: (command: { kind: "revert"; patchId: string } | { kind: "verify"; mode: "fast" | "full" } | { kind: "reset" } | { kind: "restore" }) => {
      setReport(null);
      if (command.kind === "revert") return apiClient.revertPatch(modelId, command.patchId);
      if (command.kind === "verify") return apiClient.verifyModel(modelId, command.mode);
      if (command.kind === "restore") return apiClient.restorePatchJournal(modelId, journalId);
      return apiClient.resetModel(modelId, stack.data?.integrity === "corrupted");
    },
    onSuccess: (result) => { setReport(result); setConfirmReset(false); },
    onSettled: async () => { await Promise.all(["patches", "models", "structure", "tensor", "patch-journals"].map((key) => client.invalidateQueries({ queryKey: key === "models" || key === "patch-journals" ? [key] : [key, modelId] }))); },
  });
  const corrupted = stack.data?.integrity === "corrupted";
  return <section aria-label="Active patch stack" className="border border-slate-700 rounded-lg p-3 mb-4 space-y-3 text-xs">
    <h3 className="font-semibold text-sm">Active patch stack</h3>
    <p className="text-slate-400">Revert restores this patch’s saved values. Overlapping later patches must be reverted first. Inference-model journals save automatically after every change and survive unload or restart.</p>
    <details open className="border border-slate-800 rounded p-3 space-y-2"><summary>Restore a saved journal</summary>
      <p>Load the matching base model first, then restore its journal here. Restore checks all live parameters, saved values and state identities. It refuses to replace an active edited model.</p>
      {journals.error && <p role="alert" className="text-rose-300">{journals.error.message}</p>}
      {journals.isPending && <p>Reading saved journals…</p>}
      {journals.data?.length === 0 && <p>No saved journals on this page.</p>}
      <label className="block">Saved journal <select aria-label="Saved journal" value={journalId} onChange={(event) => setJournalId(event.target.value)} className="block w-full bg-slate-950 p-2 rounded">
        <option value="">Choose a saved journal</option>
        {journals.data?.map((journal) => <option key={journal.journal_id} value={journal.journal_id} disabled={journal.integrity === "corrupted"}>{journal.journal_id} · {journal.patch_count ?? "?"} patches · {journal.dtype ?? "unknown dtype"} · {journal.checkpoint_path ?? "damaged metadata"}</option>)}
      </select></label>
      {journals.data?.filter((journal) => journal.integrity === "corrupted").map((journal) => <p role="alert" className="text-rose-300" key={journal.journal_id}>Journal {journal.journal_id}: {journal.integrity_error}</p>)}
      <div className="flex gap-3"><button disabled={offset === 0 || journals.isFetching} onClick={() => { setOffset(Math.max(0, offset - 50)); setJournalId(""); }}>Previous journals</button><button disabled={journals.data?.length !== 50 || journals.isFetching || offset >= 10000} onClick={() => { setOffset(offset + 50); setJournalId(""); }}>Next journals</button>
      <button disabled={!modelId || !journalId || action.isPending || !!stack.data?.patches.length || corrupted} onClick={() => action.mutate({ kind: "restore" })} className="text-indigo-300 disabled:opacity-50">Restore saved stack</button></div>
    </details>
    {!modelId && <p>Select a loaded model to manage its patches.</p>}
    {stack.isPending && !!modelId && <p>Reading live model state…</p>}
    {(stack.error || action.error) && <p role="alert" className="text-rose-300">{(action.error || stack.error)?.message}</p>}
    {corrupted && <p role="alert" className="text-rose-300">{stack.data?.integrity_error} Use explicit baseline recovery to discard patches and restore checkpoint values.</p>}
    {stack.data && <>
      <p>Integrity: {stack.data.integrity} · {stack.data.patches.length} active patches</p>
      {stack.data.journal_id && <p className="break-all">Saved journal: {stack.data.journal_id} · revision {stack.data.journal_revision}</p>}
      <ol className="space-y-2">{stack.data.patches.map((patch, index) => <li key={patch.patch_id} className="bg-slate-950 p-2 rounded flex justify-between gap-3">
        <div><strong>{index + 1}. {patch.patch_name}</strong><p className="break-all">{patch.target_layer} · {patch.operation} · {patch.touched_elements} elements</p><details><summary>Patch identity</summary><p className="break-all">{patch.patch_id}</p><p className="break-all">Payload SHA-256: {patch.payload_digest}</p></details></div>
        <button disabled={action.isPending || corrupted} onClick={() => action.mutate({ kind: "revert", patchId: patch.patch_id })} className="text-amber-200 disabled:opacity-50" aria-label={`Revert patch ${index + 1}`}>Revert</button>
      </li>)}</ol>
      <div className="flex flex-wrap gap-3">
        <button disabled={action.isPending} onClick={() => action.mutate({ kind: "verify", mode: "fast" })}>Verify touched parameters</button>
        <button disabled={action.isPending} onClick={() => action.mutate({ kind: "verify", mode: "full" })}>Verify full model</button>
        <button disabled={action.isPending} onClick={() => setConfirmReset(true)} className="text-amber-200">{corrupted ? "Recover baseline" : "Reset model to baseline"}</button>
      </div>
      {confirmReset && <div role="group" aria-label="Confirm baseline reset" className="border border-amber-800 rounded p-3 space-x-3"><span>This discards all active patches and restores every parameter from the checkpoint.</span><button disabled={action.isPending} onClick={() => action.mutate({ kind: "reset" })}>Confirm baseline reset</button><button onClick={() => setConfirmReset(false)}>Cancel</button></div>}
      <details><summary>Current model identity</summary><p className="break-all">State ID: {stack.data.state_id}</p><p className="break-all">Content digest: {stack.data.content_digest ?? "Unverified"}</p></details>
    </>}
    {report && <p role="status" className="text-emerald-300">Verified {report.checked_parameters?.length ?? 0} parameters ({report.verification_scope}). {report.restores_original_baseline ? "Baseline restored." : "Active edits preserved."}</p>}
  </section>;
}

import { useState } from "react";
import { useMutation, useQuery, useQueryClient } from "@tanstack/react-query";
import { apiClient } from "../../api/client";
import { EvaluationControls } from "./EvaluationControls";

export function DatasetRegistry() {
  const queries = useQueryClient();
  const [name, setName] = useState("");
  const [file, setFile] = useState<File | null>(null);
  const [offset, setOffset] = useState(0);
  const [selected, setSelected] = useState("");
  const [split, setSplit] = useState<"dev" | "val" | "test">("dev");
  const [exampleOffset, setExampleOffset] = useState(0);
  const datasets = useQuery({ queryKey: ["datasets", offset], queryFn: () => apiClient.listDatasets(offset) });
  const starters = useQuery({ queryKey: ["dataset-starters"], queryFn: apiClient.datasetStarters });
  const examples = useQuery({ queryKey: ["dataset-examples", selected, split, exampleOffset],
    queryFn: () => apiClient.datasetExamples(selected, split, exampleOffset), enabled: Boolean(selected) });
  const imported = useMutation({
    mutationFn: ({ key }: { key?: string }) => key ? apiClient.importDatasetStarter(key) : apiClient.importDataset(name, file!),
    onSuccess: (result) => {
      setSelected(result.dataset.dataset_id); setExampleOffset(0); setOffset(0);
      void queries.invalidateQueries({ queryKey: ["datasets"] });
    },
  });
  return <section aria-label="Dataset registry" className="rounded-xl border border-slate-800 bg-slate-900 p-6 space-y-4">
    <h2 className="text-lg font-semibold">Dataset registry</h2>
    <p className="text-sm text-slate-400">Import JSONL with prompt and target, or task: choice with choices and a zero-based label. Use task: lm for prompt-only text. Split defaults to dev; val and test are supported. All answer fields and imported metadata stay on the server.</p>
    <form className="flex flex-wrap gap-3 items-end" onSubmit={event => { event.preventDefault(); imported.mutate({}); }}>
      <label className="grid gap-1 text-sm">Dataset name<input required maxLength={120} value={name} onChange={event => setName(event.target.value)} className="rounded bg-slate-800 p-2" /></label>
      <label className="grid gap-1 text-sm">JSONL file<input type="file" accept=".jsonl,.ndjson" required onChange={event => setFile(event.target.files?.[0] ?? null)} className="max-w-72" /></label>
      <button disabled={!name.trim() || !file || imported.isPending} className="rounded bg-indigo-600 px-4 py-2 disabled:opacity-50">Import dataset</button>
    </form>
    <div className="space-y-2"><h3 className="font-medium">Starter datasets</h3><p className="text-xs text-slate-400">Small original illustrations, not established benchmarks. Each has three examples per split.</p>
      <div className="flex flex-wrap gap-2">{starters.data?.map(starter => <button key={starter.key} title={starter.description} disabled={imported.isPending} onClick={() => imported.mutate({ key: starter.key })} className="rounded bg-slate-800 px-3 py-2 text-sm">Add {starter.name}</button>)}</div>
    </div>
    {imported.data && <p role="status" className="text-sm text-emerald-300">{imported.data.deduplicated ? "Already registered" : "Dataset registered"}: {imported.data.dataset.name} · {imported.data.dataset.records} records</p>}
    {[datasets.error, starters.error, imported.error, examples.error].filter(Boolean).map((error, i) => <p key={i} role="alert" className="text-red-300">{error!.message}</p>)}
    {datasets.isPending && <p>Loading datasets…</p>}
    {datasets.data?.total === 0 && <p className="text-slate-400">No datasets registered. Import a file or add a starter.</p>}
    <ul className="space-y-2">{datasets.data?.items.map(dataset => <li key={dataset.dataset_id} className="border border-slate-700 rounded p-3 space-y-1">
      <button className="text-indigo-300 underline" onClick={() => { setSelected(dataset.dataset_id); setExampleOffset(0); }}>{dataset.name}</button>
      <p className="text-xs text-slate-400">{dataset.records} records · dev {dataset.splits.dev ?? 0} · val {dataset.splits.val ?? 0} · test {dataset.splits.test ?? 0}</p>
      <p className="text-xs font-mono break-all">SHA-256 {dataset.content_hash}</p>
    </li>)}</ul>
    {datasets.data && datasets.data.total > 20 && <div className="flex gap-3"><button disabled={offset === 0} onClick={() => setOffset(Math.max(0, offset - 20))}>Previous datasets</button><button disabled={offset + 20 >= datasets.data.total} onClick={() => setOffset(offset + 20)}>Next datasets</button></div>}
    {selected && <div className="space-y-3 border-t border-slate-700 pt-4">
      <h3 className="font-medium">Prompt preview</h3><p className="text-xs font-mono break-all">{selected}</p>
      <label className="text-sm">Preview split <select value={split} onChange={event => { setSplit(event.target.value as typeof split); setExampleOffset(0); }} className="rounded bg-slate-800 p-2">{["dev", "val", "test"].map(value => <option key={value}>{value}</option>)}</select></label>
      <p className="text-xs text-slate-400">Prompts only. Targets, choices, labels and source metadata are not included in preview responses.</p>
      {examples.isPending && <p>Loading prompts…</p>}
      {examples.data?.total === 0 && <p>No examples in this split.</p>}
      <ol className="space-y-2">{examples.data?.items.map(example => <li key={example.example_id} className="rounded bg-slate-800 p-3 whitespace-pre-wrap break-words">{example.prompt}</li>)}</ol>
      {examples.data && examples.data.total > 10 && <div className="flex gap-3"><button disabled={exampleOffset === 0} onClick={() => setExampleOffset(Math.max(0, exampleOffset - 10))}>Previous prompts</button><button disabled={exampleOffset + 10 >= examples.data.total} onClick={() => setExampleOffset(exampleOffset + 10)}>Next prompts</button></div>}
    </div>}
    <EvaluationControls datasetId={selected} />
    <p className="text-sm text-amber-200">Statistical controls, off-target regression gates and locked-test final evaluation controls are available above. Catalog registration ships in Phase 4. Legacy Benchmark execution still returns 501.</p>
  </section>;
}

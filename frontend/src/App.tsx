import React, { useEffect, useState } from "react";
import { useQuery, useQueryClient } from "@tanstack/react-query";
import { Navigate, NavLink, Route, Routes } from "react-router";
import { apiClient, AUTH_REQUIRED_EVENT, getAuthToken, setAuthToken } from "./api/client";
import { TokenPrompt } from "./components/TokenPrompt";
import { ParameterTable } from "./components/ModelExplorer/ParameterTable";
import { ModuleTree } from "./components/ModelExplorer/ModuleTree";
import { ModelLoadPanel } from "./components/ModelExplorer/ModelLoadPanel";
import { TensorInspector } from "./components/ModelExplorer/TensorInspector";
import { ActivationViewer } from "./components/CausalIntervention/ToyActivationViewer";
import { PatchComposer } from "./components/WeightTransforms/PatchComposer";
import { AgentLiveStream } from "./components/AgentOrchestrator/AgentLiveStream";
import { LineageGraph } from "./components/AgentOrchestrator/LineageGraph";
import { DatasetRegistry } from "./components/Benchmarks/DatasetRegistry";
import { CatalogBrowser } from "./components/Catalog/CatalogBrowser";
import { Layers, Activity, Sliders, Terminal, ShieldCheck, Database, Cpu, HardDrive, AlertTriangle, Zap } from "lucide-react";

const TABS = [
  { path: "/explorer", label: "Model Explorer", icon: Layers },
  { path: "/activations", label: "Toy Activations", icon: Activity },
  { path: "/transforms", label: "Weight Transforms", icon: Sliders },
  { path: "/agent", label: "Manual Tools", icon: Terminal },
  { path: "/benchmarks", label: "Datasets & Evaluation", icon: ShieldCheck },
  { path: "/catalog", label: "Catalog", icon: Database },
] as const;

export const App: React.FC = () => {
  const queryClient = useQueryClient();
  const [connected, setConnected] = useState(() => Boolean(getAuthToken()));
  useEffect(() => {
    const requireAuth = () => {
      setConnected(false);
      void queryClient.cancelQueries().then(() => queryClient.clear());
    };
    window.addEventListener(AUTH_REQUIRED_EVENT, requireAuth);
    return () => window.removeEventListener(AUTH_REQUIRED_EVENT, requireAuth);
  }, [queryClient]);

  async function disconnect() {
    await queryClient.cancelQueries();
    queryClient.clear();
    setAuthToken("");
    setConnected(false);
  }

  return connected ? <Workbench onDisconnect={() => void disconnect()} /> :
    <TokenPrompt onConnected={() => setConnected(true)} />;
};

const Workbench: React.FC<{ onDisconnect: () => void }> = ({ onDisconnect }) => {
  const queryClient = useQueryClient();
  const [modelId, setModelId] = useState<string>("");
  const [totalParams, setTotalParams] = useState(0);
  const [selectedTensor, setSelectedTensor] = useState<string | null>(null);
  const [selectedModule, setSelectedModule] = useState<string | null>(null);
  const structure = useQuery({ queryKey: ["structure", modelId], queryFn: () => apiClient.modelStructure(modelId), enabled: Boolean(modelId) });
  const [, setActivePatchId] = useState<string | null>(null);
  const [activeSessionId, setActiveSessionId] = useState<string | null>(null);

  const telemetry = useQuery({
    queryKey: ["system", "resources"],
    queryFn: apiClient.getSystemResources,
    refetchInterval: 5000,
  });

  return (
    <div className="flex flex-col h-screen bg-slate-950 text-slate-100 font-sans selection:bg-indigo-500 selection:text-white">
      <header className="h-14 border-b border-slate-800 bg-slate-900/90 backdrop-blur px-4 flex items-center justify-between shrink-0">
        <div className="flex items-center gap-3">
          <div className="w-8 h-8 rounded-lg bg-gradient-to-br from-indigo-500 to-indigo-700 flex items-center justify-center shadow-lg shadow-indigo-900/40">
            <Zap className="w-4 h-4 text-white" />
          </div>
          <div>
            <h1 className="text-sm font-bold tracking-tight text-white flex items-center gap-1.5">
              WeightForge <span className="text-[10px] px-1.5 rounded bg-indigo-950 text-indigo-400 border border-indigo-800 font-mono">v0.1</span>
            </h1>
            <span className="text-[10px] text-slate-400 block -mt-0.5">Weight-Space Research Workbench</span>
          </div>
        </div>

        <nav className="flex items-center gap-1 bg-slate-950 p-1 rounded-lg border border-slate-800">
          {TABS.map(({ path, label, icon: Icon }) => (
            <NavLink
              key={path}
              to={path}
              className={({ isActive }) =>
                `flex items-center gap-1.5 px-3 py-1.5 rounded-md text-xs font-medium transition-all ${
                  isActive
                    ? "bg-indigo-600 text-white shadow-sm shadow-indigo-900/50"
                    : "text-slate-400 hover:text-slate-200 hover:bg-slate-900"
                }`
              }
            >
              <Icon className="w-3.5 h-3.5" />
              <span>{label}</span>
            </NavLink>
          ))}
        </nav>

        <div className="flex items-center gap-3 text-xs font-mono">
          <button onClick={onDisconnect} className="text-slate-400 hover:text-white text-xs">Disconnect</button>
          {telemetry.data ? (
            <div className="flex items-center gap-3">
              <div className="flex items-center gap-1.5 text-slate-300">
                <Cpu className="w-3.5 h-3.5 text-indigo-400" />
                <span>{telemetry.data.active_device}</span>
              </div>
              <div className="flex items-center gap-1.5 text-slate-300">
                <HardDrive className="w-3.5 h-3.5 text-indigo-400" />
                <span>RAM: {telemetry.data.ram_allocated_mb.toFixed(0)} MB</span>
              </div>
              {telemetry.data.threshold_exceeded && (
                <span className="flex items-center gap-1 text-rose-400 px-2 py-0.5 rounded bg-rose-950/60 border border-rose-800 text-[10px]">
                  <AlertTriangle className="w-3 h-3" /> High Memory Pressure
                </span>
              )}
            </div>
          ) : telemetry.isError ? (
            <span className="text-rose-400 text-[11px]">Engine unreachable: {telemetry.error.message}</span>
          ) : (
            <span className="text-slate-500 text-[11px]">Connecting to engine...</span>
          )}
        </div>
      </header>

      <div role="status" className="bg-amber-950/40 border-b border-amber-900 px-4 py-2 text-xs text-amber-200">{modelId ? `Live model selected: ${modelId}. Inspection and edits use its actual parameters.` : "Research build: load a real model in Model Explorer to inspect or edit its parameters."}</div>
      <main className="flex-1 p-4 overflow-hidden">
        <Routes>
          <Route path="/" element={<Navigate to="/explorer" replace />} />
          <Route
            path="/explorer"
            element={
              <div className="flex flex-col gap-4 h-full overflow-auto">
                <ModelLoadPanel selectedId={modelId} onSelect={(model) => { setModelId(model.model_id); setTotalParams(model.num_parameters); setSelectedTensor(null); setSelectedModule(null); }} onUnload={(id) => { if (id === modelId) { setModelId(""); setTotalParams(0); setSelectedTensor(null); setSelectedModule(null); } }} />
                {structure.error && <p role="alert" className="text-xs text-rose-300">{structure.error.message}</p>}
                <div className="grid grid-cols-1 lg:grid-cols-3 gap-4 min-h-96 flex-1">
                <ModuleTree key={modelId} modelId={modelId} structure={structure.data} selectedModule={selectedModule} onSelectModule={setSelectedModule} />
                <ParameterTable
                  layers={structure.data?.parameters ?? []}
                  totalParameters={totalParams}
                  modelId={modelId}
                  selectedTensor={selectedTensor}
                  onSelectTensor={setSelectedTensor}
                />
                <TensorInspector modelId={modelId} selectedTensor={selectedTensor} />
                </div>
              </div>
            }
          />
          <Route path="/activations" element={<ActivationViewer />} />
          <Route
            path="/transforms"
            element={<PatchComposer key={`${modelId}:${selectedTensor}`} modelId={modelId} selectedTensor={selectedTensor} onPatchApplied={setActivePatchId} />}
          />
          <Route
            path="/agent"
            element={
              <div className="grid grid-cols-1 md:grid-cols-2 gap-4 h-full">
                <AgentLiveStream
                  modelId={modelId}
                  activeSessionId={activeSessionId}
                  onSessionCreated={setActiveSessionId}
                  onStepLogged={() => queryClient.invalidateQueries({ queryKey: ["lineage"] })}
                />
                <LineageGraph sessionId={activeSessionId || (modelId ? `scratch-${modelId}` : null)} />
              </div>
            }
          />
          <Route path="/benchmarks" element={<DatasetRegistry />} />
          <Route path="/catalog" element={<div className="h-full flex flex-col gap-3"><p role="note" className="text-sm text-amber-200">Legacy catalog metadata is unverified and cannot be replayed. Registration is unavailable until real evaluation and artifacts ship in Phases 3–4.</p><CatalogBrowser /></div>} />
          <Route path="*" element={<Navigate to="/explorer" replace />} />
        </Routes>
      </main>
    </div>
  );
};

export default App;

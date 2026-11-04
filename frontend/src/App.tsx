import React, { useEffect, useState } from "react";
import { useQuery, useQueryClient } from "@tanstack/react-query";
import { Navigate, NavLink, Route, Routes, useNavigate } from "react-router";
import { apiClient, AUTH_REQUIRED_EVENT, getAuthToken, setAuthToken, type LayerInfo } from "./api/client";
import { TokenPrompt } from "./components/TokenPrompt";
import { ArchitectureTree } from "./components/ModelExplorer/ArchitectureTree";
import { TensorInspector } from "./components/ModelExplorer/TensorInspector";
import { ActivationViewer } from "./components/CausalIntervention/ActivationViewer";
import { PatchComposer } from "./components/WeightTransforms/PatchComposer";
import { AgentLiveStream } from "./components/AgentOrchestrator/AgentLiveStream";
import { LineageGraph } from "./components/AgentOrchestrator/LineageGraph";
import { EvaluationMatrix } from "./components/Benchmarks/EvaluationMatrix";
import { CatalogBrowser } from "./components/Catalog/CatalogBrowser";
import { Layers, Activity, Sliders, Terminal, ShieldCheck, Database, Cpu, HardDrive, AlertTriangle, Zap } from "lucide-react";

const TABS = [
  { path: "/explorer", label: "Model Explorer", icon: Layers },
  { path: "/activations", label: "Causal Hooking", icon: Activity },
  { path: "/transforms", label: "Weight Transforms", icon: Sliders },
  { path: "/agent", label: "Agent Protocol", icon: Terminal },
  { path: "/benchmarks", label: "Benchmarks", icon: ShieldCheck },
  { path: "/catalog", label: "Catalog", icon: Database },
] as const;

// Placeholder model until Slice 1.3 adds a real model-loading panel.
const PLACEHOLDER_LAYERS: LayerInfo[] = [
  { name: "layers.0.weight", shape: [64, 64], dtype: "float32", device: "cpu", numel: 4096 },
  { name: "layers.0.bias", shape: [64], dtype: "float32", device: "cpu", numel: 64 },
  { name: "layers.1.weight", shape: [64, 64], dtype: "float32", device: "cpu", numel: 4096 },
  { name: "layers.1.bias", shape: [64], dtype: "float32", device: "cpu", numel: 64 },
  { name: "head.weight", shape: [1000, 64], dtype: "float32", device: "cpu", numel: 64000 },
];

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
  const navigate = useNavigate();
  const [modelId] = useState<string>("wf-sample-model");
  const [layers] = useState<LayerInfo[]>(PLACEHOLDER_LAYERS);
  const totalParams = layers.reduce((sum, l) => sum + l.numel, 0);
  const [selectedLayer, setSelectedLayer] = useState<string | null>("layers.0.weight");
  const [activePatchId, setActivePatchId] = useState<string | null>(null);
  const [activeSessionId, setActiveSessionId] = useState<string | null>(null);

  const telemetry = useQuery({
    queryKey: ["system", "resources"],
    queryFn: apiClient.getSystemResources,
    refetchInterval: 5000,
  });

  const handleRegisterToCatalog = async (patchId: string, sessionId: string) => {
    try {
      await apiClient.registerCatalogEntry({
        patch_id: patchId,
        session_id: sessionId,
        hypothesis: "Transformation artifact validated in session",
      });
      await queryClient.invalidateQueries({ queryKey: ["catalog"] });
      navigate("/catalog");
    } catch (err) {
      console.error("Catalog registration error:", err);
    }
  };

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

      <main className="flex-1 p-4 overflow-hidden">
        <Routes>
          <Route path="/" element={<Navigate to="/explorer" replace />} />
          <Route
            path="/explorer"
            element={
              <div className="grid grid-cols-1 md:grid-cols-2 gap-4 h-full">
                <ArchitectureTree
                  layers={layers}
                  totalParameters={totalParams}
                  modelId={modelId}
                  selectedLayer={selectedLayer}
                  onSelectLayer={setSelectedLayer}
                />
                <TensorInspector modelId={modelId} selectedLayer={selectedLayer} />
              </div>
            }
          />
          <Route path="/activations" element={<ActivationViewer modelId={modelId} selectedLayer={selectedLayer} />} />
          <Route
            path="/transforms"
            element={<PatchComposer modelId={modelId} selectedLayer={selectedLayer} onPatchApplied={setActivePatchId} />}
          />
          <Route
            path="/agent"
            element={
              <div className="grid grid-cols-1 md:grid-cols-2 gap-4 h-full">
                <AgentLiveStream
                  modelId={modelId}
                  activeSessionId={activeSessionId}
                  onSessionCreated={setActiveSessionId}
                  onStepLogged={() => queryClient.invalidateQueries({ queryKey: ["lineage", activeSessionId] })}
                />
                <LineageGraph sessionId={activeSessionId} onRegisterToCatalog={handleRegisterToCatalog} />
              </div>
            }
          />
          <Route path="/benchmarks" element={<EvaluationMatrix modelId={modelId} activePatchId={activePatchId} />} />
          <Route path="/catalog" element={<CatalogBrowser />} />
          <Route path="*" element={<Navigate to="/explorer" replace />} />
        </Routes>
      </main>
    </div>
  );
};

export default App;

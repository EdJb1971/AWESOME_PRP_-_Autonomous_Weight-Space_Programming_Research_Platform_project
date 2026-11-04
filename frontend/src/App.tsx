import React, { useEffect, useState } from "react";
import { apiClient, LayerInfo, SystemResourceResponse } from "./api/client";
import { ArchitectureTree } from "./components/ModelExplorer/ArchitectureTree";
import { TensorInspector } from "./components/ModelExplorer/TensorInspector";
import { ActivationViewer } from "./components/CausalIntervention/ActivationViewer";
import { PatchComposer } from "./components/WeightTransforms/PatchComposer";
import { AgentLiveStream } from "./components/AgentOrchestrator/AgentLiveStream";
import { LineageGraph } from "./components/AgentOrchestrator/LineageGraph";
import { EvaluationMatrix } from "./components/Benchmarks/EvaluationMatrix";
import { CatalogBrowser } from "./components/Catalog/CatalogBrowser";
import {
  Layers,
  Activity,
  Sliders,
  Terminal,
  ShieldCheck,
  Database,
  Cpu,
  HardDrive,
  AlertTriangle,
  Zap,
} from "lucide-react";

export const App: React.FC = () => {
  const [activeTab, setActiveTab] = useState<
    "explorer" | "activations" | "transforms" | "agent" | "benchmarks" | "catalog"
  >("explorer");

  const [modelId, setModelId] = useState<string>("wf-sample-model");
  const [layers, setLayers] = useState<LayerInfo[]>([
    { name: "layers.0.weight", shape: [64, 64], dtype: "float32", device: "cpu", numel: 4096 },
    { name: "layers.0.bias", shape: [64], dtype: "float32", device: "cpu", numel: 64 },
    { name: "layers.1.weight", shape: [64, 64], dtype: "float32", device: "cpu", numel: 4096 },
    { name: "layers.1.bias", shape: [64], dtype: "float32", device: "cpu", numel: 64 },
    { name: "head.weight", shape: [1000, 64], dtype: "float32", device: "cpu", numel: 64000 },
  ]);
  const [totalParams, setTotalParams] = useState<number>(72320);
  const [selectedLayer, setSelectedLayer] = useState<string | null>("layers.0.weight");
  const [activePatchId, setActivePatchId] = useState<string | null>(null);
  const [activeSessionId, setActiveSessionId] = useState<string | null>(null);

  const [telemetry, setTelemetry] = useState<SystemResourceResponse | null>(null);

  useEffect(() => {
    const fetchTelemetry = () => {
      apiClient
        .getSystemResources()
        .then(setTelemetry)
        .catch(() => {});
    };
    fetchTelemetry();
    const interval = setInterval(fetchTelemetry, 5000);
    return () => clearInterval(interval);
  }, []);

  const handleRegisterToCatalog = async (patchId: string, sId: string) => {
    try {
      await apiClient.registerCatalogEntry({
        patch_id: patchId,
        session_id: sId,
        hypothesis: "Transformation artifact validated in session",
      });
      setActiveTab("catalog");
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
              WeightForge <span className="text-[10px] px-1.5 py-0.2 rounded bg-indigo-950 text-indigo-400 border border-indigo-800 font-mono">v1.0</span>
            </h1>
            <span className="text-[10px] text-slate-400 block -mt-0.5">Weight-Space Research Workbench</span>
          </div>
        </div>

        <nav className="flex items-center gap-1 bg-slate-950 p-1 rounded-lg border border-slate-800">
          {[
            { id: "explorer", label: "Model Explorer", icon: Layers },
            { id: "activations", label: "Causal Hooking", icon: Activity },
            { id: "transforms", label: "Weight Transforms", icon: Sliders },
            { id: "agent", label: "Agent Protocol", icon: Terminal },
            { id: "benchmarks", label: "Benchmarks", icon: ShieldCheck },
            { id: "catalog", label: "Catalog", icon: Database },
          ].map((tab) => {
            const Icon = tab.icon;
            const isActive = activeTab === tab.id;
            return (
              <button
                key={tab.id}
                onClick={() => setActiveTab(tab.id as any)}
                className={`flex items-center gap-1.5 px-3 py-1.5 rounded-md text-xs font-medium transition-all ${
                  isActive
                    ? "bg-indigo-600 text-white shadow-sm shadow-indigo-900/50"
                    : "text-slate-400 hover:text-slate-200 hover:bg-slate-900"
                }`}
              >
                <Icon className="w-3.5 h-3.5" />
                <span>{tab.label}</span>
              </button>
            );
          })}
        </nav>

        <div className="flex items-center gap-3 text-xs font-mono">
          {telemetry ? (
            <div className="flex items-center gap-3">
              <div className="flex items-center gap-1.5 text-slate-300">
                <Cpu className="w-3.5 h-3.5 text-indigo-400" />
                <span>{telemetry.active_device}</span>
              </div>
              <div className="flex items-center gap-1.5 text-slate-300">
                <HardDrive className="w-3.5 h-3.5 text-indigo-400" />
                <span>RAM: {telemetry.ram_allocated_mb.toFixed(0)} MB</span>
              </div>
              {telemetry.threshold_exceeded && (
                <span className="flex items-center gap-1 text-rose-400 px-2 py-0.5 rounded bg-rose-950/60 border border-rose-800 text-[10px]">
                  <AlertTriangle className="w-3 h-3" /> High Memory Pressure
                </span>
              )}
            </div>
          ) : (
            <span className="text-slate-500 text-[11px]">Connecting to engine...</span>
          )}
        </div>
      </header>

      <main className="flex-1 p-4 overflow-hidden">
        {activeTab === "explorer" && (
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
        )}

        {activeTab === "activations" && (
          <ActivationViewer modelId={modelId} selectedLayer={selectedLayer} />
        )}

        {activeTab === "transforms" && (
          <PatchComposer
            modelId={modelId}
            selectedLayer={selectedLayer}
            onPatchApplied={(pId) => setActivePatchId(pId)}
          />
        )}

        {activeTab === "agent" && (
          <div className="grid grid-cols-1 md:grid-cols-2 gap-4 h-full">
            <AgentLiveStream
              modelId={modelId}
              activeSessionId={activeSessionId}
              onSessionCreated={(sId) => setActiveSessionId(sId)}
              onStepLogged={() => {}}
            />
            <LineageGraph
              sessionId={activeSessionId}
              onRegisterToCatalog={handleRegisterToCatalog}
            />
          </div>
        )}

        {activeTab === "benchmarks" && (
          <EvaluationMatrix
            modelId={modelId}
            activePatchId={activePatchId}
            onBenchmarkComplete={() => {}}
          />
        )}

        {activeTab === "catalog" && <CatalogBrowser />}
      </main>
    </div>
  );
};

export default App;

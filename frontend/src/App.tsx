import React, { useEffect, useState } from "react";
import { useQuery, useQueryClient } from "@tanstack/react-query";
import { Navigate, NavLink, Route, Routes, useNavigate } from "react-router";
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
import { CommandPalette, type PaletteAction } from "./components/Shell/CommandPalette";
import { ToastProvider, useToasts } from "./components/Shell/ToastProvider";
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
  Sun,
  Moon,
  Command as CommandIcon,
  Columns3,
} from "lucide-react";

const TABS = [
  { path: "/explorer", label: "Model Explorer", icon: Layers },
  { path: "/activations", label: "Toy Activations", icon: Activity },
  { path: "/transforms", label: "Weight Transforms", icon: Sliders },
  { path: "/agent", label: "Manual Tools", icon: Terminal },
  { path: "/benchmarks", label: "Datasets & Evaluation", icon: ShieldCheck },
  { path: "/catalog", label: "Catalog", icon: Database },
] as const;

const THEME_KEY = "weightforge.theme";
const LAYOUT_KEY = "weightforge.explorerPaneSplit";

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

  return connected ? (
    <WorkbenchShell onDisconnect={() => void disconnect()} />
  ) : (
    <TokenPrompt onConnected={() => setConnected(true)} />
  );
};

const WorkbenchShell: React.FC<{ onDisconnect: () => void }> = ({ onDisconnect }) => {
  const navigate = useNavigate();
  return (
    <ToastProvider onNavigate={(path) => void navigate(path)}>
      <Workbench onDisconnect={onDisconnect} />
    </ToastProvider>
  );
};

const Workbench: React.FC<{ onDisconnect: () => void }> = ({ onDisconnect }) => {
  const queryClient = useQueryClient();
  const navigate = useNavigate();
  const { pushToast } = useToasts();
  const [modelId, setModelId] = useState<string>("");
  const [totalParams, setTotalParams] = useState(0);
  const [selectedTensor, setSelectedTensor] = useState<string | null>(null);
  const [selectedModule, setSelectedModule] = useState<string | null>(null);
  const [paletteOpen, setPaletteOpen] = useState(false);
  const [theme, setTheme] = useState<"dark" | "light">(() => {
    try {
      return sessionStorage.getItem(THEME_KEY) === "light" ? "light" : "dark";
    } catch {
      return "dark";
    }
  });
  const [paneSplit, setPaneSplit] = useState<"balanced" | "wide-tree" | "wide-inspector">(() => {
    try {
      const saved = sessionStorage.getItem(LAYOUT_KEY);
      if (saved === "wide-tree" || saved === "wide-inspector") return saved;
    } catch {
      // ignore
    }
    return "balanced";
  });

  useEffect(() => {
    document.documentElement.setAttribute("data-theme", theme);
    try {
      sessionStorage.setItem(THEME_KEY, theme);
    } catch {
      // ignore
    }
  }, [theme]);

  useEffect(() => {
    try {
      sessionStorage.setItem(LAYOUT_KEY, paneSplit);
    } catch {
      // ignore
    }
  }, [paneSplit]);

  useEffect(() => {
    const onKeyDown = (e: KeyboardEvent) => {
      if ((e.ctrlKey || e.metaKey) && e.key.toLowerCase() === "k") {
        e.preventDefault();
        setPaletteOpen((open) => !open);
      }
    };
    window.addEventListener("keydown", onKeyDown);
    return () => window.removeEventListener("keydown", onKeyDown);
  }, []);

  const loadedModels = useQuery({ queryKey: ["models"], queryFn: apiClient.listModels });
  const activeModelId = modelId || loadedModels.data?.[0]?.model_id || "";
  const structure = useQuery({
    queryKey: ["structure", activeModelId],
    queryFn: () => apiClient.modelStructure(activeModelId),
    enabled: Boolean(activeModelId),
  });
  const [, setActivePatchId] = useState<string | null>(null);
  const [activeSessionId, setActiveSessionId] = useState<string | null>(null);

  const telemetry = useQuery({
    queryKey: ["system", "resources"],
    queryFn: apiClient.getSystemResources,
    refetchInterval: 5000,
  });

  const paletteActions: PaletteAction[] = [
    ...TABS.map((t, idx) => ({
      id: `nav-${t.path}`,
      label: `Go to ${t.label}`,
      category: "Navigation",
      shortcut: `Alt+${idx + 1}`,
      onSelect: () => void navigate(t.path),
    })),
    {
      id: "toggle-theme",
      label: `Switch to ${theme === "dark" ? "light" : "dark"} theme`,
      category: "Appearance",
      onSelect: () => setTheme((prev) => (prev === "dark" ? "light" : "dark")),
    },
    {
      id: "cycle-layout",
      label: "Cycle Explorer pane layout",
      category: "Layout",
      onSelect: () =>
        setPaneSplit((prev) =>
          prev === "balanced" ? "wide-tree" : prev === "wide-tree" ? "wide-inspector" : "balanced",
        ),
    },
    ...(loadedModels.data ?? []).map((m) => ({
      id: `switch-model-${m.model_id}`,
      label: `Switch active model to ${m.model_type} (${m.model_id.slice(0, 8)})`,
      category: "Model Switcher",
      onSelect: () => {
        setModelId(m.model_id);
        setTotalParams(m.num_parameters);
        setSelectedTensor(null);
        setSelectedModule(null);
        pushToast({
          title: `Switched to ${m.model_type}`,
          detail: `${m.num_parameters.toLocaleString()} parameters on ${m.device}`,
          stateId: m.state_id,
          contentDigest: m.content_digest,
          href: "/explorer",
        });
      },
    })),
  ];

  const gridClass =
    paneSplit === "wide-tree"
      ? "grid-cols-1 lg:grid-cols-[1.5fr_1fr_1fr]"
      : paneSplit === "wide-inspector"
      ? "grid-cols-1 lg:grid-cols-[1fr_1fr_1.5fr]"
      : "grid-cols-1 lg:grid-cols-3";

  return (
    <div
      data-theme={theme}
      className={`flex flex-col h-screen font-sans selection:bg-indigo-500 selection:text-white ${
        theme === "light" ? "bg-slate-100 text-slate-900" : "bg-slate-950 text-slate-100"
      }`}
    >
      <header className="h-14 border-b border-slate-800 bg-slate-900/90 backdrop-blur px-4 flex items-center justify-between shrink-0 text-slate-100">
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

        <div className="flex items-center gap-2.5 text-xs font-mono">
          {loadedModels.data && loadedModels.data.length > 0 && (
            <select
              aria-label="Active model switcher"
              value={activeModelId}
              onChange={(e) => {
                const chosen = loadedModels.data?.find((m) => m.model_id === e.target.value);
                if (chosen) {
                  setModelId(chosen.model_id);
                  setTotalParams(chosen.num_parameters);
                  setSelectedTensor(null);
                  setSelectedModule(null);
                  pushToast({
                    title: `Active model: ${chosen.model_type}`,
                    stateId: chosen.state_id,
                    contentDigest: chosen.content_digest,
                    href: "/agent",
                  });
                }
              }}
              className="bg-slate-950 border border-slate-700 rounded px-2 py-1 text-[11px] text-indigo-300"
            >
              {loadedModels.data.map((m) => (
                <option key={m.model_id} value={m.model_id}>
                  {m.model_type} · {m.model_id.slice(0, 8)}
                </option>
              ))}
            </select>
          )}
          <button
            aria-label="Open command palette"
            onClick={() => setPaletteOpen(true)}
            className="flex items-center gap-1 px-2 py-1 rounded bg-slate-950 border border-slate-800 text-slate-300 hover:text-white text-[11px]"
          >
            <CommandIcon className="w-3 h-3 text-indigo-400" />
            <span>Cmd+K</span>
          </button>
          <button
            aria-label="Toggle theme"
            onClick={() => setTheme((prev) => (prev === "dark" ? "light" : "dark"))}
            className="p-1.5 rounded bg-slate-950 border border-slate-800 text-slate-300 hover:text-white"
            title={`Switch to ${theme === "dark" ? "light" : "dark"} mode`}
          >
            {theme === "dark" ? <Sun className="w-3.5 h-3.5" /> : <Moon className="w-3.5 h-3.5" />}
          </button>
          <button onClick={onDisconnect} className="text-slate-400 hover:text-white text-xs">Disconnect</button>
          {telemetry.data ? (
            <div className="flex items-center gap-3">
              <div className="flex items-center gap-1.5 text-slate-300">
                <Cpu className="w-3.5 h-3.5 text-indigo-400" />
                <span>{telemetry.data.active_device}</span>
              </div>
              <div className="flex items-center gap-1.5 text-slate-300" title={`Models: ${(telemetry.data.model_ram_mb ?? 0).toFixed(2)} MB · Cache: ${(telemetry.data.tensor_cache_mb ?? 0).toFixed(2)} MB (${telemetry.data.tensor_cache_entries ?? 0} slices)`}>
                <HardDrive className="w-3.5 h-3.5 text-indigo-400" />
                <span>RAM: {telemetry.data.ram_allocated_mb.toFixed(0)}/{(telemetry.data.ram_ceiling_mb ?? 15360).toFixed(0)} MB</span>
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

      <div className="bg-amber-950/40 border-b border-amber-900 px-4 py-2 text-xs text-amber-200 flex items-center justify-between">
        <span role="status">
          {activeModelId
            ? `Live model selected: ${activeModelId}. Inspection and edits use its actual parameters.`
            : "Research build: load a real model in Model Explorer to inspect or edit its parameters."}
        </span>
        <button
          aria-label="Cycle explorer pane layout"
          onClick={() =>
            setPaneSplit((prev) =>
              prev === "balanced" ? "wide-tree" : prev === "wide-tree" ? "wide-inspector" : "balanced",
            )
          }
          className="inline-flex items-center gap-1 text-[11px] font-mono text-indigo-300 hover:text-indigo-200"
        >
          <Columns3 className="w-3.5 h-3.5" />
          <span>Layout: {paneSplit}</span>
        </button>
      </div>
      <main className="flex-1 p-4 overflow-hidden">
        <Routes>
          <Route path="/" element={<Navigate to="/explorer" replace />} />
          <Route
            path="/explorer"
            element={
              <div className="flex flex-col gap-4 h-full overflow-auto">
                <ModelLoadPanel
                  selectedId={activeModelId}
                  onSelect={(model) => {
                    setModelId(model.model_id);
                    setTotalParams(model.num_parameters);
                    setSelectedTensor(null);
                    setSelectedModule(null);
                    pushToast({
                      title: `Loaded ${model.model_type}`,
                      detail: `${model.num_parameters.toLocaleString()} parameters verified`,
                      stateId: model.state_id,
                      contentDigest: model.content_digest,
                      href: "/agent",
                    });
                  }}
                  onUnload={(id) => {
                    if (id === activeModelId) {
                      setModelId("");
                      setTotalParams(0);
                      setSelectedTensor(null);
                      setSelectedModule(null);
                    }
                  }}
                />
                {structure.error && <p role="alert" className="text-xs text-rose-300">{structure.error.message}</p>}
                <div className={`grid ${gridClass} gap-4 min-h-96 flex-1`}>
                  <ModuleTree
                    key={activeModelId}
                    modelId={activeModelId}
                    structure={structure.data}
                    selectedModule={selectedModule}
                    onSelectModule={setSelectedModule}
                  />
                  <ParameterTable
                    layers={structure.data?.parameters ?? []}
                    totalParameters={totalParams}
                    modelId={activeModelId}
                    selectedTensor={selectedTensor}
                    onSelectTensor={setSelectedTensor}
                  />
                  <TensorInspector modelId={activeModelId} selectedTensor={selectedTensor} />
                </div>
              </div>
            }
          />
          <Route path="/activations" element={<ActivationViewer />} />
          <Route
            path="/transforms"
            element={
              <PatchComposer
                key={`${activeModelId}:${selectedTensor}`}
                modelId={activeModelId}
                selectedTensor={selectedTensor}
                onPatchApplied={(pid) => {
                  setActivePatchId(pid);
                  pushToast({
                    title: "Weight patch applied",
                    detail: `Patch ${pid.slice(0, 8)}… committed to live model`,
                    href: "/agent",
                  });
                }}
              />
            }
          />
          <Route
            path="/agent"
            element={
              <div className="grid grid-cols-1 md:grid-cols-2 gap-4 h-full">
                <AgentLiveStream
                  modelId={activeModelId}
                  activeSessionId={activeSessionId}
                  onSessionCreated={setActiveSessionId}
                  onStepLogged={() => queryClient.invalidateQueries({ queryKey: ["lineage"] })}
                />
                <LineageGraph sessionId={activeSessionId || (activeModelId ? `scratch-${activeModelId}` : null)} />
              </div>
            }
          />
          <Route path="/benchmarks" element={<DatasetRegistry />} />
          <Route
            path="/catalog"
            element={
              <div className="h-full flex flex-col gap-3">
                <p role="note" className="text-sm text-amber-200">
                  Legacy catalog metadata is unverified and cannot be replayed. Register verified artifacts from passed off-target regression reports.
                </p>
                <CatalogBrowser />
              </div>
            }
          />
          <Route path="*" element={<Navigate to="/explorer" replace />} />
        </Routes>
      </main>
      <CommandPalette open={paletteOpen} onClose={() => setPaletteOpen(false)} actions={paletteActions} />
    </div>
  );
};

export default App;
